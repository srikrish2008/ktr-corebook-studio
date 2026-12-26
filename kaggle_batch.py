"""Groq-only, Video-only Kaggle GPU T4 x2 sequential studio runner for KTR CORΞBOOK.

New 4-File Input Structure per Unit inside queue/<unit_id>/:
  1. syllabus.pdf      (or syllabus.json / syllabus.txt — official unit syllabus scope)
  2. unit_ppt.pdf      (official lecture slides; falls back to material.pdf)
  3. mastery_notes.pdf (finalized PRO Mastery Notes — PRIMARY ACCURACY ANCHOR)
  4. pyq_bank.json     (verified real PYQs: year, slot/set, marks 2M/4M/12M, topic tags, question)

Design guarantees:
  - Groq-only (`openai/gpt-oss-120b` via https://api.groq.com/openai/v1) — ZERO Gemini keys/calls.
  - Video-only (`VIDEO_ONLY = True`) — NEVER creates, deletes, or overwrites PDFs/notes assets.
  - Kokoro-ONNX GPU TTS (`bm_george`, 1.15x) + Roman-numeral/phonetic normalizer + FFmpeg <8 MB.
  - Strict sequential queue: up to 5 units, 1 unit at a time (never parallel).
  - Free-tier Groq pacing: <= 7,200 TPM rolling window, >= 7.0s gap, 429 exponential backoff.
  - Pre-validation Pydantic coercion + error-feedback retry (up to 4x) for _SpineLLMOutput,
    EpisodeScript, ExpansionPatch, and TightenPatch.
  - FORCE_REDO support: safely archives old videos/, _scripts/, and unit_spine.json only —
    NEVER touches mastery_notes.pdf or any PDF/notes files in output/ or queue/.
  - Completion Gate per unit: prints X/N rendered, size (MB) & duration (mm:ss) of every .mp4,
    any failed episode + exact reason, saves output/<unit_id>/batch_summary.json, and tears down
    all handles cleanly so Kaggle never hangs idle.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from pydantic import ValidationError

from batch_cli import parse_unit_dir_meta
from engine import llm_planner, pipeline, syllabus_gate, tts_engine
from engine.config import (
    DEFAULT_RATE_PCT,
    MAX_SIZE_MB,
    check_ffmpeg,
    fix_tts_pronunciation,
    get_bundle_dirs,
    normalize_unit,
    sanitize_code,
    sanitize_semester,
)
from engine.manifest_r2 import load_or_init_manifest, update_manifest_video
from engine.media_check import run_media_audit
from engine.pdf_extractor import extract_pdf_bytes
from engine.syllabus_gate import (
    UnitSpine,
    build_unit_spine,
    get_episode_sliced_text,
    spine_to_plan_items,
    validate_unit_spine,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VIDEO_ONLY = True
MAX_QUEUE_UNITS = 5
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MAX_TPM = 7200           # conservative cap under 8K TPM
GROQ_MIN_INTERVAL_SEC = 7.0   # <= 8.5 RPM (safely under 10 RPM)
GROQ_MAX_INPUT_CHARS = 7200   # ~2,000 input tokens (stops 56s TPM stalls!)
GROQ_MAX_RETRIES = 4
GROQ_429_BACKOFF_SEC = (10.0, 20.0, 35.0, 50.0)

DEFAULT_MODELS_DIR = Path("/kaggle/working/models")
DEFAULT_KAGGLE_OUTPUT_DIR = Path("/kaggle/working/output")
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.int8.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)
DEFAULT_KOKORO_VOICE = "bm_george"
MIN_VALID_MP4_BYTES = 50_000

_KOKORO_VOICE_MAP = {
    "en-IN-PrabhatNeural": "bm_george",
    "en-IN-NeerjaNeural": "bf_emma",
}

StatusCallback = Optional[Callable[[str], None]]


def _log(msg: str) -> None:
    print(f"[KAGGLE] {msg}", flush=True)


def _mask_tail(val: str) -> str:
    s = (val or "").strip()
    if not s:
        return "missing"
    return "****" if len(s) <= 4 else f"...{s[-4:]}"


def _fmt_duration(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, r = divmod(s, 60)
    return f"{m:02d}:{r:02d}"


# ---------------------------------------------------------------------------
# 1. Secrets Loading (Groq-only required; optional R2 hook env vars)
# ---------------------------------------------------------------------------

def load_secrets() -> Dict[str, str]:
    """Read GROQ_API_KEY via Kaggle UserSecretsClient with os.environ fallback."""
    client = None
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
        _log("Using kaggle_secrets.UserSecretsClient() for secret lookup.")
    except Exception:
        _log("kaggle_secrets unavailable — falling back to os.environ.")

    names = (
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "R2_ENDPOINT_URL",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET_NAME",
        "R2_PUBLIC_BASE_URL",
    )
    out: Dict[str, str] = {}
    for name in names:
        val = ""
        if client is not None:
            try:
                val = (client.get_secret(name) or "").strip()
            except Exception:
                val = ""
        if not val:
            val = (os.getenv(name) or "").strip()
        out[name] = val
        if val:
            os.environ[name] = val

    r2_req = ("R2_ENDPOINT_URL", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME")
    _log(
        f"Secrets check — GROQ_API_KEY={_mask_tail(out['GROQ_API_KEY'])} | "
        f"R2={'configured' if all(out[k] for k in r2_req) else 'disabled (local output only)'}"
    )
    return out


# ---------------------------------------------------------------------------
# 2. Kokoro-ONNX GPU TTS Engine (NO edge-tts)
# ---------------------------------------------------------------------------

_kokoro_instance = None
_kokoro_lock = threading.Lock()


def ensure_kokoro_models(models_dir: Path = DEFAULT_MODELS_DIR) -> Tuple[Path, Path]:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = models_dir / "kokoro-v1.0.int8.onnx"
    voices_path = models_dir / "voices-v1.0.bin"
    for url, dest in ((KOKORO_MODEL_URL, onnx_path), (KOKORO_VOICES_URL, voices_path)):
        if dest.exists() and dest.stat().st_size > 1_000_000:
            _log(f"Kokoro asset cached: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        _log(f"Downloading {dest.name} -> {dest}...")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
        _log(f"Downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return onnx_path, voices_path


def _load_kokoro(models_dir: Path):
    global _kokoro_instance
    with _kokoro_lock:
        if _kokoro_instance is not None:
            return _kokoro_instance
        onnx_path, voices_path = ensure_kokoro_models(models_dir)
        from kokoro_onnx import Kokoro  # type: ignore

        try:
            import onnxruntime as ort  # type: ignore

            providers = ort.get_available_providers()
            _log(f"ONNX Runtime providers: {providers}")
            if "CUDAExecutionProvider" in providers:
                os.environ.setdefault("ONNX_PROVIDER", "CUDAExecutionProvider")
        except Exception as exc:
            _log(f"ONNX provider check skipped: {exc}")

        _kokoro_instance = Kokoro(str(onnx_path), str(voices_path))
        return _kokoro_instance


def _resolve_kokoro_voice(requested_voice: str, default_voice: str = DEFAULT_KOKORO_VOICE) -> Tuple[str, str]:
    v = (requested_voice or "").strip()
    if v in _KOKORO_VOICE_MAP:
        v = _KOKORO_VOICE_MAP[v]
    elif not re.match(r"^[ab][mf]_[a-z]+$", v):
        v = default_voice
    lang = "en-gb" if v.startswith(("bm_", "bf_")) else "en-us"
    return v, lang


def _split_for_kokoro(text: str, max_chars: int = 380) -> List[str]:
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return ["Let us review this step carefully."]
    sentences = re.split(r"(?<=[.!?])\s+", s)
    chunks: List[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            for sp in re.split(r"(?<=[,;:\u2014])\s+", sent):
                sp = sp.strip()
                if not sp:
                    continue
                if len(cur) + len(sp) + 1 <= max_chars:
                    cur = f"{cur} {sp}".strip()
                else:
                    if cur:
                        chunks.append(cur)
                    if len(sp) <= max_chars:
                        cur = sp
                    else:
                        buf = ""
                        for w in sp.split():
                            if len(buf) + len(w) + 1 <= max_chars:
                                buf = f"{buf} {w}".strip()
                            else:
                                if buf:
                                    chunks.append(buf)
                                buf = w
                        cur = buf
            continue
        if len(cur) + len(sent) + 1 <= max_chars:
            cur = f"{cur} {sent}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)
    return chunks or ["Let us review this step carefully."]


def install_kokoro_tts(models_dir: Path, default_kokoro_voice: str = DEFAULT_KOKORO_VOICE) -> None:
    kokoro = _load_kokoro(models_dir)
    ok_ff, ffmpeg_path, ffprobe_path, ff_msg = check_ffmpeg()
    if not ok_ff or not ffmpeg_path or not ffprobe_path:
        raise RuntimeError(ff_msg)

    def _kokoro_synthesize(
        raw_narration: str,
        out_mp3_path: Path,
        voice: str = default_kokoro_voice,
        rate_pct: int = DEFAULT_RATE_PCT,
        max_retries: int = 3,
        status_cb: StatusCallback = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> float:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore

        out_mp3_path = Path(out_mp3_path)
        out_mp3_path.parent.mkdir(parents=True, exist_ok=True)
        clean_text = fix_tts_pronunciation(raw_narration)
        if not clean_text or not re.search(r"[A-Za-z0-9]", clean_text):
            clean_text = "Let us review this step carefully."

        k_voice, lang = _resolve_kokoro_voice(voice, default_voice=default_kokoro_voice)
        speed = max(0.75, min(1.35, 1.0 + float(rate_pct) / 100.0))
        chunks = _split_for_kokoro(clean_text, max_chars=380)

        last_exc: Optional[Exception] = None
        for attempt in range(max_retries):
            wav_tmp = Path(tempfile.mktemp(suffix=".wav", dir=str(out_mp3_path.parent)))
            try:
                parts: List[Any] = []
                sr = 24000
                for idx, chunk in enumerate(chunks):
                    audio, cur_sr = kokoro.create(chunk, voice=k_voice, speed=speed, lang=lang)
                    sr = int(cur_sr)
                    parts.append(np.asarray(audio, dtype=np.float32))
                    if idx + 1 < len(chunks):
                        parts.append(np.zeros(int(sr * 0.06), dtype=np.float32))
                full = np.concatenate(parts) if len(parts) > 1 else parts[0]
                sf.write(str(wav_tmp), full, sr)

                proc = subprocess.run(
                    [
                        ffmpeg_path, "-y", "-i", str(wav_tmp),
                        "-ac", "1", "-ar", "24000",
                        "-codec:a", "libmp3lame", "-b:a", "96k",
                        str(out_mp3_path),
                    ],
                    capture_output=True, text=True, check=False,
                )
                if proc.returncode != 0 or not out_mp3_path.exists() or out_mp3_path.stat().st_size <= 200:
                    shutil.copy2(wav_tmp, out_mp3_path)

                dur = tts_engine.probe_media_duration(out_mp3_path, ffprobe_path=ffprobe_path)
                if status_cb:
                    status_cb(f"Kokoro ({k_voice}, {speed:.2f}x) -> {dur:.1f}s")
                return dur
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    sleep_fn(1.5 * (attempt + 1))
            finally:
                wav_tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Kokoro-ONNX failed after {max_retries} attempts: {last_exc}")

    tts_engine.synthesize_slide_audio = _kokoro_synthesize
    pipeline.synthesize_slide_audio = _kokoro_synthesize
    _log(f"Patched TTS -> Kokoro-ONNX (voice={default_kokoro_voice}; edge-tts disabled).")


# ---------------------------------------------------------------------------
# 3. Pre-Validation Pydantic Coercion (_SpineLLMOutput, EpisodeScript, ExpansionPatch, TightenPatch)
# ---------------------------------------------------------------------------

_VALID_COLORS = {"white", "cyan", "amber", "green", "red"}
_VALID_KINDS = {"line", "formula", "arrow_note", "result", "trap", "question", "diagram_step"}
_VALID_DIAG_TYPES = {"sequence_bar", "flowchart", "comparison", "number_line", "graph", "matrix"}


def _to_int(val: Any, default: int = 1, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    try:
        if isinstance(val, bool):
            out = int(val)
        elif isinstance(val, (int, float)):
            out = int(round(val))
        else:
            m = re.search(r"-?\d+", str(val))
            out = int(m.group(0)) if m else default
    except Exception:
        out = default
    if min_val is not None:
        out = max(min_val, out)
    if max_val is not None:
        out = min(max_val, out)
    return out


def _to_float(val: Any, default: float = 0.0, min_val: Optional[float] = None, max_val: Optional[float] = None) -> float:
    try:
        if isinstance(val, bool):
            out = float(default)
        elif isinstance(val, (int, float)):
            out = float(val)
        else:
            m = re.search(r"-?\d+(?:\.\d+)?", str(val))
            out = float(m.group(0)) if m else default
    except Exception:
        out = default
    if min_val is not None:
        out = max(min_val, out)
    if max_val is not None:
        out = min(max_val, out)
    return out


def _to_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val or "").strip().lower()
    if s in ("true", "yes", "1", "y", "on"):
        return True
    if s in ("false", "no", "0", "n", "off", ""):
        return False
    return default


def _norm_color(val: Any, default: str = "cyan") -> str:
    s = str(val or "").strip().lower()
    if s in _VALID_COLORS:
        return s
    if "yellow" in s or "orange" in s or "gold" in s:
        return "amber"
    if "blue" in s or "teal" in s or "aqua" in s:
        return "cyan"
    if "emerald" in s or "lime" in s:
        return "green"
    if "pink" in s or "crimson" in s or "warn" in s:
        return "red"
    return default


def _norm_kind(val: Any) -> str:
    s = str(val or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in _VALID_KINDS:
        return s
    alias = {
        "bullet": "line", "point": "line", "text": "line", "note": "line", "def": "line",
        "equation": "formula", "eq": "formula", "math": "formula",
        "arrow": "arrow_note", "sub": "arrow_note",
        "key": "result", "summary": "result", "takeaway": "result", "answer": "result",
        "warning": "trap", "mistake": "trap", "exam_trap": "trap",
        "quiz": "question", "pyq": "question", "exam": "question", "q": "question",
        "diagram": "diagram_step", "step": "diagram_step",
    }
    return alias.get(s, "line")


def _extract_json_object(raw_text: str) -> Any:
    """Parse JSON strictly, then sanitize, then auto-repair via json_repair before giving up."""
    raw = raw_text or ""
    cleaned = llm_planner._sanitize_raw_json(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try outermost {...} or [...] slice
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        first_i = cleaned.find(open_ch)
        last_i = cleaned.rfind(close_ch)
        if first_i != -1 and last_i > first_i:
            sub = llm_planner._sanitize_raw_json(cleaned[first_i : last_i + 1])
            try:
                return json.loads(sub)
            except json.JSONDecodeError:
                pass

    # Auto-repair unescaped inner quotes, trailing text, or minor syntax errors via json-repair
    try:
        from json_repair import repair_json  # type: ignore

        repaired_str = repair_json(cleaned, return_objects=False)
        parsed = json.loads(repaired_str)
        _log(f"[JSON REPAIRED] Recovered {len(raw):,}-char LLM JSON via json_repair!")
        return parsed
    except ImportError:
        _log("[WARN] json_repair not installed — cannot auto-repair malformed JSON.")
    except Exception as rep_exc:
        _log(f"[WARN] json_repair failed: {type(rep_exc).__name__}: {rep_exc}")

    return json.loads(cleaned)


def _coerce_diagram(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    dt = str(raw.get("diagram_type") or raw.get("type") or raw.get("kind") or "").strip().lower()
    dt_alias = {
        "table": "comparison", "tchart": "comparison", "t_chart": "comparison", "t-chart": "comparison",
        "compare": "comparison", "flow": "flowchart", "pipeline": "flowchart", "diagram": "flowchart",
        "bar": "sequence_bar", "sequence": "sequence_bar", "dna_bar": "sequence_bar",
        "line": "number_line", "plot": "graph", "chart": "graph", "grid": "matrix",
    }
    dt = dt_alias.get(dt, dt)
    if dt not in _VALID_DIAG_TYPES:
        if raw.get("rows"):
            dt = "comparison"
        elif raw.get("segments"):
            dt = "sequence_bar"
        elif raw.get("nodes"):
            dt = "flowchart"
        elif raw.get("matrix_rows"):
            dt = "matrix"
        else:
            return None

    segs = []
    for s in (raw.get("segments") or []):
        if isinstance(s, str):
            segs.append({"label": s.strip(), "sublabel": "", "color": "cyan", "is_cutout": False, "is_end_mod": False})
        elif isinstance(s, dict):
            segs.append({
                "label": str(s.get("label") or s.get("name") or s.get("text") or "Segment").strip(),
                "sublabel": str(s.get("sublabel") or "").strip(),
                "color": _norm_color(s.get("color"), "cyan"),
                "is_cutout": _to_bool(s.get("is_cutout"), False),
                "is_end_mod": _to_bool(s.get("is_end_mod"), False),
            })

    nodes = []
    for nd in (raw.get("nodes") or []):
        if isinstance(nd, str):
            nodes.append({"label": nd.strip(), "sublabel": "", "color": "cyan"})
        elif isinstance(nd, dict):
            nodes.append({
                "label": str(nd.get("label") or nd.get("title") or nd.get("name") or nd.get("text") or "Step").strip(),
                "sublabel": str(nd.get("sublabel") or "").strip(),
                "color": _norm_color(nd.get("color"), "cyan"),
            })

    edges = []
    for ed in (raw.get("edges") or []):
        if isinstance(ed, dict):
            f_idx = _to_int(ed.get("from_idx", ed.get("from", ed.get("source", 0))), 0, min_val=0)
            t_idx = _to_int(ed.get("to_idx", ed.get("to", ed.get("target", f_idx + 1))), f_idx + 1, min_val=0)
            edges.append({
                "from_idx": f_idx,
                "to_idx": t_idx,
                "label": str(ed.get("label") or "").strip(),
                "color": _norm_color(ed.get("color"), "amber"),
            })

    rows = []
    for r in (raw.get("rows") or []):
        if isinstance(r, (list, tuple)) and len(r) >= 2:
            rows.append({"left": str(r[0]).strip(), "right": str(r[1]).strip()})
        elif isinstance(r, dict):
            rows.append({
                "left": str(r.get("left") or r.get("col1") or r.get("a") or r.get("feature") or "").strip(),
                "right": str(r.get("right") or r.get("col2") or r.get("b") or r.get("value") or "").strip(),
            })

    pts = [[_to_float(p[0], 0.0), _to_float(p[1], 0.0)] for p in (raw.get("points") or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
    direction = str(raw.get("direction") or "horizontal").strip().lower()
    if direction not in ("horizontal", "vertical"):
        direction = "horizontal"
    matrix_rows = [[str(c) for c in row] if isinstance(row, list) else [str(row)] for row in (raw.get("matrix_rows") or [])]

    return {
        "diagram_type": dt,
        "title": str(raw.get("title") or "").strip(),
        "segments": segs,
        "cutout_note": str(raw.get("cutout_note") or "").strip(),
        "result_label": str(raw.get("result_label") or "").strip(),
        "nodes": nodes,
        "edges": edges,
        "direction": direction,
        "left_title": str(raw.get("left_title") or raw.get("col1_title") or "").strip(),
        "right_title": str(raw.get("right_title") or raw.get("col2_title") or "").strip(),
        "rows": rows,
        "axis_min": _to_float(raw.get("axis_min"), 0.0),
        "axis_max": _to_float(raw.get("axis_max"), 10.0),
        "tick_labels": [str(t) for t in (raw.get("tick_labels") or [])],
        "highlight_points": [str(t) for t in (raw.get("highlight_points") or [])],
        "x_label": str(raw.get("x_label") or "x"),
        "y_label": str(raw.get("y_label") or "y"),
        "points": pts,
        "curve_label": str(raw.get("curve_label") or ""),
        "matrix_rows": matrix_rows,
    }


def _coerce_cheat_sheet(raw: Any, fallback_title: str = "Quick Recap") -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    flow_raw = raw.get("mini_flow") or raw.get("flow") or []
    flow_list = [p.strip() for p in re.split(r"→|->|,", flow_raw) if p.strip()] if isinstance(flow_raw, str) else [str(x).strip() for x in flow_raw if str(x).strip()]
    return {
        "core_definition": str(raw.get("core_definition") or raw.get("definition") or fallback_title).strip(),
        "core_formula": str(raw.get("core_formula") or raw.get("formula") or "").strip(),
        "mini_flow": flow_list[:5],
        "top_exam_trap": str(raw.get("top_exam_trap") or raw.get("exam_trap") or raw.get("trap") or "Verify key distinctions carefully.").strip(),
    }


def _coerce_beat(raw: Any, beat_idx: int) -> Dict[str, Any]:
    if isinstance(raw, str):
        return {
            "beat_num": beat_idx, "kind": "line", "tag": "", "text": raw.strip()[:80],
            "sub_points": [], "equation": "", "accent": "white",
            "diagram_stage": 0, "pause_after_sec": 0.0, "narration": raw.strip(),
        }
    if not isinstance(raw, dict):
        raw = {}
    sub_raw = raw.get("sub_points") or raw.get("bullets") or raw.get("checkpoints") or []
    sub_list = [sub_raw.strip()] if isinstance(sub_raw, str) and sub_raw.strip() else ([str(s).strip() for s in sub_raw if str(s).strip()] if isinstance(sub_raw, list) else [])
    text_val = str(raw.get("text") or raw.get("line") or raw.get("content") or raw.get("heading") or "").strip()
    narr_val = str(raw.get("narration") or raw.get("spoken_text") or raw.get("voiceover") or raw.get("script") or text_val or "Let us examine this point carefully.").strip()
    tag_val = re.sub(r"[^A-Z0-9\s\-+/'&:.]", "", str(raw.get("tag") or raw.get("badge") or raw.get("label") or "").upper()).strip()
    return {
        "beat_num": _to_int(raw.get("beat_num", raw.get("beat_number", beat_idx)), beat_idx, min_val=1),
        "kind": _norm_kind(raw.get("kind") or raw.get("type")),
        "tag": tag_val,
        "text": text_val,
        "sub_points": sub_list[:4],
        "equation": str(raw.get("equation") or raw.get("formula") or "").strip(),
        "accent": _norm_color(raw.get("accent") or raw.get("color"), "white"),
        "diagram_stage": _to_int(raw.get("diagram_stage", raw.get("stage", 0)), 0, min_val=0),
        "pause_after_sec": _to_float(raw.get("pause_after_sec", raw.get("pause", 0.0)), 0.0, min_val=0.0, max_val=5.0),
        "narration": narr_val,
    }


def _coerce_board(raw: Any, board_idx: int) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {"title": f"Board {board_idx}", "beats": [raw] if raw else []}
    beats_raw = raw.get("beats") or raw.get("items") or raw.get("lines") or []
    if isinstance(beats_raw, dict):
        beats_raw = [beats_raw]
    beats = [_coerce_beat(bt, i + 1) for i, bt in enumerate(beats_raw)] or [_coerce_beat("Key concept summary.", 1)]
    title = str(raw.get("title") or raw.get("headline") or raw.get("heading") or f"Board {board_idx}").strip()
    cs = _coerce_cheat_sheet(raw.get("cheat_sheet"), fallback_title=title)
    is_cs = _to_bool(raw.get("is_cheat_sheet"), False) or (cs is not None)
    return {
        "board_num": _to_int(raw.get("board_num", raw.get("board_number", board_idx)), board_idx, min_val=1),
        "section_tag": str(raw.get("section_tag") or raw.get("section") or "").strip(),
        "title": title,
        "diagram": _coerce_diagram(raw.get("diagram")),
        "is_cheat_sheet": is_cs,
        "cheat_sheet": cs,
        "beats": beats,
    }


def coerce_payload_for_schema(data: Any, schema_cls) -> Any:
    """Normalize common LLM JSON quirks before strict Pydantic validation."""
    name = schema_cls.__name__

    if name == "_SpineLLMOutput" and isinstance(data, dict):
        pcs = []
        for pc in (data.get("page_classifications") or []):
            if not isinstance(pc, dict):
                continue
            st = str(pc.get("status") or "IN_SYLLABUS").strip().upper()
            if "OUT" in st:
                st = "OUT_OF_SYLLABUS"
            elif "GAP" in st:
                st = "SYLLABUS_GAP"
            else:
                st = "IN_SYLLABUS"
            pcs.append({
                "page_num": _to_int(pc.get("page_num", pc.get("page", 1)), 1, min_val=1),
                "status": st,
                "topic_label": str(pc.get("topic_label") or pc.get("topic") or "").strip(),
                "reason": str(pc.get("reason") or "").strip(),
            })
        gaps = []
        for g in (data.get("syllabus_gaps") or []):
            if isinstance(g, str):
                gaps.append({"topic": g.strip(), "syllabus_line": "", "assigned_ep_num": 1, "source": "ai_synthesized"})
            elif isinstance(g, dict):
                gaps.append({
                    "topic": str(g.get("topic") or "").strip(),
                    "syllabus_line": str(g.get("syllabus_line") or "").strip(),
                    "assigned_ep_num": _to_int(g.get("assigned_ep_num", 1), 1, min_val=1, max_val=10),
                    "source": "ai_synthesized",
                })
        eps = []
        for idx, ep in enumerate(data.get("episodes") or [], start=1):
            if not isinstance(ep, dict):
                continue
            src = str(ep.get("source") or "pdf").strip().lower()
            if src not in ("pdf", "ai_synthesized", "mixed"):
                src = "pdf"
            in_p = [_to_int(p, 1, min_val=1) for p in (ep.get("in_syllabus_pages") or [])]
            eps.append({
                "ep_num": _to_int(ep.get("ep_num", idx), idx, min_val=1, max_val=10),
                "title": str(ep.get("title") or f"Episode {idx}").strip(),
                "pdf_pages": str(ep.get("pdf_pages") or "").strip(),
                "in_syllabus_pages": in_p,
                "scope_summary": str(ep.get("scope_summary") or ep.get("summary") or "").strip(),
                "key_terms": [str(t).strip() for t in (ep.get("key_terms") or []) if str(t).strip()],
                "gap_topics": [str(t).strip() for t in (ep.get("gap_topics") or []) if str(t).strip()],
                "source": src,
                "forbidden_topics": [],
            })
        return {
            "unit_title": str(data.get("unit_title") or "Unit").strip(),
            "page_classifications": pcs,
            "syllabus_gaps": gaps,
            "episodes": eps,
        }

    if name == "EpisodeScript" and isinstance(data, dict):
        boards_raw = data.get("boards") or data.get("boards_list") or data.get("slides") or []
        if isinstance(boards_raw, dict):
            boards_raw = [boards_raw]
        ep_num = _to_int(data.get("ep_num", data.get("episode_number", 1)), 1, min_val=1, max_val=10)
        tot = _to_int(data.get("total_episodes", data.get("total", 6)), 6, min_val=1, max_val=10)
        return {
            "ep_num": ep_num,
            "total_episodes": tot,
            "episode_label": str(data.get("episode_label") or f"VIDEO {ep_num} OF {tot}").strip(),
            "title": str(data.get("title") or data.get("episode_title") or f"Episode {ep_num}").strip(),
            "subtitle": str(data.get("subtitle") or "").strip(),
            "used_model": str(data.get("used_model") or "").strip(),
            "models_used": list(data.get("models_used") or []),
            "isolation_warnings": list(data.get("isolation_warnings") or []),
            "boards": [_coerce_board(b, i + 1) for i, b in enumerate(boards_raw)],
        }

    if name == "ExpansionPatch":
        if isinstance(data, list):
            boards_raw = data
        elif isinstance(data, dict):
            boards_raw = (
                data.get("extra_boards")
                or data.get("boards")
                or data.get("new_boards")
                or data.get("extra")
                or ([data["board"]] if isinstance(data.get("board"), dict) else [])
            )
            if isinstance(boards_raw, dict):
                boards_raw = [boards_raw]
        else:
            boards_raw = []
        return {"extra_boards": [_coerce_board(b, i + 1) for i, b in enumerate(boards_raw)]}

    if name == "TightenPatch" and isinstance(data, dict):
        items_raw = data.get("items") or data.get("narrations") or []
        fixed = []
        for it in items_raw:
            if isinstance(it, dict):
                fixed.append({
                    "board_num": _to_int(it.get("board_num", it.get("board", 1)), 1, min_val=1),
                    "beat_num": _to_int(it.get("beat_num", it.get("beat", 1)), 1, min_val=1),
                    "narration": str(it.get("narration") or it.get("text") or "").strip(),
                })
        return {"items": fixed}

    return data


def _format_validation_errors(exc: ValidationError, max_errors: int = 8) -> str:
    lines = []
    for e in exc.errors()[:max_errors]:
        loc = ".".join(str(p) for p in e.get("loc", ()))
        lines.append(f"- {loc}: {e.get('msg')} (got {str(e.get('input'))[:60]!r})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Groq-Only Rate-Limited Caller (<= 7,200 TPM / <= 10 RPM + Error Feedback)
# ---------------------------------------------------------------------------

class GroqRateLimiter:
    """Rolling 60s token bucket + minimum inter-request gap (<= 7,200 TPM, >= 7.0s spacing)."""

    def __init__(self, max_tpm: int = GROQ_MAX_TPM, min_interval_sec: float = GROQ_MIN_INTERVAL_SEC) -> None:
        self.max_tpm = max_tpm
        self.min_interval_sec = min_interval_sec
        self._lock = threading.Lock()
        self._last_ts: float = 0.0
        self._window: Deque[Tuple[float, int]] = deque()

    def wait_for_budget(self, est_tokens: int, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        with self._lock:
            now = time.monotonic()
            while self._window and (now - self._window[0][0]) >= 60.0:
                self._window.popleft()
            wait_interval = max(0.0, self.min_interval_sec - (now - self._last_ts)) if self._last_ts > 0 else 0.0
            used_tokens = sum(t for _, t in self._window)
            wait_tpm = 0.0
            if self._window and (used_tokens + est_tokens) > self.max_tpm:
                oldest_ts = self._window[0][0]
                wait_tpm = max(1.0, 60.5 - (now - oldest_ts))
            wait = max(wait_interval, wait_tpm)
            if wait > 0.0:
                reason = "TPM window" if wait_tpm > wait_interval else "RPM spacing"
                _log(f"[GROQ PACE] Waiting {wait:.1f}s ({reason}: {used_tokens}+{est_tokens}/{self.max_tpm} tok/min)...")
                sleep_fn(wait)
                now = time.monotonic()
                while self._window and (now - self._window[0][0]) >= 60.0:
                    self._window.popleft()
            self._last_ts = now
            self._window.append((now, max(100, est_tokens)))


def _chunk_prompt_for_groq(user_prompt: str, max_chars: int = GROQ_MAX_INPUT_CHARS) -> str:
    txt = (user_prompt or "").strip()
    if len(txt) <= max_chars:
        return txt
    marker = re.search(r"(===\s*(?:MASTERY NOTES|ASSIGNED PDF|BASE LEARNING|IN_SYLLABUS|SOURCE).*?===)", txt)
    if marker and marker.start() < max_chars // 2:
        prefix = txt[: marker.end()].strip()
        source = txt[marker.end() :].strip()
        budget = max(1200, max_chars - len(prefix) - 180)
        head = int(budget * 0.65)
        tail = budget - head
        return f"{prefix}\n{source[:head].rstrip()}\n\n[...middle trimmed for 7.2K TPM budget...]\n\n{source[-tail:].lstrip()}"
    head = int(max_chars * 0.72)
    tail = max_chars - head - 80
    return f"{txt[:head].rstrip()}\n\n[...trimmed for 7.2K TPM budget...]\n\n{txt[-tail:].lstrip()}"


_COMPACT_SCHEMAS: Dict[str, str] = {
    "EpisodeScript": (
        '{"ep_num":1,"total_episodes":6,"episode_label":"VIDEO 1 OF 6","title":"...","subtitle":"...",'
        '"boards":[{"board_num":1,"section_tag":"HOOK|CORE|EXAMPLE|TRAP|EXAM|CHEAT SHEET","title":"...",'
        '"diagram":null,"is_cheat_sheet":false,"cheat_sheet":null,'
        '"beats":[{"beat_num":1,"kind":"line|formula|arrow_note|result|trap|question|diagram_step",'
        '"tag":"HOOK|DEF|EX|TRAP|2M|4M|12M|KEY|SHEET","text":"<=12 words","sub_points":["cp1","cp2"],'
        '"equation":"","accent":"white|cyan|amber|green|red","diagram_stage":0,"pause_after_sec":0.0,'
        '"narration":"conversational spoken text (80-120 words per board, single quotes only)"}]}]}\n'
        'Optional diagram: {"diagram_type":"flowchart|comparison|sequence_bar","title":"...","nodes":[{"label":"...","color":"cyan"}],'
        '"edges":[{"from_idx":0,"to_idx":1,"label":""}],"left_title":"","right_title":"","rows":[{"left":"...","right":"..."}]}.\n'
        'Final board cheat_sheet: {"core_definition":"...","core_formula":"","mini_flow":["A","B","C"],"top_exam_trap":"..."}.'
    ),
    "ExpansionPatch": (
        '{"extra_boards":[{"board_num":1,"section_tag":"DEEP DIVE","title":"...","diagram":null,'
        '"beats":[{"beat_num":1,"kind":"line|formula|arrow_note|result|trap|question|diagram_step",'
        '"tag":"EX|TRAP|KEY","text":"<=12 words","sub_points":[],"equation":"","accent":"cyan",'
        '"diagram_stage":0,"pause_after_sec":0.0,"narration":"rich spoken walkthrough (60-110 words, single quotes only)"}]}]}'
    ),
    "_SpineLLMOutput": (
        '{"unit_title":"...","episodes":[{"ep_num":1,"title":"...","pdf_pages":"Pages 1-15",'
        '"in_syllabus_pages":[1,2,3],"scope_summary":"<=16 words","key_terms":["t1"],"gap_topics":[],"source":"pdf"}],'
        '"syllabus_gaps":[{"topic":"...","syllabus_line":"...","assigned_ep_num":1,"source":"ai_synthesized"}],'
        '"page_classifications":[]}'
    ),
    "TightenPatch": '{"items":[{"board_num":1,"beat_num":1,"narration":"tightened spoken text"}]}',
}


def _is_groq_json_400_error(exc: Exception) -> bool:
    """Detect Groq 400 BadRequestError for server-side JSON validation/generation failures."""
    err_low = str(exc).lower()
    err_name_low = type(exc).__name__.lower()
    status_code = getattr(exc, "status_code", None)
    is_400 = (status_code == 400) or ("400" in err_low) or ("badrequest" in err_name_low)
    is_json_fail = (
        "failed to validate json" in err_low
        or "failed to generate json" in err_low
        or "json_validate_failed" in err_low
    )
    return is_400 and is_json_fail


def _extract_failed_generation(exc: Exception) -> str:
    """Extract `failed_generation` string from a Groq BadRequestError body/response/message."""
    def _pull_from_obj(obj: Any) -> str:
        if isinstance(obj, dict):
            err = obj.get("error")
            if isinstance(err, dict):
                fg = err.get("failed_generation")
                if isinstance(fg, str) and fg.strip():
                    return fg.strip()
            fg = obj.get("failed_generation")
            if isinstance(fg, str) and fg.strip():
                return fg.strip()
        return ""

    # 1. openai SDK BadRequestError.body
    fg = _pull_from_obj(getattr(exc, "body", None))
    if fg:
        return fg

    # 2. httpx response JSON
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            fg = _pull_from_obj(resp.json())
            if fg:
                return fg
        except Exception:
            pass

    # 3. Fallback: parse embedded JSON/dict fragment from str(exc)
    msg = str(exc)
    if "failed_generation" in msg:
        for pat in (
            r'"failed_generation"\s*:\s*"((?:\\.|[^"\\])*)"',
            r"'failed_generation'\s*:\s*'((?:\\.|[^'\\])*)'",
        ):
            m = re.search(pat, msg, flags=re.DOTALL)
            if m:
                raw_frag = m.group(1)
                try:
                    return bytes(raw_frag, "utf-8").decode("unicode_escape").strip()
                except Exception:
                    return raw_frag.strip()
    return ""


def call_groq_with_retry(
    groq_api_key: str,
    groq_model: str,
    system_prompt: str,
    user_prompt: str,
    schema_cls,
    rate_limiter: GroqRateLimiter,
    max_retries: int = GROQ_MAX_RETRIES,
    max_tokens: int = 4096,
    status_cb: StatusCallback = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    initial_response_format: str = "json_object",
):
    from openai import OpenAI  # type: ignore

    if not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Set it in Kaggle Secrets or os.environ.")

    compact_schema = _COMPACT_SCHEMAS.get(schema_cls.__name__)
    if not compact_schema:
        raw_schema = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
        compact_schema = raw_schema[:2200]
    full_system = (
        f"{system_prompt}\n\n"
        "STRICT JSON RULES:\n"
        "- Never put literal double quotes inside string values; use single quotes instead (e.g. 'cell', not \"cell\").\n"
        "- Return ONLY one complete, valid JSON object matching this schema (no markdown fences, no commentary):\n"
        f"{compact_schema}"
    )
    base_user = _chunk_prompt_for_groq(user_prompt, max_chars=GROQ_MAX_INPUT_CHARS)
    cur_user = base_user
    last_raw = ""
    last_exc: Optional[Exception] = None
    # Mode progression on JSON 400 errors: json_schema -> json_object -> none
    response_format_mode = initial_response_format if initial_response_format in ("json_schema", "json_object", "none") else "json_object"
    is_gpt_oss = "gpt-oss" in (groq_model or "").lower()
    use_reasoning_effort = is_gpt_oss
    boost_completion_tokens = False

    def _validate_raw_json(raw_text: str):
        parsed = _extract_json_object(raw_text)
        coerced = coerce_payload_for_schema(parsed, schema_cls)
        validated = schema_cls.model_validate(coerced)
        if schema_cls.__name__ == "_SpineLLMOutput":
            ep_count = len(getattr(validated, "episodes", None) or [])
            if ep_count < 3:
                raise ValueError(
                    f"_SpineLLMOutput returned only {ep_count} episodes — "
                    "`episodes` must contain 5 to 7 non-overlapping episodes (minimum 3)."
                )
            out_set = {
                pc.page_num
                for pc in (getattr(validated, "page_classifications", None) or [])
                if getattr(pc, "status", "") == "OUT_OF_SYLLABUS"
            }
            in_set = {
                pc.page_num
                for pc in (getattr(validated, "page_classifications", None) or [])
                if getattr(pc, "status", "") == "IN_SYLLABUS"
            }
            for ep in (getattr(validated, "episodes", None) or []):
                in_set.update(getattr(ep, "in_syllabus_pages", None) or [])
            in_set -= out_set
            if len(out_set) > len(in_set):
                raise ValueError(
                    f"_SpineLLMOutput rejected too many pages: OUT_OF_SYLLABUS ({len(out_set)}) > "
                    f"IN_SYLLABUS ({len(in_set)}). Do NOT drop unit pages — treat unit material as IN_SYLLABUS."
                )
        return validated

    def _step_down_response_format(reason: str) -> None:
        nonlocal response_format_mode
        prev_mode = response_format_mode
        if response_format_mode == "json_schema":
            response_format_mode = "json_object"
        elif response_format_mode == "json_object":
            response_format_mode = "none"
        else:
            return
        _log(f"[GROQ 400 FALLBACK] {reason}: response_format {prev_mode} -> {response_format_mode}")

    with OpenAI(api_key=groq_api_key, base_url=GROQ_BASE_URL) as client:
        for attempt in range(1, max_retries + 2):
            est_in = int((len(full_system) + len(cur_user)) / 3.6)
            est_reserve = est_in + min(1200, max(500, max_tokens // 4))
            rate_limiter.wait_for_budget(est_tokens=est_reserve, sleep_fn=sleep_fn)
            # For gpt-oss reasoning models, boost completion budget on ExpansionPatch / retries / repair
            if is_gpt_oss and (
                schema_cls.__name__ == "ExpansionPatch"
                or boost_completion_tokens
                or attempt > 1
            ):
                req_max_tokens = max(max_tokens, 6144)
                req_max_tokens = min(req_max_tokens, 8192)
            else:
                req_max_tokens = max_tokens
            eff_tag = "low" if (is_gpt_oss and use_reasoning_effort) else "default"
            msg = (
                f"[GROQ] {schema_cls.__name__} via {groq_model} "
                f"(attempt {attempt}/{max_retries + 1}, fmt={response_format_mode}, "
                f"max_tok={req_max_tokens}, effort={eff_tag}, ~{est_in} in-tok)"
            )
            _log(msg)
            if status_cb:
                status_cb(msg)
            try:
                req_kwargs: Dict[str, Any] = {
                    "model": groq_model,
                    "messages": [
                        {"role": "system", "content": full_system},
                        {"role": "user", "content": cur_user},
                    ],
                }
                if is_gpt_oss:
                    req_kwargs["max_completion_tokens"] = req_max_tokens
                    if use_reasoning_effort:
                        req_kwargs["reasoning_effort"] = "low"
                else:
                    req_kwargs["max_tokens"] = req_max_tokens
                if response_format_mode == "json_schema":
                    req_kwargs["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_cls.__name__,
                            "strict": True,
                            "schema": schema_cls.model_json_schema(),
                        },
                    }
                elif response_format_mode == "json_object":
                    req_kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**req_kwargs)
                choice0 = resp.choices[0]
                last_raw = (choice0.message.content or "").strip()
                if not last_raw:
                    finish_r = getattr(choice0, "finish_reason", "unknown")
                    raise RuntimeError(f"Groq returned empty content (finish_reason={finish_r}).")
            except Exception as exc:
                last_exc = exc
                err_low = str(exc).lower()

                # Gracefully drop reasoning_effort if a model/endpoint rejects it
                if use_reasoning_effort and "reasoning_effort" in err_low:
                    _log("[GROQ] reasoning_effort parameter unsupported — retrying without it.")
                    use_reasoning_effort = False
                    continue

                # Handle empty content immediately (e.g., reasoning tokens ate budget or fmt=none stalled)
                if "empty content" in err_low:
                    boost_completion_tokens = True
                    prev_mode = response_format_mode
                    if response_format_mode == "none":
                        response_format_mode = "json_object"
                        _log(
                            f"[GROQ EMPTY CONTENT] {schema_cls.__name__} returned empty content in fmt=none — "
                            f"switching {prev_mode} -> json_object with compact prompt immediately."
                        )
                    else:
                        _log(
                            f"[GROQ EMPTY CONTENT] {schema_cls.__name__} returned empty content (fmt={prev_mode}) — "
                            "compacting prompt and boosting completion budget."
                        )
                    if attempt <= max_retries:
                        compact_base = _chunk_prompt_for_groq(base_user, max_chars=int(GROQ_MAX_INPUT_CHARS * 0.65))
                        cur_user = (
                            f"{compact_base}\n\n"
                            "CRITICAL: Return ONLY the compact, complete valid JSON object immediately. "
                            "Minimize internal reasoning and do not leave content empty."
                        )
                        continue
                    raise

                # Handle Groq 400 BadRequestError: "Failed to validate JSON" / "Failed to generate JSON"
                if _is_groq_json_400_error(exc):
                    failed_gen = _extract_failed_generation(exc)
                    if failed_gen:
                        last_raw = failed_gen
                        try:
                            validated = _validate_raw_json(failed_gen)
                            _log(
                                f"[GROQ 400 RECOVERED] Extracted & repaired failed_generation "
                                f"for {schema_cls.__name__} (chars={len(failed_gen)})."
                            )
                            return validated, groq_model
                        except ValidationError as ve:
                            last_exc = ve
                            concise_err = _format_validation_errors(ve)
                            _log(
                                f"[GROQ 400] failed_generation parsed but failed Pydantic "
                                f"for {schema_cls.__name__}:\n{concise_err}"
                            )
                            _step_down_response_format("400 failed_generation schema mismatch")
                            if attempt <= max_retries:
                                cur_user = (
                                    f"Your previous JSON for `{schema_cls.__name__}` failed validation on these exact fields:\n"
                                    f"{concise_err}\n\n"
                                    "FIX ONLY the failing fields above (use single quotes inside text) and return the COMPLETE valid JSON object.\n"
                                    f"PREVIOUS JSON (truncated safely):\n{failed_gen[:6500]}"
                                )
                                continue
                            raise
                        except ValueError as ve:
                            if schema_cls.__name__ == "_SpineLLMOutput" and (
                                "episodes" in str(ve) or "OUT_OF_SYLLABUS" in str(ve)
                            ):
                                last_exc = RuntimeError(
                                    f"{ve} (refusing to lock or save invalid unit_spine.json; chars={len(failed_gen)})"
                                )
                                _log(f"[SPINE ERROR] {schema_cls.__name__} from failed_generation: {ve}")
                                _step_down_response_format("400 spine validation failure")
                                if attempt <= max_retries:
                                    cur_user = (
                                        f"{base_user}\n\n"
                                        f"CRITICAL RETRY: Your previous JSON failed spine validation: {ve}\n"
                                        "Output `episodes` FIRST with 5 to 7 non-empty episode objects covering the full unit. "
                                        "Leave `page_classifications: []` unless a page is indisputably unrelated. "
                                        "Return ONE complete, strictly valid JSON object (use single quotes inside text)."
                                    )
                                    continue
                                raise last_exc
                            snippet = repr(failed_gen[:200])
                            _log(
                                f"[GROQ 400] failed_generation repair failed for {schema_cls.__name__} "
                                f"(chars={len(failed_gen)}): {snippet} | err={ve}"
                            )
                        except json.JSONDecodeError as je:
                            snippet = repr(failed_gen[:200])
                            _log(
                                f"[GROQ 400] failed_generation repair failed for {schema_cls.__name__} "
                                f"(chars={len(failed_gen)}): {snippet} | err={je}"
                            )
                    else:
                        _log(
                            f"[GROQ 400] {schema_cls.__name__} JSON validation/generation error "
                            f"(no failed_generation body returned): {str(exc)[:220]}"
                        )

                    _step_down_response_format("400 JSON validate/generate error")
                    if attempt <= max_retries:
                        cur_user = (
                            f"{base_user}\n\n"
                            "CRITICAL RETRY: Your previous output triggered a server-side JSON validation/generation error. "
                            "Never put literal double quotes inside string values (use single quotes only) "
                            "and return ONE complete, strictly valid JSON object matching the schema."
                        )
                        continue
                    raise

                # Gracefully drop response_format if a Groq model rejects json_object/json_schema
                if response_format_mode != "none" and ("response_format" in err_low or "json_object" in err_low or "json_schema" in err_low):
                    _step_down_response_format("response_format unsupported")
                    continue
                err_name_low = type(exc).__name__.lower()
                is_429 = (
                    "ratelimit" in err_name_low
                    or "429" in err_low
                    or "rate_limit" in err_low
                    or "rate limit" in err_low
                    or "tpm" in err_low
                )
                if attempt <= max_retries:
                    hint = llm_planner._extract_retry_after_seconds(exc)
                    if is_429:
                        wait = max(65.0, (hint + 2.0) if hint else 65.0)
                    else:
                        base_wait = GROQ_429_BACKOFF_SEC[min(attempt - 1, len(GROQ_429_BACKOFF_SEC) - 1)]
                        wait = base_wait + random.uniform(1.0, 3.0)
                    _log(f"[GROQ RETRY] {type(exc).__name__}: {str(exc)[:140]} — waiting {wait:.1f}s")
                    sleep_fn(wait)
                    if is_429:
                        with rate_limiter._lock:
                            rate_limiter._window.clear()
                        cur_user = _chunk_prompt_for_groq(base_user, max_chars=int(GROQ_MAX_INPUT_CHARS * 0.78))
                    continue
                raise

            try:
                return _validate_raw_json(last_raw), groq_model
            except ValueError as ve:
                if isinstance(ve, ValidationError):
                    last_exc = ve
                    concise_err = _format_validation_errors(ve)
                    _log(f"[PYDANTIC ERROR] {schema_cls.__name__} attempt {attempt}:\n{concise_err}")
                    if attempt <= max_retries:
                        cur_user = (
                            f"Your previous JSON for `{schema_cls.__name__}` failed validation on these exact fields:\n"
                            f"{concise_err}\n\n"
                            "FIX ONLY the failing fields above (use single quotes inside text) and return the COMPLETE valid JSON object.\n"
                            f"PREVIOUS JSON (truncated safely):\n{last_raw[:6500]}"
                        )
                        continue
                    raise
                if schema_cls.__name__ == "_SpineLLMOutput" and (
                    "episodes" in str(ve) or "OUT_OF_SYLLABUS" in str(ve)
                ):
                    last_exc = RuntimeError(
                        f"{ve} (refusing to lock or save invalid unit_spine.json; chars={len(last_raw)})"
                    )
                    _log(f"[SPINE ERROR] {schema_cls.__name__} attempt {attempt}: {ve} (chars={len(last_raw)})")
                    if attempt <= max_retries:
                        cur_user = (
                            f"{base_user}\n\n"
                            f"CRITICAL RETRY: Your previous JSON failed spine validation: {ve}\n"
                            "Output `episodes` FIRST with 5 to 7 non-empty episode objects covering the full unit "
                            "(each with ep_num, title, pdf_pages, in_syllabus_pages, scope_summary, key_terms). "
                            "Leave `page_classifications: []` unless a page is indisputably unrelated. "
                            "Return ONE complete, strictly valid JSON object (use single quotes inside text)."
                        )
                        continue
                    raise last_exc
                raise
            except json.JSONDecodeError as je:
                last_exc = je
                _log(f"[JSON ERROR] {schema_cls.__name__} attempt {attempt}: {je} (chars={len(last_raw)})")
                if attempt <= max_retries:
                    cur_user = (
                        f"{base_user}\n\n"
                        f"CRITICAL RETRY: Your previous reply was invalid JSON ({je}). "
                        "Never put literal double quotes inside strings (use single quotes only) "
                        "and return ONE complete, strictly valid JSON object."
                    )
                    continue
                raise

    raise last_exc if last_exc else RuntimeError(f"Groq failed for {schema_cls.__name__}.")


def install_groq_only_router(
    groq_api_key: str,
    groq_model: str = DEFAULT_GROQ_MODEL,
    min_interval_sec: float = GROQ_MIN_INTERVAL_SEC,
    max_tpm: int = GROQ_MAX_TPM,
) -> GroqRateLimiter:
    """Patch call_tier_structured_json in BOTH llm_planner & syllabus_gate to Groq-only."""
    limiter = GroqRateLimiter(max_tpm=max_tpm, min_interval_sec=min_interval_sec)

    def _groq_call(
        api_key: str,
        tier: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls,
        locked_high_model: Optional[str] = None,
        key_label: str = "Groq",
        max_output_tokens: int = 4096,
        json_retries_per_model: int = 2,
        status_cb: StatusCallback = None,
        **kwargs,
    ):
        return call_groq_with_retry(
            groq_api_key=groq_api_key or api_key,
            groq_model=groq_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=schema_cls,
            rate_limiter=limiter,
            max_retries=GROQ_MAX_RETRIES,
            max_tokens=min(6000, max(2048, int(max_output_tokens))),
            status_cb=status_cb,
        )

    llm_planner.call_tier_structured_json = _groq_call
    syllabus_gate.call_tier_structured_json = _groq_call
    _log(f"Patched LLM router -> GROQ-ONLY ({groq_model}, <= {max_tpm} TPM, >= {min_interval_sec:.1f}s gap).")
    return limiter


# ---------------------------------------------------------------------------
# 5. Real PYQ Matcher (SRM 2M / 4M / 12M — Year + Slot/Set + Marks!)
# ---------------------------------------------------------------------------

_PYQ_STOP = {
    "the", "and", "for", "with", "from", "into", "that", "this", "what", "when", "where",
    "unit", "part", "explain", "define", "write", "notes", "compare", "differentiate",
    "describe", "briefly", "detail", "diagram", "example", "short", "long", "questions",
    "basics", "introduction", "overview", "structure", "function", "functions", "process",
    "types", "cell", "cells", "cellular", "major", "state", "name", "give", "role", "list",
    "model", "system", "systems", "analogies", "analogy", "computing", "computer",
    "principles", "associated", "called", "based", "between", "development", "proposed",
    "difference", "differences", "biology", "biological", "chapter", "topic",
}


def _pyq_tokens(text: str) -> Set[str]:
    return {w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", (text or "").lower()) if w not in _PYQ_STOP and len(w) >= 4}


def _load_pyq_entries(pyq_path: Path) -> List[Dict[str, str]]:
    """Load verified PYQs preserving year/session, slot/set, marks (2M/4M/12M), topic tags, question."""
    raw = json.loads(pyq_path.read_text(encoding="utf-8", errors="replace"))
    entries: List[Dict[str, str]] = []

    def _norm_item(it: Dict[str, Any], default_marks: str = "") -> Optional[Dict[str, str]]:
        q = str(it.get("question") or it.get("q") or it.get("text") or "").strip()
        if not q:
            return None
        marks = str(it.get("marks") or it.get("mark_tier") or default_marks or "").strip().upper()
        if marks and marks.isdigit():
            marks = f"{marks}M"
        year = str(it.get("year") or "").strip()
        session = str(it.get("session") or it.get("exam") or year or "PYQ").strip()
        if year and year not in session:
            session = f"{year} {session}".strip()
        slot_val = str(it.get("slot") or "").strip()
        set_val = str(it.get("set") or "").strip()
        paper_val = str(it.get("paper") or "").strip()
        slot_parts: List[str] = []
        if slot_val:
            slot_parts.append(slot_val if slot_val.lower().startswith("slot") else f"Slot {slot_val}")
        if set_val:
            slot_parts.append(set_val if set_val.lower().startswith("set") else f"Set {set_val}")
        if paper_val:
            slot_parts.append(paper_val)
        cite = f"{session} - {' '.join(slot_parts)}" if slot_parts else session
        topic = str(it.get("topic") or it.get("tag") or "").strip()
        tags = it.get("tags") or it.get("topic_tags") or []
        tag_str = " ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags)
        return {"question": q, "marks": marks, "session": cite, "topic": topic, "tags": tag_str}

    if isinstance(raw, list):
        for it in raw:
            if isinstance(it, dict):
                n = _norm_item(it)
                if n:
                    entries.append(n)
    elif isinstance(raw, dict):
        for tier_key, tier_lbl in (("tier_2m", "2M"), ("tier_4m", "4M"), ("tier_12m", "12M")):
            if isinstance(raw.get(tier_key), list):
                for it in raw[tier_key]:
                    if isinstance(it, dict):
                        n = _norm_item(it, default_marks=tier_lbl)
                        if n:
                            entries.append(n)
        for list_key in ("questions", "pyqs", "items"):
            if isinstance(raw.get(list_key), list):
                for it in raw[list_key]:
                    if isinstance(it, dict):
                        n = _norm_item(it)
                        if n:
                            entries.append(n)
    return entries


def build_pyq_context_for_episode(
    pyq_entries: List[Dict[str, str]],
    ep_title: str,
    ep_scope: str,
    key_terms: List[str],
) -> Tuple[str, List[Dict[str, str]]]:
    if not pyq_entries:
        _log(f"[PYQ] Warning: no pyq_bank.json entries for '{ep_title}' — using Practice Pattern notice.")
        return (
            "EXAM WALKTHROUGH PYQ RULE (SRM 2M / 4M / 12M PATTERN):\n"
            "- No `pyq_bank.json` entries available for this unit.\n"
            "- Label every question: `Practice pattern — no direct PYQ tagged for this topic`.\n"
            "- STRICTLY FORBIDDEN: do NOT fabricate any year, slot, set, or fake PYQ!",
            [],
        )

    ep_title_toks = _pyq_tokens(f"{ep_title} {' '.join(key_terms)}")
    ep_toks = _pyq_tokens(f"{ep_title} {ep_scope} {' '.join(key_terms)}")
    scored: List[Tuple[int, Dict[str, str]]] = []
    for item in pyq_entries:
        # Ignore bare syllabus codes like 'S1', 'S2', 'S3' inside topic field
        q_toks = _pyq_tokens(f"{item.get('topic', '')} {item.get('tags', '')} {item.get('question', '')}")
        overlap_all = ep_toks & q_toks
        overlap_core = ep_title_toks & q_toks
        # Strict match: >=2 distinctive token hits OR >=1 highly specific >=6-char title/key_term match
        strong_single = any(len(tok) >= 6 for tok in overlap_core)
        if len(overlap_all) >= 2 or strong_single:
            scored.append((len(overlap_core) * 2 + len(overlap_all), item))
    scored.sort(key=lambda pair: pair[0], reverse=True)

    selected: List[Dict[str, str]] = []
    picked_tiers: Set[str] = set()
    for _, item in scored:
        raw_m = str(item.get("marks", "")).strip().upper()
        m = raw_m if raw_m in ("2M", "4M", "12M") else "4M"
        if m not in picked_tiers:
            selected.append(item)
            picked_tiers.add(m)
        if len(picked_tiers) >= 3:
            break

    if not selected:
        _log(f"[PYQ] Warning: zero matching PYQs tagged for '{ep_title}'.")
        return (
            "EXAM WALKTHROUGH PYQ RULE (SRM 2M / 4M / 12M PATTERN):\n"
            f"- Zero entries in `pyq_bank.json` matched '{ep_title}'.\n"
            "- Display clean note: `Practice pattern — no direct PYQ tagged for this topic`.\n"
            "- STRICTLY FORBIDDEN: do NOT fabricate any year, slot, set, or fake PYQ!",
            [],
        )

    lines = ["REAL MATCHED PYQs (CITE EXACT YEAR/SLOT & MARKS — DO NOT INVENT FAKE PYQs):"]
    for it in selected:
        lines.append(f"- [{it.get('session', 'PYQ')} | {it.get('marks', '4M')}] {it.get('question', '')}")
    lines.append("Cover these exact questions on the penultimate 2M / 4M / 12M SRM Exam Walkthrough board.")
    return "\n".join(lines), selected


# ---------------------------------------------------------------------------
# 5b. Free Automatic Pre-Render Python QA Gate (Blocks Broken Scripts!)
# ---------------------------------------------------------------------------

_TRUNCATED_END_RE = re.compile(
    r"(?:\b(?:of|the|and|or|to|with|for|in|on|at|by|from|as|is|are|was|were|that|which|a|an)|[:,;])$",
    re.IGNORECASE,
)
_PLACEHOLDER_BOARD_RE = re.compile(
    r"^(?:diagram|illustration|figure|image|visual|drawing|sketch|schematic)\s+of\b|"
    r"\bstructural\s+sketch\b|\bdiagram\s+placeholder\b|\bvisual\s+placeholder\b|"
    r"\b(?:plant|animal|eukaryotic|prokaryotic)\s+cell\s+with\s+labeled\b|"
    r"^labeled\s+(?:diagram|organelles|structure|cell)\b",
    re.IGNORECASE,
)
_GENERIC_FLOW_TOKENS = {"hook", "core", "core rule", "concept", "example", "trap", "exam trap", "exam result", "summary", "recap", "visual intuition"}
_KNOWN_SCIENTIST_TOKENS = {"schleiden", "schwann", "virchow", "hooke", "leeuwenhoek", "janssen", "nicolson", "singer", "meselson", "stahl"}


def _is_generic_mini_flow(mini_flow: List[str]) -> bool:
    flow_norm = [re.sub(r"[^a-z\s]", "", s.lower()).strip() for s in (mini_flow or []) if s.strip()]
    if not flow_norm:
        return True
    generic_hits = sum(1 for tok in flow_norm if tok in _GENERIC_FLOW_TOKENS)
    return generic_hits >= 3 or flow_norm[:4] in (
        ["hook", "core", "example", "trap"],
        ["concept", "core rule", "example", "exam result"],
    )


def _trim_word_boundary(text: str, max_len: int = 26) -> str:
    clean = re.sub(r"(\*\*|\[\[|\]\]|\{\{|\}\}|!!)", "", (text or "")).strip(" .:;,-")
    clean = re.sub(r"\s+", " ", clean)
    if len(clean) <= max_len:
        return clean
    words = clean.split()
    out = ""
    for w in words:
        cand = f"{out} {w}".strip()
        if len(cand) <= max_len:
            out = cand
        else:
            break
    return out or clean[:max_len]


def _repair_generic_mini_flow(
    script: llm_planner.EpisodeScript,
    key_terms: Optional[List[str]] = None,
) -> bool:
    """
    Auto-replace generic fallback cheat_sheet.mini_flow (e.g. ['Hook', 'Core', 'Example', 'Trap'])
    with 4 real topic steps pulled from the episode's own board titles / key points / key terms.
    Returns True if a replacement occurred.
    """
    repaired = False
    skip_title_tokens = {"cheat sheet", "common misconceptions", "exam walkthrough", "hook", "summary", "recap", "quick recap"}
    candidates: List[str] = []
    seen_low: Set[str] = set()

    def _add_candidate(raw: str) -> None:
        step = _trim_word_boundary(raw, max_len=28)
        low = step.lower()
        if not step or low in seen_low or low in _GENERIC_FLOW_TOKENS or len(step) < 3:
            return
        candidates.append(step)
        seen_low.add(low)

    # 1. Prefer real substantive board titles first
    for b in script.boards:
        if b.is_cheat_sheet:
            continue
        bt_low = (b.title or "").lower()
        if any(st in bt_low for st in skip_title_tokens):
            continue
        _add_candidate(b.title)

    # 2. Top up from KEY / DEF / RESULT beat headlines
    if len(candidates) < 4:
        for b in script.boards:
            if b.is_cheat_sheet:
                continue
            for bt in b.beats:
                if bt.kind in ("result", "formula", "diagram_step") or (bt.tag or "").upper() in ("KEY", "DEF", "STEP 1", "STEP 2"):
                    _add_candidate(bt.text)
                    if len(candidates) >= 4:
                        break
            if len(candidates) >= 4:
                break

    # 3. Top up from episode key_terms if still < 4
    if len(candidates) < 4:
        for kt in (key_terms or []):
            _add_candidate(kt)
            if len(candidates) >= 4:
                break

    # 4. Last fallback: any remaining non-cheat-sheet board title
    if len(candidates) < 4:
        for b in script.boards:
            if not b.is_cheat_sheet:
                _add_candidate(b.title)
                if len(candidates) >= 4:
                    break

    steps = candidates[:4]
    if not steps:
        return False

    for b in script.boards:
        if b.cheat_sheet and _is_generic_mini_flow(b.cheat_sheet.mini_flow):
            old_flow = list(b.cheat_sheet.mini_flow)
            b.cheat_sheet.mini_flow = steps
            _log(f"[QA AUTO-FIX] Replaced generic mini_flow {old_flow} -> {steps}")
            repaired = True
    return repaired


def run_episode_qa_gate(
    script: llm_planner.EpisodeScript,
    ep_title: str,
    ep_scope: str,
    key_terms: List[str],
    all_episodes: Optional[List[Any]] = None,
    matched_pyqs: Optional[List[Dict[str, str]]] = None,
) -> List[str]:
    """
    Fast, free Python QA check executed BEFORE TTS/FFmpeg.
    Returns list of human-readable failure reasons (empty list = PASS!).
    """
    issues: List[str] = []
    if not script.boards:
        return ["Script has zero boards."]

    mentions_cheat_sheet = False
    own_ctx = f"{ep_title} {ep_scope} {' '.join(key_terms)}".lower()
    own_toks = _pyq_tokens(own_ctx)
    foreign_names = {
        nm for nm in _KNOWN_SCIENTIST_TOKENS if nm not in own_ctx
    }
    if all_episodes:
        for oe in all_episodes:
            oe_title = getattr(oe, "title", "")
            if oe_title and oe_title.strip().lower() != ep_title.strip().lower():
                ot = _pyq_tokens(f"{oe_title} {' '.join(getattr(oe, 'key_terms', []) or [])}")
                for nm in (ot & _KNOWN_SCIENTIST_TOKENS):
                    if nm not in own_ctx:
                        foreign_names.add(nm)

    for b in script.boards:
        # 1. Leaked raw JSON / schema tokens
        for lbl, txt, allow_chalk in (
            (f"Board {b.board_num} title", b.title, False),
            (f"Board {b.board_num} section_tag", b.section_tag, False),
        ):
            hit = llm_planner.detect_leaked_schema_text(txt, allow_chalk_braces=allow_chalk)
            if hit:
                issues.append(f"Schema leak in {lbl}: {hit!r}")

        if b.cheat_sheet:
            for field_name, field_val in (
                ("core_definition", b.cheat_sheet.core_definition),
                ("top_exam_trap", b.cheat_sheet.top_exam_trap),
            ):
                hit = llm_planner.detect_leaked_schema_text(field_val, allow_chalk_braces=False)
                if hit:
                    issues.append(f"Schema leak in cheat_sheet.{field_name}: {hit!r}")
                fv = (field_val or "").strip()
                if fv and _TRUNCATED_END_RE.search(fv):
                    issues.append(f"Truncated cheat_sheet.{field_name}: ends with {fv[-32:]!r}")
            # Auto-replace generic fallback mini_flow instead of failing the episode
            if _is_generic_mini_flow(b.cheat_sheet.mini_flow):
                _repair_generic_mini_flow(script, key_terms=key_terms)

        # 2. Empty placeholder boards (bare caption with no diagram & no bullets)
        has_diag = False
        if b.diagram:
            d = b.diagram
            has_diag = bool(d.nodes or d.rows or d.segments or d.matrix_rows or (d.points and len(d.points) >= 2) or d.diagram_type == "number_line")
        if not b.is_cheat_sheet and not has_diag and len(b.beats) == 1:
            bt0 = b.beats[0]
            bt0_clean = re.sub(r"(\*\*|\[\[|\]\]|\{\{|\}\}|!!)", "", (bt0.text or "")).strip()
            if (not bt0.sub_points) and (_PLACEHOLDER_BOARD_RE.search(bt0_clean) or _PLACEHOLDER_BOARD_RE.search(b.title or "")):
                issues.append(
                    f"Board {b.board_num} ('{b.title}') is an empty placeholder caption ('{bt0_clean}') with no diagram or bullets."
                )

        # 3. Beat-level schema leaks, truncated narration, and wrong-topic PYQ check
        for bt in b.beats:
            for lbl, txt, allow_chalk in (
                (f"B{b.board_num}.T{bt.beat_num}.text", bt.text, True),
                (f"B{b.board_num}.T{bt.beat_num}.narration", bt.narration, False),
            ):
                hit = llm_planner.detect_leaked_schema_text(txt, allow_chalk_braces=allow_chalk)
                if hit:
                    issues.append(f"Schema leak in {lbl}: {hit!r}")
            for sp in (bt.sub_points or []):
                hit = llm_planner.detect_leaked_schema_text(sp, allow_chalk_braces=True)
                if hit:
                    issues.append(f"Schema leak in B{b.board_num}.T{bt.beat_num}.sub_points: {hit!r}")

            narr_s = (bt.narration or "").strip()
            if narr_s:
                if "cheat sheet" in narr_s.lower() or "screenshot" in narr_s.lower():
                    mentions_cheat_sheet = True
                # Check abrupt trailing word (ignore trailing punctuation like . ? !)
                if not narr_s.endswith((".", "!", "?")) and _TRUNCATED_END_RE.search(narr_s):
                    issues.append(f"Truncated narration in B{b.board_num}.T{bt.beat_num}: ends with {narr_s[-32:]!r}")

            # 4. Wrong-topic PYQ bleed inside exam/question beats
            is_exam_beat = bt.kind == "question" or bt.tag in ("2M", "4M", "12M") or "CA1" in (bt.text or "") or "PYQ" in (bt.tag or "")
            if is_exam_beat:
                q_blob = f"{bt.text} {' '.join(bt.sub_points or [])} {bt.narration}".lower()
                # Check matched_pyqs weren't silently replaced by a foreign scientist question
                for fnm in sorted(foreign_names):
                    if re.search(rf"\b{re.escape(fnm)}\b", q_blob):
                        # Only flag if none of the actually-matched PYQs mention this scientist
                        if not any(fnm in (mp.get("question", "").lower()) for mp in (matched_pyqs or [])):
                            issues.append(
                                f"Wrong-topic PYQ bleed in B{b.board_num}.T{bt.beat_num}: mentions '{fnm}' (not in '{ep_title}' or matched PYQs)."
                            )

    # 5. Cheat-sheet existence check when narration mentions cheat sheet / screenshot
    last_b = script.boards[-1]
    if mentions_cheat_sheet:
        bad_title = "misconception" in (last_b.title or "").lower()
        if not last_b.is_cheat_sheet or last_b.cheat_sheet is None or bad_title:
            issues.append(
                f"Narration mentions 'cheat sheet'/'screenshot' but final board is '{last_b.title}' (is_cheat_sheet={last_b.is_cheat_sheet})."
            )
        else:
            if not (last_b.cheat_sheet.core_definition or "").strip():
                issues.append("Final cheat sheet is missing core_definition.")
            if not (last_b.cheat_sheet.top_exam_trap or "").strip():
                issues.append("Final cheat sheet is missing top_exam_trap.")

    return issues


# ---------------------------------------------------------------------------
# 6. 4-File Input Loader (syllabus + unit_ppt.pdf + mastery_notes.pdf + pyq_bank.json)
# ---------------------------------------------------------------------------

def _read_text_auto(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pdf":
        return extract_pdf_bytes(path.read_bytes(), filename=path.name).full_text.strip()
    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return json.dumps(obj, indent=2, ensure_ascii=False)
    return path.read_text(encoding="utf-8", errors="replace").strip()


def resolve_four_file_unit_inputs(unit_dir: Path, output_root: Path) -> Dict[str, Any]:
    """
    Load the exact 4-file source bundle from queue/<unit_id>/:
      1. syllabus.pdf (or .json / .txt; falls back to queue/syllabus.*)
      2. unit_ppt.pdf (falls back to material.pdf)
      3. mastery_notes.pdf (PRIMARY ACCURACY ANCHOR; checks queue/<unit_id>/ then existing output pro/)
      4. pyq_bank.json (optional-but-preferred; falls back to queue/pyq_bank.json)
    """
    queue_root = unit_dir.parent
    unit_id = unit_dir.name

    syl_candidates = [
        unit_dir / "syllabus.pdf",
        unit_dir / "syllabus.json",
        unit_dir / "syllabus.txt",
        queue_root / "syllabus.pdf",
        queue_root / "syllabus.json",
        queue_root / "syllabus.txt",
    ]
    syl_path: Optional[Path] = None
    syllabus_text = ""
    for cand in syl_candidates:
        if not cand.exists():
            continue
        try:
            extracted = _read_text_auto(cand).strip()
        except Exception as exc:
            _log(f"[WARN] Skipping unreadable/image-only syllabus file '{cand.name}': {exc}")
            continue
        if extracted:
            syl_path = cand
            syllabus_text = extracted
            _log(f"Syllabus loaded: {cand.name} ({len(syllabus_text):,} chars)")
            break
        _log(f"[WARN] Skipping empty syllabus file '{cand.name}'.")

    if not syllabus_text:
        _log(
            f"[WARN] No readable syllabus text for {unit_id} — "
            "anchoring unit_spine.json and all episodes directly on mastery_notes.pdf + unit_ppt.pdf + pyq_bank.json."
        )

    ppt_path = unit_dir / "unit_ppt.pdf"
    if not ppt_path.exists():
        ppt_path = unit_dir / "material.pdf"
    if not ppt_path.exists():
        raise FileNotFoundError(f"Missing unit_ppt.pdf (or material.pdf) in {unit_dir}")
    ppt_parsed = extract_pdf_bytes(ppt_path.read_bytes(), filename=ppt_path.name)

    sem_def, subj_def, unit_def = parse_unit_dir_meta(unit_dir)
    mn_candidates = [
        unit_dir / "mastery_notes.pdf",
        output_root / unit_id / "pro" / "mastery_notes.pdf",
        Path("output") / sanitize_semester(sem_def) / sanitize_code(subj_def) / normalize_unit(unit_def)[1] / "pro" / "mastery_notes.pdf",
    ]
    mn_path = next((p for p in mn_candidates if p.exists()), None)
    mastery_text = ""
    if mn_path:
        mastery_text = extract_pdf_bytes(mn_path.read_bytes(), filename=mn_path.name).full_text.strip()
        _log(f"Mastery anchor loaded: {mn_path.name} ({len(mastery_text):,} chars)")
    else:
        _log(
            f"[WARN] mastery_notes.pdf not found for {unit_id} — "
            f"place it in {unit_dir / 'mastery_notes.pdf'} for 100% PDF-video alignment."
        )

    pyq_candidates = [unit_dir / "pyq_bank.json", queue_root / "pyq_bank.json"]
    pyq_path = next((p for p in pyq_candidates if p.exists()), None)
    pyq_entries: List[Dict[str, str]] = []
    if pyq_path:
        pyq_entries = _load_pyq_entries(pyq_path)
        _log(f"PYQ bank loaded: {pyq_path.name} ({len(pyq_entries)} verified entries)")
    else:
        _log(f"[WARN] pyq_bank.json not found for {unit_id} (will use Practice Pattern notice — no fake years).")

    spine_candidates = [
        unit_dir / "unit_spine.json",
        output_root / unit_id / "unit_spine.json",
    ]
    spine_path = next((p for p in spine_candidates if p.exists()), None)

    return {
        "unit_id": unit_id,
        "syllabus_path": syl_path,
        "syllabus_text": syllabus_text,
        "ppt_path": ppt_path,
        "ppt_text": ppt_parsed.full_text,
        "ppt_pages": ppt_parsed.page_count,
        "mastery_path": mn_path,
        "mastery_text": mastery_text,
        "pyq_path": pyq_path,
        "pyq_entries": pyq_entries,
        "existing_spine_path": spine_path,
    }


def _archive_video_checkpoints(unit_backup_dir: Path, unit_id: str) -> Optional[Path]:
    """
    Safely archive ONLY old video checkpoints (videos/, _scripts/, unit_spine.json) for FORCE_REDO.
    NEVER touches pro/, plus/, mastery_notes.pdf, or any PDF/notes files!
    """
    targets = [unit_backup_dir / "videos", unit_backup_dir / "_scripts", unit_backup_dir / "unit_spine.json"]
    existing = [t for t in targets if t.exists() and (t.is_file() or any(t.iterdir()))]
    if not existing:
        return None
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    archive_dir = unit_backup_dir / f"_archive_{ts}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for t in existing:
        dest = archive_dir / t.name
        shutil.move(str(t), str(dest))
    _log(f"[FORCE_REDO] Archived old video checkpoints for {unit_id} -> {archive_dir.name} (PDFs untouched).")
    return archive_dir


def _build_grounded_episode_slice(
    mastery_text: str,
    ppt_slice: str,
    ep_title: str,
    key_terms: Optional[List[str]] = None,
) -> str:
    """Keep ONLY the most relevant Mastery Notes + assigned PPT slice (~5.2K chars max to avoid TPM stalls)."""
    chunks: List[str] = [
        "MASTER GROUNDING RULE: Ground 100% of definitions, laws, formulas, comparisons, and examples "
        "strictly in MASTERY NOTES + UNIT PPT below. Do NOT invent outside formulas, laws, or topics."
    ]
    terms_str = f"{ep_title} {' '.join(key_terms or [])}"
    toks = _pyq_tokens(terms_str)

    if mastery_text:
        cap_mn = 2600
        if len(mastery_text) > cap_mn:
            paras = [p.strip() for p in re.split(r"\n{2,}", mastery_text) if p.strip()]
            scored = [(len(toks & _pyq_tokens(p)), i, p) for i, p in enumerate(paras)]
            chosen = [p for sc, _, p in sorted(scored, key=lambda x: (-x[0], x[1])) if sc > 0]
            joined = "\n\n".join(chosen) if chosen else mastery_text
            mn_excerpt = joined[:cap_mn]
        else:
            mn_excerpt = mastery_text
        chunks.append(f"=== MASTERY NOTES (PRIMARY ANCHOR) ===\n{mn_excerpt}\n=== END MASTERY NOTES ===")

    if ppt_slice:
        cap_ppt = 2600
        if len(ppt_slice) > cap_ppt:
            paras = [p.strip() for p in re.split(r"\n{2,}", ppt_slice) if p.strip()]
            scored = [(len(toks & _pyq_tokens(p)), i, p) for i, p in enumerate(paras)]
            chosen = [p for sc, _, p in sorted(scored, key=lambda x: (-x[0], x[1])) if sc > 0]
            ppt_excerpt = ("\n\n".join(chosen) if chosen else ppt_slice)[:cap_ppt]
        else:
            ppt_excerpt = ppt_slice
        chunks.append(f"=== ASSIGNED UNIT PPT SLICE ===\n{ppt_excerpt}\n=== END UNIT PPT SLICE ===")

    return "\n\n".join(chunks)


# ---------------------------------------------------------------------------
# 7. Storage Hook (Local Clean Output + Optional Future R2 Hook)
# ---------------------------------------------------------------------------

def upload_to_r2_if_configured(unit_backup_dir: Path, unit_id: str) -> bool:
    req = ("R2_ENDPOINT_URL", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME")
    if not all((os.getenv(k) or "").strip() for k in req):
        return False
    try:
        from engine.manifest_r2 import upload_bundle_to_r2

        res = upload_bundle_to_r2(unit_backup_dir, status_cb=_log)
        _log(f"[R2] Uploaded {res['uploaded_count']} files for {unit_id}.")
        return True
    except Exception as exc:
        _log(f"[R2 WARN] Upload skipped cleanly ({exc}); local output preserved.")
        return False


# ---------------------------------------------------------------------------
# 8. Sequential Video-Only Unit Runner + Per-Unit Completion Gate
# ---------------------------------------------------------------------------

def _build_compact_spine_digest(ppt_text: str, mastery_text: str, max_chars: int = 5600) -> str:
    """
    Build a full-unit topic digest that fits cleanly inside GROQ_MAX_INPUT_CHARS
    so head/tail truncation never hides pages 7..N-5 of large slide decks.
    """
    sections: List[str] = []
    mn_budget = 1900 if mastery_text else 0
    if mastery_text:
        mn_clean = re.sub(r"\s+", " ", mastery_text).strip()
        sections.append(
            "=== MASTERY NOTES CONTENTS / PRIMARY ANCHOR ===\n"
            + mn_clean[:mn_budget]
            + ("\n[...]" if len(mn_clean) > mn_budget else "")
        )

    page_re = re.compile(r"--- PDF PAGE (\d+) ---")
    parts = page_re.split(ppt_text or "")
    pages: List[Tuple[int, str]] = []
    if len(parts) >= 3:
        i = 1
        while i + 1 < len(parts):
            pnum = int(parts[i])
            body = re.sub(r"\s+", " ", parts[i + 1]).strip()
            # Drop lone slide-number prefixes like "14 "
            body = re.sub(r"^\d{1,3}\s*", "", body).strip()
            pages.append((pnum, body))
            i += 2

    ppt_budget = max(1200, max_chars - sum(len(s) for s in sections) - 120)
    if pages:
        total_p = len(pages)
        p1_num, p1_body = pages[0]
        p1_slice = p1_body[: min(850, ppt_budget // 3)]
        lines: List[str] = [f"UNIT PPT TOTAL PAGES: {total_p}"]
        if p1_slice:
            lines.append(f"p{p1_num}: {p1_slice}")
        rem = ppt_budget - sum(len(ln) + 1 for ln in lines)
        rest = [(n, b) for (n, b) in pages[1:] if b]
        if rest and rem > 120:
            # Sample evenly across ALL non-empty pages so start, middle, and end are represented
            per_line = 58
            max_lines = max(8, rem // (per_line + 12))
            if len(rest) > max_lines:
                step = (len(rest) - 1) / max(1, max_lines - 1)
                sampled = [rest[round(k * step)] for k in range(max_lines)]
            else:
                sampled = rest
            # Deduplicate while preserving order
            seen_p: Set[int] = set()
            for n, b in sampled:
                if n in seen_p:
                    continue
                seen_p.add(n)
                snippet = b[:per_line].rstrip()
                lines.append(f"p{n}: {snippet}")
        sections.append("=== UNIT PPT FULL-DECK DIGEST ===\n" + "\n".join(lines))
    elif ppt_text:
        clean_ppt = re.sub(r"\s+", " ", ppt_text).strip()
        sections.append("=== UNIT PPT DIGEST ===\n" + clean_ppt[:ppt_budget])

    return "\n\n".join(sections)[:max_chars]


def run_unit_video_only(
    unit_id: str,
    queue_root: Path,
    output_root: Path,
    groq_model: str,
    kokoro_voice: str,
    rate_pct: int,
    force_redo: bool = False,
    only_eps: Optional[Set[int]] = None,
    retry_passes: int = 2,
    retry_sleep_sec: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    render_only: bool = False,
    allow_unverified: bool = False,
) -> Dict[str, Any]:
    unit_dir = queue_root / unit_id
    if not unit_dir.is_dir():
        raise FileNotFoundError(f"Queued unit folder not found: {unit_dir}")

    sem_def, subj_def, unit_def = parse_unit_dir_meta(unit_dir)
    semester = sanitize_semester(sem_def)
    subject_code = sanitize_code(subj_def)
    _, unit_tag = normalize_unit(unit_def)

    unit_backup_dir = output_root / unit_id
    unit_backup_dir.mkdir(parents=True, exist_ok=True)

    if render_only:
        qa_report_path = unit_backup_dir / "qa_report.json"
        if not allow_unverified:
            if not qa_report_path.exists():
                raise RuntimeError(
                    f"[RENDER-ONLY GATE] Missing {qa_report_path}. "
                    "Run script_batch.py (QA PASS) first or pass --allow-unverified."
                )
            qa_data = json.loads(qa_report_path.read_text(encoding="utf-8"))
            if qa_data.get("status") != "PASS":
                raise RuntimeError(
                    f"[RENDER-ONLY GATE] {qa_report_path} status is '{qa_data.get('status')}' "
                    "(must be 'PASS'). Fix scripts or pass --allow-unverified."
                )
            _log(f"[RENDER-ONLY] QA Gate verified PASS: {qa_report_path}")
        else:
            _log(f"[RENDER-ONLY WARN] --allow-unverified active; bypassing qa_report.json gate for {unit_id}.")

        # Zero-LLM render-only mode does not need PDF extraction
        pyq_path = unit_dir / "pyq_bank.json"
        pyq_entries: List[Dict[str, Any]] = []
        if pyq_path.exists():
            try:
                raw_pyq = json.loads(pyq_path.read_text(encoding="utf-8"))
                pyq_entries = raw_pyq.get("questions", []) if isinstance(raw_pyq, dict) else (raw_pyq if isinstance(raw_pyq, list) else [])
            except Exception:
                pyq_entries = []
        inputs = {
            "syllabus_path": unit_dir / "syllabus.txt" if (unit_dir / "syllabus.txt").exists() else None,
            "syllabus_text": "",
            "ppt_path": unit_dir / "unit_ppt.pdf",
            "ppt_text": "",
            "ppt_pages": 0,
            "mastery_path": None,
            "mastery_text": "",
            "pyq_path": pyq_path if pyq_path.exists() else None,
            "pyq_entries": pyq_entries,
            "existing_spine_path": unit_backup_dir / "unit_spine.json",
        }
    else:
        inputs = resolve_four_file_unit_inputs(unit_dir, output_root)

    if force_redo and not render_only:
        _archive_video_checkpoints(unit_backup_dir, unit_id)

    (unit_backup_dir / "videos").mkdir(parents=True, exist_ok=True)
    (unit_backup_dir / "_scripts").mkdir(parents=True, exist_ok=True)

    spine_out = unit_backup_dir / "unit_spine.json"
    spine: Optional[UnitSpine] = None
    if render_only:
        if not spine_out.exists():
            raise FileNotFoundError(f"[RENDER-ONLY] Missing prebuilt spine: {spine_out}")
        spine = UnitSpine.load(spine_out)
        validate_unit_spine(spine, min_episodes=3)
        _log(f"[RENDER-ONLY] Loaded prebuilt {spine_out} ({spine.total_episodes} episodes).")
    elif not force_redo and spine_out.exists():
        loaded_spine = UnitSpine.load(spine_out)
        try:
            validate_unit_spine(loaded_spine, min_episodes=3)
            spine = loaded_spine
            _log(f"[RESUME] Loaded existing unit_spine.json ({spine.total_episodes} episodes).")
        except RuntimeError as exc:
            _log(f"[WARNING] Ignoring invalid existing {spine_out}: {exc} — rebuilding fresh.")
    elif not force_redo and inputs["existing_spine_path"] is not None:
        loaded_spine = UnitSpine.load(inputs["existing_spine_path"])
        try:
            validate_unit_spine(loaded_spine, min_episodes=3)
            spine = loaded_spine
            spine.save(spine_out)
            _log(f"[RESUME] Loaded {inputs['existing_spine_path']} ({spine.total_episodes} episodes).")
        except RuntimeError as exc:
            _log(f"[WARNING] Ignoring invalid existing {inputs['existing_spine_path']}: {exc} — rebuilding fresh.")

    if spine is None:
        has_official_syllabus = bool((inputs["syllabus_text"] or "").strip())
        combined_base = _build_compact_spine_digest(inputs["ppt_text"], inputs["mastery_text"])
        if has_official_syllabus:
            spine_syllabus_text = inputs["syllabus_text"].strip()
        else:
            spine_syllabus_text = (
                f"NO SEPARATE SYLLABUS FILE PROVIDED FOR {unit_id}. "
                f"Treat ALL content in mastery_notes.pdf and {inputs['ppt_path'].name} as IN_SYLLABUS "
                "(do NOT mark unit pages as OUT_OF_SYLLABUS; leave page_classifications empty [] and "
                "split ALL unit topics evenly into 5 to 7 cohesive episodes covering pages 1 through "
                f"{inputs['ppt_pages']})."
            )
        _log(
            f"[SPINE] Building locked unit_spine.json for {unit_id} via Groq ({groq_model}) "
            f"| strict_syllabus={has_official_syllabus} | digest={len(combined_base)} chars..."
        )
        spine = build_unit_spine(
            official_syllabus_text=spine_syllabus_text,
            base_pdf_text=combined_base,
            semester=semester,
            subject_code=subject_code,
            unit_tag=unit_tag,
            api_key="",
            locked_high_model=groq_model,
            key_label="Groq",
            base_material_name=inputs["ppt_path"].name,
            status_cb=_log,
            strict_syllabus_filter=has_official_syllabus,
        )
        validate_unit_spine(spine, min_episodes=3)
        spine.save(spine_out)

    validate_unit_spine(spine, min_episodes=3)

    load_or_init_manifest(
        bundle_root=unit_backup_dir,
        semester=semester,
        subject_code=subject_code,
        unit_value=unit_tag,
        unit_title=spine.unit_title,
        locked_high_model=groq_model,
        total_episodes=spine.total_episodes,
        ai_synthesized_gaps=[g.model_dump() for g in spine.syllabus_gaps],
    )

    work_base = output_root / "_staging"
    dirs = get_bundle_dirs(work_base, semester, subject_code, unit_tag)
    dirs["root"].mkdir(parents=True, exist_ok=True)

    _log(
        f"================ UNIT {unit_id}: {inputs['ppt_path'].name} ({inputs['ppt_pages']} pgs) | "
        f"mastery={'YES' if inputs['mastery_path'] else 'NO'} | pyqs={len(inputs['pyq_entries'])} | "
        f"{spine.total_episodes} episodes | FORCE_REDO={force_redo} ================"
    )

    plan_items = spine_to_plan_items(spine)
    selected_eps: List[Tuple[Any, Any]] = []
    reports_by_ep: Dict[int, Dict[str, Any]] = {}
    skipped_count = 0

    for s_ep, p_ep in zip(spine.episodes, plan_items):
        ep_name = f"EP{s_ep.ep_num:02d}"
        ep_targeted = (only_eps is not None and s_ep.ep_num in only_eps)
        if only_eps is not None and not ep_targeted:
            _log(f"[SKIP] {unit_id}/{ep_name} not in --only-eps {sorted(only_eps)}.")
            skipped_count += 1
            continue
        selected_eps.append((s_ep, p_ep))

    def _attempt_episode(s_ep: Any, p_ep: Any, pass_num: int) -> Dict[str, Any]:
        ep_name = f"EP{s_ep.ep_num:02d}"
        ep_targeted = (only_eps is not None and s_ep.ep_num in only_eps)
        final_mp4 = unit_backup_dir / "videos" / f"{ep_name}.mp4"
        final_script = unit_backup_dir / "_scripts" / f"{ep_name}_script.json"

        # On retry passes (pass_num > 1), do not reuse failed/partial checkpoints
        ep_force = bool(force_redo or ep_targeted or pass_num > 1)
        if not ep_force and final_mp4.exists() and final_mp4.stat().st_size >= MIN_VALID_MP4_BYTES:
            size_mb = round(final_mp4.stat().st_size / (1024 * 1024), 3)
            try:
                dur_sec = tts_engine.probe_media_duration(final_mp4)
            except Exception:
                dur_sec = 0.0
            _log(f"[SKIP] {unit_id}/{ep_name}.mp4 already rendered ({size_mb:.2f} MB, {_fmt_duration(dur_sec)}).")
            return {
                "episode": ep_name,
                "ep_num": s_ep.ep_num,
                "status": "skipped",
                "file": f"videos/{ep_name}.mp4",
                "size_mb": size_mb,
                "duration_sec": round(dur_sec, 2),
                "duration_mmss": _fmt_duration(dur_sec),
                "under_8mb": size_mb < MAX_SIZE_MB,
                "attempts": pass_num,
            }

        pre_script = None
        if not ep_force and final_script.exists() and final_script.stat().st_size > 100:
            try:
                raw_s = json.loads(final_script.read_text(encoding="utf-8"))
                coerced_s = coerce_payload_for_schema(raw_s, llm_planner.EpisodeScript)
                pre_script = llm_planner.EpisodeScript.model_validate(coerced_s)
                _log(f"[RESUME] Reusing saved {ep_name}_script.json ({pre_script.total_words} words).")
            except Exception:
                pre_script = None

        try:
            if render_only:
                if not final_script.exists():
                    raise FileNotFoundError(
                        f"[RENDER-ONLY] Missing pre-generated script: {final_script}"
                    )
                raw_s = json.loads(final_script.read_text(encoding="utf-8"))
                coerced_s = coerce_payload_for_schema(raw_s, llm_planner.EpisodeScript)
                validated_script = llm_planner.EpisodeScript.model_validate(coerced_s)
                grounded_slice = ""
                pyq_ctx = ""
                matched_pyqs = []
                _log(f"[RENDER-ONLY] Loaded verified script {final_script.name} ({validated_script.total_words} words).")
            else:
                ppt_slice = get_episode_sliced_text(inputs["ppt_text"], s_ep, spine)
                grounded_slice = _build_grounded_episode_slice(
                    inputs["mastery_text"], ppt_slice, s_ep.title, key_terms=s_ep.key_terms
                )
                pyq_ctx, matched_pyqs = build_pyq_context_for_episode(
                    inputs["pyq_entries"], s_ep.title, s_ep.scope_summary, s_ep.key_terms
                )

                # Generate script first & run FREE automatic Python QA Gate BEFORE TTS/FFmpeg!
                qa_issues: List[str] = []
                validated_script = pre_script
                for qa_attempt in range(1, 3):
                    if validated_script is None:
                        extra_pyq_ctx = pyq_ctx
                        if qa_issues:
                            extra_pyq_ctx += (
                                "\n\nCRITICAL QA FIXES REQUIRED (previous draft rejected BEFORE render):\n"
                                + "\n".join(f"- {iss}" for iss in qa_issues)
                            )
                        validated_script = llm_planner.generate_episode_script(
                            pdf_text=inputs["ppt_text"],
                            semester=semester,
                            subject_code=subject_code,
                            unit_tag=unit_tag,
                            episode=p_ep,
                            all_episodes=plan_items,
                            api_key="",
                            model=groq_model,
                            unit_title=spine.unit_title,
                            key_label="Groq",
                            use_strict_tier=True,
                            gap_topics=s_ep.gap_topics,
                            sliced_text_override=grounded_slice,
                            pyq_context_text=extra_pyq_ctx,
                            status_cb=_log,
                        )
                    _repair_generic_mini_flow(validated_script, key_terms=s_ep.key_terms)
                    qa_issues = run_episode_qa_gate(
                        validated_script,
                        ep_title=s_ep.title,
                        ep_scope=s_ep.scope_summary,
                        key_terms=s_ep.key_terms,
                        all_episodes=plan_items,
                        matched_pyqs=matched_pyqs,
                    )
                    if not qa_issues:
                        _log(f"[QA PASS] {unit_id}/{ep_name} passed all pre-render QA checks!")
                        break
                    _log(f"[QA FAIL] {unit_id}/{ep_name} attempt {qa_attempt}/2:\n  " + "\n  ".join(qa_issues))
                    if qa_attempt < 2:
                        validated_script = None
                    else:
                        raise RuntimeError(f"Pre-render QA Gate failed: {'; '.join(qa_issues[:4])}")

            _log(
                f"[BUILD] {unit_id}/{ep_name} ({s_ep.ep_num}/{spine.total_episodes}) "
                f"[pass {pass_num}]: {s_ep.title} | matched_pyqs={len(matched_pyqs)}"
            )
            summary = pipeline.run_episode_pipeline(
                pdf_text=inputs["ppt_text"],
                semester=semester,
                subject_code=subject_code,
                unit_value=unit_tag,
                episode_plan=p_ep,
                all_episodes=plan_items,
                output_base_dir=work_base,
                voice=kokoro_voice,
                rate_pct=rate_pct,
                api_key="",
                model=groq_model,
                unit_title=spine.unit_title,
                bundle_mode=True,
                key_label="Groq",
                use_strict_tier=True,
                gap_topics=s_ep.gap_topics,
                sliced_text_override=grounded_slice,
                pyq_context_text=pyq_ctx,
                pre_script=validated_script,
                progress_cb=lambda pct, stg, dtl, en=ep_name: _log(f"  {en} [{int(pct*100):3d}%] {stg}: {dtl}"),
            )
            if summary.output_path.exists():
                shutil.copy2(summary.output_path, final_mp4)
            stage_script = dirs["scripts"] / f"{ep_name}_script.json"
            if stage_script.exists():
                shutil.copy2(stage_script, final_script)

            update_manifest_video(
                bundle_root=unit_backup_dir,
                ep_num=summary.ep_num,
                total_episodes=summary.total_episodes,
                title=summary.title,
                duration_sec=summary.duration_sec,
                size_mb=summary.size_mb,
                model_used=summary.used_model,
                video_path=final_mp4,
                source=s_ep.source,
                isolation_warnings=summary.isolation_warnings,
            )
            if summary.size_mb >= MAX_SIZE_MB:
                _log(f"[SIZE WARN] {unit_id}/{ep_name}.mp4 is {summary.size_mb:.2f} MB (>= {MAX_SIZE_MB} MB limit!)")

            return {
                "episode": ep_name,
                "ep_num": s_ep.ep_num,
                "status": "built",
                "file": f"videos/{ep_name}.mp4",
                "size_mb": round(summary.size_mb, 3),
                "duration_sec": round(summary.duration_sec, 2),
                "duration_mmss": _fmt_duration(summary.duration_sec),
                "under_8mb": summary.size_mb < MAX_SIZE_MB,
                "attempts": pass_num,
            }
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc)[:500]}"
            _log(f"[ERROR] {unit_id}/{ep_name} failed (pass {pass_num}): {err_msg}")
            traceback.print_exc()
            return {
                "episode": ep_name,
                "ep_num": s_ep.ep_num,
                "status": "failed",
                "error": err_msg,
                "attempts": pass_num,
            }

    # --- Pass 1: all selected episodes ---
    for s_ep, p_ep in selected_eps:
        reports_by_ep[s_ep.ep_num] = _attempt_episode(s_ep, p_ep, pass_num=1)

    # --- Automatic Retry Passes: only failed ep_nums, sleep 30s between passes ---
    retry_passes_used = 0
    for retry_idx in range(1, max(0, int(retry_passes)) + 1):
        failed_eps = [
            (s_ep, p_ep)
            for s_ep, p_ep in selected_eps
            if reports_by_ep[s_ep.ep_num]["status"] == "failed"
        ]
        if not failed_eps:
            break
        retry_passes_used = retry_idx
        failed_nums = [s_ep.ep_num for s_ep, _ in failed_eps]
        _log(
            f"[RETRY PASS {retry_idx}/{retry_passes}] {unit_id}: "
            f"{len(failed_eps)} failed episode(s) (ep_num={failed_nums}) — "
            f"sleeping {retry_sleep_sec:.0f}s before retrying..."
        )
        sleep_fn(retry_sleep_sec)
        for s_ep, p_ep in failed_eps:
            reports_by_ep[s_ep.ep_num] = _attempt_episode(s_ep, p_ep, pass_num=1 + retry_idx)

    # Build final ordered summaries
    episode_reports: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    built_count = 0
    for s_ep, _ in selected_eps:
        rep = reports_by_ep[s_ep.ep_num]
        episode_reports.append(rep)
        if rep["status"] == "built":
            built_count += 1
        elif rep["status"] == "skipped":
            skipped_count += 1
        elif rep["status"] == "failed":
            failed.append({
                "episode": rep["episode"],
                "ep_num": s_ep.ep_num,
                "attempts": rep.get("attempts", 1),
                "error": rep["error"],
            })

    shutil.rmtree(work_base, ignore_errors=True)

    # Local MP4 audit BEFORE R2 upload so broken/silent/oversized files are flagged loudly
    media_report_path = unit_backup_dir / "media_report.json"
    expected_ep_nums = [int(ep.ep_num) for ep in spine.episodes]
    local_media_report = run_media_audit(
        unit=unit_id,
        videos_dir=unit_backup_dir / "videos",
        expected_eps=expected_ep_nums,
        manifest=None,
        out_path=media_report_path,
        skip_r2=True,
    )

    r2_uploaded = upload_to_r2_if_configured(unit_backup_dir, unit_id)
    if r2_uploaded:
        manifest_path = unit_backup_dir / "manifest.json"
        manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        media_report = run_media_audit(
            unit=unit_id,
            videos_dir=unit_backup_dir / "videos",
            expected_eps=expected_ep_nums,
            manifest=manifest_obj,
            out_path=media_report_path,
            skip_r2=False,
        )
    else:
        media_report = local_media_report

    rendered_eps = built_count + skipped_count
    unit_report = {
        "unit_id": unit_id,
        "video_only": True,
        "force_redo": force_redo,
        "retry_passes_used": retry_passes_used,
        "total_episodes": spine.total_episodes,
        "rendered_episodes": rendered_eps,
        "built_count": built_count,
        "skipped_count": skipped_count,
        "failed_count": len(failed),
        "media_status": media_report["status"],
        "media_report": media_report,
        "episodes": episode_reports,
        "failed": failed,
        "sources": {
            "syllabus": str(inputs["syllabus_path"].name) if inputs["syllabus_path"] else None,
            "unit_ppt": str(inputs["ppt_path"].name),
            "mastery_notes": str(inputs["mastery_path"].name) if inputs["mastery_path"] else None,
            "pyq_bank": str(inputs["pyq_path"].name) if inputs["pyq_path"] else None,
        },
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }

    unit_summary_path = unit_backup_dir / "batch_summary.json"
    unit_summary_path.write_text(json.dumps(unit_report, indent=2), encoding="utf-8")

    _log(f"----------- COMPLETION GATE [{unit_id}] -----------")
    _log(
        f"  {rendered_eps} / {spine.total_episodes} episodes rendered "
        f"(built={built_count}, skipped={skipped_count}, failed={len(failed)}, retry_passes_used={retry_passes_used})"
    )
    for ep in episode_reports:
        if ep["status"] in ("built", "skipped"):
            tag = "OK" if ep.get("under_8mb", True) else "OVER-8MB"
            _log(f"  [{ep['status'].upper():7s}] {ep['file']} | {ep['size_mb']:.2f} MB | {ep['duration_mmss']} | {tag}")
        else:
            _log(f"  [FAILED ] {ep['episode']} (after {ep.get('attempts', 1)} attempt(s)) -> {ep['error']}")
    _log(
        f"  MEDIA AUDIT: {media_report['status']} | {media_report['episode_count']}/{media_report['expected_count']} "
        f"| skip_r2={media_report['skip_r2']} | errors={len(media_report['errors'])} "
        f"| warnings={len(media_report['warnings'])} | report={media_report_path}"
    )
    for me in media_report["episodes"]:
        _log(
            f"    [MEDIA {me['status']:4s}] {me['episode']} | {me['size_mb']:.2f} MB | "
            f"{me['duration_s']:.1f}s | v={me['has_video']} a={me['has_audio']}"
        )
    for mw in media_report["warnings"]:
        _log(f"    [MEDIA WARN] {mw}")
    for merr in media_report["errors"]:
        _log(f"    [MEDIA ERR ] {merr}")
    _log(f"  Saved: {unit_summary_path}")
    if failed:
        _log(f"  [FAILURE SUMMARY] {len(failed)} episode(s) FAILED after all retries:")
        for f_item in failed:
            _log(
                f"    - {f_item['episode']} (ep_num={f_item['ep_num']}, "
                f"attempts={f_item['attempts']}): {f_item['error']}"
            )
    elif retry_passes_used > 0:
        _log(f"  [RECOVERY PASS] All previously failed episodes succeeded after {retry_passes_used} retry pass(es)!")
    _log("---------------------------------------------------")
    sys.stdout.flush()
    return unit_report


def resolve_target_units(units_arg: List[str], queue_root: Path, max_units: int = MAX_QUEUE_UNITS) -> List[str]:
    if len(units_arg) == 1 and units_arg[0].strip().upper() == "AUTO":
        if not queue_root.is_dir():
            return []
        found = sorted(
            p.name for p in queue_root.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        return found[: max(1, min(MAX_QUEUE_UNITS, max_units))]
    return [u.strip() for u in units_arg if u.strip()][: max(1, min(MAX_QUEUE_UNITS, max_units))]


def _clean_teardown() -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore

        plt.close("all")
    except Exception:
        pass
    gc.collect()
    sys.stdout.flush()
    sys.stderr.flush()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KTR CORΞBOOK Groq-Only Video-Only Studio Runner (4-File Workflow)")
    p.add_argument("--units", nargs="+", required=True, help="Unit IDs (e.g. SEM2-bio_U1) or AUTO for up to 5 queued units")
    p.add_argument("--max-units", type=int, default=MAX_QUEUE_UNITS, help="Max units to run sequentially (1-5, default: 5)")
    p.add_argument("--queue-dir", default="queue", help="Path to queue/ directory")
    p.add_argument("--output-dir", default=str(DEFAULT_KAGGLE_OUTPUT_DIR), help="Output directory")
    p.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="Kokoro model directory")
    p.add_argument("--groq-model", default=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL), help="Groq model ID")
    p.add_argument("--kokoro-voice", default=DEFAULT_KOKORO_VOICE, help="Kokoro voice (default: bm_george)")
    p.add_argument("--rate", type=int, default=DEFAULT_RATE_PCT, help="Speech rate percent (default: +15)")
    p.add_argument("--llm-pause", type=float, default=GROQ_MIN_INTERVAL_SEC, help="Min seconds between Groq calls (default: 7.0)")
    p.add_argument("--force-redo", action="store_true", help="Archive old video checkpoints and redo all selected units fresh")
    p.add_argument("--redo-units", nargs="*", default=[], help="Specific unit IDs to force redo fresh (e.g. SEM2-bio_U1 SEM2-bio_U2)")
    p.add_argument("--only-eps", nargs="*", type=int, default=[], help="Optional episode numbers to re-run ONLY (e.g. --only-eps 2 3 6 7)")
    p.add_argument("--video-only", action="store_true", default=VIDEO_ONLY, help="Video-only mode (default: True)")
    p.add_argument(
        "--render-only",
        action="store_true",
        default=os.getenv("RENDER_ONLY", "").strip().lower() in ("1", "true", "yes"),
        help="Zero-LLM render-only mode: consumes pre-verified unit_spine.json + _scripts/EPXX_script.json + qa_report.json (or env RENDER_ONLY=1)",
    )
    p.add_argument(
        "--allow-unverified",
        action="store_true",
        default=os.getenv("ALLOW_UNVERIFIED", "").strip().lower() in ("1", "true", "yes"),
        help="Bypass qa_report.json PASS gate in --render-only mode (or env ALLOW_UNVERIFIED=1)",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    exit_code = 0
    all_reports: List[Dict[str, Any]] = []
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    queue_root = Path(args.queue_dir).resolve()

    try:
        secrets = load_secrets()
        if not args.render_only:
            groq_key = secrets["GROQ_API_KEY"]
            if not groq_key:
                raise RuntimeError("GROQ_API_KEY is missing. Add it to Kaggle Secrets before running.")
        else:
            groq_key = ""
            _log("[RENDER-ONLY] Skipping GROQ_API_KEY check and LLM router setup (zero-LLM render mode).")

        ff_ok, _, _, ff_msg = check_ffmpeg()
        if not ff_ok:
            raise RuntimeError(ff_msg)

        install_kokoro_tts(Path(args.models_dir), default_kokoro_voice=args.kokoro_voice)
        if not args.render_only:
            install_groq_only_router(
                groq_api_key=groq_key,
                groq_model=args.groq_model,
                min_interval_sec=args.llm_pause,
                max_tpm=GROQ_MAX_TPM,
            )

        target_units = resolve_target_units(args.units, queue_root, max_units=args.max_units)
        if not target_units:
            raise RuntimeError(f"No unit folders found in {queue_root}")
        redo_set = {u.strip() for u in (args.redo_units or []) if u.strip()}
        only_eps_set = set(args.only_eps) if args.only_eps else None
        if only_eps_set:
            _log(f"Targeted episode re-run mode: ONLY EP {sorted(only_eps_set)}")
        _log(f"Strict sequential queue ({len(target_units)} unit(s), 1 at a time): {target_units}")

        for unit_id in target_units:
            unit_force_redo = bool((args.force_redo or unit_id in redo_set) and not only_eps_set)
            try:
                rep = run_unit_video_only(
                    unit_id=unit_id,
                    queue_root=queue_root,
                    output_root=output_root,
                    groq_model=args.groq_model,
                    kokoro_voice=args.kokoro_voice,
                    rate_pct=args.rate,
                    force_redo=unit_force_redo,
                    only_eps=only_eps_set,
                    render_only=args.render_only,
                    allow_unverified=args.allow_unverified,
                )
                all_reports.append(rep)
                if rep["failed"] or rep.get("media_status") != "PASS":
                    exit_code = 1
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                _log(f"[FATAL UNIT] {unit_id}: {err_msg}")
                traceback.print_exc()
                fail_rep = {
                    "unit_id": unit_id,
                    "video_only": True,
                    "force_redo": unit_force_redo,
                    "total_episodes": 0,
                    "rendered_episodes": 0,
                    "built_count": 0,
                    "skipped_count": 0,
                    "failed_count": 1,
                    "episodes": [],
                    "failed": [{"episode": "UNIT", "error": err_msg}],
                }
                all_reports.append(fail_rep)
                exit_code = 1

        top_summary = output_root / "batch_summary.json"
        top_summary.write_text(json.dumps({"video_only": True, "units": all_reports}, indent=2), encoding="utf-8")
        _log(f"Batch summary saved: {top_summary} | EXIT CODE: {exit_code}")
    finally:
        _clean_teardown()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
