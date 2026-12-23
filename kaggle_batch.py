"""Groq-only, Video-only Kaggle GPU T4 x2 batch runner for KTR CORΞBOOK.

Expected 3-file input folder per unit inside queue/<unit_id>/:
  1. unit_ppt.pdf     (lecture deck PDF; falls back to material.pdf)
  2. unit_spine.json  (pre-built syllabus spine; falls back to existing output copy)
  3. pyq_bank.json    (optional-but-preferred real PYQ bank tagged by year/session & marks)

Design guarantees:
  - Groq-only (`openai/gpt-oss-120b` via https://api.groq.com/openai/v1) — ZERO Gemini calls/keys.
  - Video-only by default (`VIDEO_ONLY = True`) — skips all PDF/notes/Q-bank generators.
  - Kokoro-ONNX GPU TTS (`bm_george`, 1.15x default, Roman numeral & phonetic normalization).
  - Stays cleanly under 8K TPM / 10 RPM (rolling 60s token budget + >=7s spacing).
  - Pre-validation Pydantic coercion + exact error-feedback retry (up to 4 retries) for
    EpisodeScript and ExpansionPatch.
  - Per-episode checkpoint resume (`videos/EPxx.mp4` + `_scripts/EPxx_script.json`).
  - SRM 2M / 4M / 12M walkthroughs wired to real matched PYQs (no fake years ever).
  - Clean local storage under /kaggle/working/output/<unit_id>/ + pluggable R2 upload hook.
  - Completion Gate summary + clean process teardown (zero Kaggle idle hangs).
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
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, ValidationError

from batch_cli import parse_unit_dir_meta
from engine import llm_planner, pipeline, tts_engine
from engine.config import (
    DEFAULT_RATE_PCT,
    check_ffmpeg,
    fix_tts_pronunciation,
    get_bundle_dirs,
    normalize_unit,
    sanitize_code,
    sanitize_semester,
)
from engine.manifest_r2 import load_or_init_manifest, update_manifest_video
from engine.pdf_extractor import extract_pdf_bytes
from engine.syllabus_gate import UnitSpine, get_episode_sliced_text, spine_to_plan_items

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VIDEO_ONLY = True
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MAX_TPM = 7200           # conservative cap under 8K TPM
GROQ_MIN_INTERVAL_SEC = 7.0   # <= 8.5 RPM (safely under 10 RPM)
GROQ_MAX_INPUT_CHARS = 12000  # ~3,300 input tokens at ~3.6 chars/token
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

    _log(
        f"Secrets check — GROQ_API_KEY={_mask_tail(out['GROQ_API_KEY'])} | "
        f"R2={'configured' if all(out[k] for k in names[2:]) else 'disabled (local output only)'}"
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
        # Applies Roman-numeral expansion (Meiosis II -> Meiosis two) + phonetic overrides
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
# 3. Pre-Validation Pydantic Coercion (Fixes EpisodeScript & ExpansionPatch!)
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
    """Strip markdown fences, fix smart quotes / trailing commas, and extract outermost JSON."""
    cleaned = llm_planner._sanitize_raw_json(raw_text or "")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Grab outermost {...} or [...] if stray prose surrounds JSON
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            return json.loads(llm_planner._sanitize_raw_json(cleaned[first_brace : last_brace + 1]))
        first_br = cleaned.find("[")
        last_br = cleaned.rfind("]")
        if first_br != -1 and last_br > first_br:
            return json.loads(llm_planner._sanitize_raw_json(cleaned[first_br : last_br + 1]))
        raise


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

    # Segments
    segs: List[Dict[str, Any]] = []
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

    # Nodes
    nodes: List[Dict[str, Any]] = []
    for nd in (raw.get("nodes") or []):
        if isinstance(nd, str):
            nodes.append({"label": nd.strip(), "sublabel": "", "color": "cyan"})
        elif isinstance(nd, dict):
            nodes.append({
                "label": str(nd.get("label") or nd.get("title") or nd.get("name") or nd.get("text") or "Step").strip(),
                "sublabel": str(nd.get("sublabel") or "").strip(),
                "color": _norm_color(nd.get("color"), "cyan"),
            })

    # Edges
    edges: List[Dict[str, Any]] = []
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

    # Comparison rows
    rows: List[Dict[str, Any]] = []
    for r in (raw.get("rows") or []):
        if isinstance(r, (list, tuple)) and len(r) >= 2:
            rows.append({"left": str(r[0]).strip(), "right": str(r[1]).strip()})
        elif isinstance(r, dict):
            rows.append({
                "left": str(r.get("left") or r.get("col1") or r.get("a") or r.get("feature") or "").strip(),
                "right": str(r.get("right") or r.get("col2") or r.get("b") or r.get("value") or "").strip(),
            })

    # Graph points
    pts: List[List[float]] = []
    for p in (raw.get("points") or []):
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            pts.append([_to_float(p[0], 0.0), _to_float(p[1], 0.0)])

    direction = str(raw.get("direction") or "horizontal").strip().lower()
    if direction not in ("horizontal", "vertical"):
        direction = "horizontal"

    matrix_rows = [
        [str(c) for c in row] if isinstance(row, list) else [str(row)]
        for row in (raw.get("matrix_rows") or [])
    ]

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
    if isinstance(flow_raw, str):
        flow_list = [p.strip() for p in re.split(r"→|->|,", flow_raw) if p.strip()]
    else:
        flow_list = [str(x).strip() for x in flow_raw if str(x).strip()]
    return {
        "core_definition": str(raw.get("core_definition") or raw.get("definition") or fallback_title).strip(),
        "core_formula": str(raw.get("core_formula") or raw.get("formula") or "").strip(),
        "mini_flow": flow_list[:5],
        "top_exam_trap": str(raw.get("top_exam_trap") or raw.get("exam_trap") or raw.get("trap") or "Verify key distinctions carefully.").strip(),
    }


def _coerce_beat(raw: Any, beat_idx: int) -> Dict[str, Any]:
    if isinstance(raw, str):
        return {
            "beat_num": beat_idx,
            "kind": "line",
            "tag": "",
            "text": raw.strip()[:80],
            "sub_points": [],
            "equation": "",
            "accent": "white",
            "diagram_stage": 0,
            "pause_after_sec": 0.0,
            "narration": raw.strip(),
        }
    if not isinstance(raw, dict):
        raw = {}
    sub_raw = raw.get("sub_points") or raw.get("bullets") or raw.get("checkpoints") or []
    if isinstance(sub_raw, str):
        sub_list = [sub_raw.strip()] if sub_raw.strip() else []
    else:
        sub_list = [str(s).strip() for s in sub_raw if str(s).strip()]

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
    beats = [_coerce_beat(bt, i + 1) for i, bt in enumerate(beats_raw)]
    if not beats:
        beats = [_coerce_beat("Key concept summary.", 1)]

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
    if name == "EpisodeScript":
        if not isinstance(data, dict):
            return data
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
    errs = exc.errors()[:max_errors]
    lines = []
    for e in errs:
        loc = ".".join(str(p) for p in e.get("loc", ()))
        lines.append(f"- {loc}: {e.get('msg')} (got {str(e.get('input'))[:60]!r})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Groq-Only Rate-Limited Caller (<= 8K TPM / <= 10 RPM + Error Feedback)
# ---------------------------------------------------------------------------

class GroqRateLimiter:
    """Rolling 60s token bucket + minimum inter-request interval (keeps <= 8K TPM, <= 10 RPM)."""

    def __init__(self, max_tpm: int = GROQ_MAX_TPM, min_interval_sec: float = GROQ_MIN_INTERVAL_SEC) -> None:
        self.max_tpm = max_tpm
        self.min_interval_sec = min_interval_sec
        self._lock = threading.Lock()
        self._last_ts: float = 0.0
        self._window: Deque[Tuple[float, int]] = deque()

    def wait_for_budget(self, est_tokens: int, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        with self._lock:
            now = time.monotonic()
            # Drop entries older than 60s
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
    marker = re.search(r"(===\s*(?:ASSIGNED PDF|BASE LEARNING|IN_SYLLABUS|UPLOADED PYQ).*?===)", txt)
    if marker and marker.start() < max_chars // 2:
        prefix = txt[: marker.end()].strip()
        source = txt[marker.end() :].strip()
        budget = max(1200, max_chars - len(prefix) - 180)
        head = int(budget * 0.65)
        tail = budget - head
        return f"{prefix}\n{source[:head].rstrip()}\n\n[...middle trimmed for 8K TPM budget...]\n\n{source[-tail:].lstrip()}"
    head = int(max_chars * 0.72)
    tail = max_chars - head - 80
    return f"{txt[:head].rstrip()}\n\n[...trimmed for 8K TPM budget...]\n\n{txt[-tail:].lstrip()}"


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
):
    """Groq-only structured JSON caller with pre-validation coercion & Pydantic error-feedback retries."""
    from openai import OpenAI  # type: ignore

    if not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Set it in Kaggle Secrets or os.environ.")

    compact_schema = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
    if len(compact_schema) > 4200:
        compact_schema = compact_schema[:4200]
    full_system = (
        f"{system_prompt}\n\n"
        "Return ONLY one valid JSON object matching this schema (no markdown fences, no commentary):\n"
        f"{compact_schema}"
    )
    base_user = _chunk_prompt_for_groq(user_prompt, max_chars=GROQ_MAX_INPUT_CHARS)
    cur_user = base_user
    last_raw = ""
    last_exc: Optional[Exception] = None

    with OpenAI(api_key=groq_api_key, base_url=GROQ_BASE_URL) as client:
        for attempt in range(1, max_retries + 2):  # 1 initial + up to max_retries retries
            est_in = int((len(full_system) + len(cur_user)) / 3.6)
            rate_limiter.wait_for_budget(est_tokens=est_in + 1200, sleep_fn=sleep_fn)
            msg = f"[GROQ] {schema_cls.__name__} via {groq_model} (attempt {attempt}/{max_retries + 1}, ~{est_in} in-tok)"
            _log(msg)
            if status_cb:
                status_cb(msg)
            try:
                resp = client.chat.completions.create(
                    model=groq_model,
                    messages=[
                        {"role": "system", "content": full_system},
                        {"role": "user", "content": cur_user},
                    ],
                    response_format={"type": "json_object"},
                    max_tokens=max_tokens,
                )
                last_raw = (resp.choices[0].message.content or "").strip()
                if not last_raw:
                    raise RuntimeError("Groq returned empty content.")
            except Exception as exc:
                last_exc = exc
                err_low = str(exc).lower()
                is_429 = "429" in err_low or "rate_limit" in err_low or "rate limit" in err_low or "tpm" in err_low
                if attempt <= max_retries:
                    hint = llm_planner._extract_retry_after_seconds(exc)
                    base_wait = GROQ_429_BACKOFF_SEC[min(attempt - 1, len(GROQ_429_BACKOFF_SEC) - 1)]
                    wait = (hint + 2.0) if (hint and is_429) else (base_wait + random.uniform(1.0, 3.0))
                    _log(f"[GROQ RETRY] {type(exc).__name__}: {str(exc)[:140]} — waiting {wait:.1f}s")
                    sleep_fn(wait)
                    if is_429:
                        cur_user = _chunk_prompt_for_groq(base_user, max_chars=int(GROQ_MAX_INPUT_CHARS * 0.78))
                    continue
                raise

            # Parse JSON -> Coerce quirks -> Validate Pydantic
            try:
                parsed = _extract_json_object(last_raw)
                coerced = coerce_payload_for_schema(parsed, schema_cls)
                return schema_cls.model_validate(coerced), groq_model
            except ValidationError as ve:
                last_exc = ve
                concise_err = _format_validation_errors(ve)
                _log(f"[PYDANTIC ERROR] {schema_cls.__name__} attempt {attempt}:\n{concise_err}")
                if attempt <= max_retries:
                    # Exact error-feedback retry: send ONLY concise failing fields back to Groq
                    cur_user = (
                        f"Your previous JSON for `{schema_cls.__name__}` failed validation on these exact fields:\n"
                        f"{concise_err}\n\n"
                        "FIX ONLY the failing fields above and return the COMPLETE, valid JSON object.\n"
                        f"PREVIOUS JSON (truncated safely):\n{last_raw[:9000]}"
                    )
                    continue
                raise
            except json.JSONDecodeError as je:
                last_exc = je
                _log(f"[JSON ERROR] {schema_cls.__name__} attempt {attempt}: {je} (chars={len(last_raw)})")
                if attempt <= max_retries:
                    cur_user = (
                        f"{base_user}\n\n"
                        f"CRITICAL RETRY: Your previous reply was invalid JSON ({je}). "
                        "Keep strings concise and return ONE complete, strictly valid JSON object only."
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
    """Patch engine.llm_planner.call_tier_structured_json strictly to Groq-only."""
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
    _log(f"Patched LLM router -> GROQ-ONLY ({groq_model}, <= {max_tpm} TPM, >= {min_interval_sec:.1f}s gap).")
    return limiter


# ---------------------------------------------------------------------------
# 5. Real PYQ Matcher (SRM 2M / 4M / 12M — ZERO Fake Years!)
# ---------------------------------------------------------------------------

_PYQ_STOP = {
    "the", "and", "for", "with", "from", "into", "that", "this", "what", "when", "where",
    "unit", "part", "explain", "define", "write", "notes", "compare", "differentiate",
    "describe", "briefly", "detail", "diagram", "example", "short", "long", "questions",
    "basics", "introduction", "overview", "structure", "function", "process", "types",
}


def _pyq_tokens(text: str) -> Set[str]:
    return {w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", (text or "").lower()) if w not in _PYQ_STOP and len(w) >= 4}


def _load_pyq_entries(pyq_path: Path) -> List[Dict[str, str]]:
    """Load real PYQ records from common JSON layouts into normalized dicts."""
    raw = json.loads(pyq_path.read_text(encoding="utf-8", errors="replace"))
    entries: List[Dict[str, str]] = []

    def _norm_item(it: Dict[str, Any], default_marks: str = "") -> Optional[Dict[str, str]]:
        q = str(it.get("question") or it.get("q") or it.get("text") or "").strip()
        if not q:
            return None
        marks = str(it.get("marks") or it.get("mark_tier") or default_marks or "").strip().upper()
        if marks and marks.isdigit():
            marks = f"{marks}M"
        session = str(it.get("session") or it.get("year") or it.get("exam") or "PYQ").strip()
        topic = str(it.get("topic") or it.get("tag") or "").strip()
        tags = it.get("tags") or []
        tag_str = " ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags)
        return {"question": q, "marks": marks, "session": session, "topic": topic, "tags": tag_str}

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


def build_pyq_context_for_episode(pyq_entries: List[Dict[str, str]], ep_title: str, ep_scope: str, key_terms: List[str]) -> Tuple[str, List[Dict[str, str]]]:
    """
    Match up to 1x2M + 1x4M + 1x12M REAL PYQs strictly by topic/tag overlap.
    Never invents fake PYQs or years!
    """
    if not pyq_entries:
        _log(f"[PYQ] Warning: no pyq_bank.json entries available for '{ep_title}' — using Practice Pattern notice.")
        return (
            "EXAM WALKTHROUGH PYQ RULE (2M / 4M / 12M SRM PATTERN):\n"
            "- No `pyq_bank.json` was provided for this unit.\n"
            "- Label every exam walkthrough question as `Practice pattern — no direct PYQ tagged for this topic`.\n"
            "- STRICTLY FORBIDDEN: do NOT invent or fabricate any exam year or fake 'PYQ' tag!",
            [],
        )

    ep_toks = _pyq_tokens(f"{ep_title} {ep_scope} {' '.join(key_terms)}")
    scored: List[Tuple[int, Dict[str, str]]] = []
    for item in pyq_entries:
        q_toks = _pyq_tokens(f"{item.get('topic', '')} {item.get('tags', '')} {item.get('question', '')}")
        overlap = len(ep_toks & q_toks)
        if overlap > 0:
            scored.append((overlap, item))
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
            "EXAM WALKTHROUGH PYQ RULE (2M / 4M / 12M SRM PATTERN):\n"
            f"- Zero entries in `pyq_bank.json` matched topic '{ep_title}'.\n"
            "- Display the clean note: `Practice pattern — no direct PYQ tagged for this topic`.\n"
            "- STRICTLY FORBIDDEN: do NOT fabricate any year, session, or fake PYQ!",
            [],
        )

    lines = [
        "REAL MATCHED PYQs (USE EXACT YEAR/SESSION & MARKS — DO NOT INVENT FAKE PYQs):"
    ]
    for it in selected:
        lines.append(f"- [{it['session']} | {it['marks']}] {it['question']}")
    lines.append("Cover these exact questions in the penultimate 2M / 4M / 12M SRM Exam Walkthrough board.")
    return "\n".join(lines), selected


# ---------------------------------------------------------------------------
# 6. Storage Hook (Local Clean Output + Optional Cloudflare R2 Stub)
# ---------------------------------------------------------------------------

def upload_to_r2_if_configured(unit_backup_dir: Path, unit_id: str) -> bool:
    """Clean pluggable hook for future Cloudflare R2 upload (no-op unless R2 creds exist)."""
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
# 7. Resolve 3-File Input Folder (unit_ppt.pdf, unit_spine.json, pyq_bank.json)
# ---------------------------------------------------------------------------

def resolve_video_unit_inputs(unit_dir: Path, output_root: Path) -> Tuple[Path, UnitSpine, List[Dict[str, str]]]:
    """
    Resolve:
      1. unit_ppt.pdf (fallback: material.pdf)
      2. unit_spine.json (fallback: existing output/<unit_id>/unit_spine.json or staging copy)
      3. pyq_bank.json (optional-but-preferred; fallback: queue/pyq_bank.json)
    """
    ppt_path = unit_dir / "unit_ppt.pdf"
    if not ppt_path.exists():
        ppt_path = unit_dir / "material.pdf"
    if not ppt_path.exists():
        raise FileNotFoundError(f"Missing unit_ppt.pdf (or material.pdf) in {unit_dir}")

    spine_candidates = [
        unit_dir / "unit_spine.json",
        output_root / unit_dir.name / "unit_spine.json",
        Path("output") / unit_dir.name / "unit_spine.json",
    ]
    spine_path = next((p for p in spine_candidates if p.exists()), None)
    if not spine_path:
        raise FileNotFoundError(
            f"Missing unit_spine.json for {unit_dir.name}. Checked: {[str(p) for p in spine_candidates]}"
        )
    spine = UnitSpine.load(spine_path)

    pyq_candidates = [unit_dir / "pyq_bank.json", unit_dir.parent / "pyq_bank.json"]
    pyq_path = next((p for p in pyq_candidates if p.exists()), None)
    pyq_entries: List[Dict[str, str]] = []
    if pyq_path:
        pyq_entries = _load_pyq_entries(pyq_path)
        _log(f"Loaded {len(pyq_entries)} real PYQ entries from {pyq_path}")
    else:
        _log(f"No pyq_bank.json found for {unit_dir.name} (will use Practice Pattern notice — no fake years).")

    return ppt_path, spine, pyq_entries


# ---------------------------------------------------------------------------
# 8. Sequential Video-Only Unit Runner + Completion Gate
# ---------------------------------------------------------------------------

def run_unit_video_only(
    unit_id: str,
    queue_root: Path,
    output_root: Path,
    groq_model: str,
    kokoro_voice: str,
    rate_pct: int,
) -> Dict[str, Any]:
    unit_dir = queue_root / unit_id
    if not unit_dir.is_dir():
        raise FileNotFoundError(f"Queued unit folder not found: {unit_dir}")

    ppt_path, spine, pyq_entries = resolve_video_unit_inputs(unit_dir, output_root)
    sem_def, subj_def, unit_def = parse_unit_dir_meta(unit_dir)
    semester = sanitize_semester(spine.semester or sem_def)
    subject_code = sanitize_code(spine.subject_code or subj_def)
    _, unit_tag = normalize_unit(spine.unit_tag or unit_def)

    unit_backup_dir = output_root / unit_id
    (unit_backup_dir / "videos").mkdir(parents=True, exist_ok=True)
    (unit_backup_dir / "_scripts").mkdir(parents=True, exist_ok=True)

    # Copy unit_spine.json into unit output for self-contained bundles
    spine_out = unit_backup_dir / "unit_spine.json"
    if not spine_out.exists():
        spine.save(spine_out)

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

    base_pdf = extract_pdf_bytes(ppt_path.read_bytes(), filename=ppt_path.name)
    _log(f"UNIT {unit_id}: {ppt_path.name} ({base_pdf.page_count} pgs) | {spine.total_episodes} episodes | VIDEO_ONLY=True")

    plan_items = spine_to_plan_items(spine)
    built: List[str] = []
    skipped: List[str] = []
    failed: List[Dict[str, str]] = []

    for s_ep, p_ep in zip(spine.episodes, plan_items):
        ep_name = f"EP{s_ep.ep_num:02d}"
        final_mp4 = unit_backup_dir / "videos" / f"{ep_name}.mp4"
        final_script = unit_backup_dir / "_scripts" / f"{ep_name}_script.json"

        # Checkpoint 1: skip completed MP4
        if final_mp4.exists() and final_mp4.stat().st_size >= MIN_VALID_MP4_BYTES:
            _log(f"[SKIP] {unit_id}/{ep_name}.mp4 already rendered ({final_mp4.stat().st_size / 1e6:.2f} MB).")
            skipped.append(f"{ep_name}.mp4")
            continue

        # Checkpoint 2: reuse already-validated script if rendering failed previously
        pre_script = None
        if final_script.exists() and final_script.stat().st_size > 100:
            try:
                raw_s = json.loads(final_script.read_text(encoding="utf-8"))
                coerced_s = coerce_payload_for_schema(raw_s, llm_planner.EpisodeScript)
                pre_script = llm_planner.EpisodeScript.model_validate(coerced_s)
                _log(f"[RESUME] Reusing saved {ep_name}_script.json ({pre_script.total_words} words).")
            except Exception:
                pre_script = None

        try:
            sliced = get_episode_sliced_text(base_pdf.full_text, s_ep, spine)
            pyq_ctx, matched_pyqs = build_pyq_context_for_episode(pyq_entries, s_ep.title, s_ep.scope_summary, s_ep.key_terms)
            _log(
                f"[BUILD] {unit_id}/{ep_name} ({s_ep.ep_num}/{spine.total_episodes}): {s_ep.title} "
                f"| matched_pyqs={len(matched_pyqs)}"
            )
            summary = pipeline.run_episode_pipeline(
                pdf_text=base_pdf.full_text,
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
                sliced_text_override=sliced,
                pyq_context_text=pyq_ctx,
                pre_script=pre_script,
                progress_cb=lambda pct, stg, dtl, en=ep_name: _log(f"  {en} [{int(pct*100):3d}%] {stg}: {dtl}"),
            )
            # Move finished outputs into clean backup folder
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
            built.append(f"{ep_name}.mp4 ({summary.size_mb:.2f} MB)")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc)[:220]}"
            _log(f"[ERROR] {unit_id}/{ep_name} failed: {err_msg}")
            traceback.print_exc()
            failed.append({"episode": ep_name, "error": err_msg})

    # Cleanup temporary staging folder cleanly
    shutil.rmtree(work_base, ignore_errors=True)
    # Optional future R2 upload hook (no-op unless R2 credentials are set)
    upload_to_r2_if_configured(unit_backup_dir, unit_id)

    total_eps = spine.total_episodes
    rendered_eps = len(built) + len(skipped)
    return {
        "unit_id": unit_id,
        "total_episodes": total_eps,
        "rendered_episodes": rendered_eps,
        "built": built,
        "skipped": skipped,
        "failed": failed,
    }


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
    p = argparse.ArgumentParser(description="KTR CORΞBOOK Groq-Only Video-Only Kaggle Runner")
    p.add_argument("--units", nargs="+", required=True, help="Target unit folder names inside queue/")
    p.add_argument("--queue-dir", default="queue", help="Path to queue/ directory")
    p.add_argument("--output-dir", default=str(DEFAULT_KAGGLE_OUTPUT_DIR), help="Output directory")
    p.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="Kokoro model directory")
    p.add_argument("--groq-model", default=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL), help="Groq model ID")
    p.add_argument("--kokoro-voice", default=DEFAULT_KOKORO_VOICE, help="Kokoro voice (default: bm_george)")
    p.add_argument("--rate", type=int, default=DEFAULT_RATE_PCT, help="Speech rate percent (default: +15)")
    p.add_argument("--llm-pause", type=float, default=GROQ_MIN_INTERVAL_SEC, help="Min seconds between Groq calls")
    p.add_argument("--video-only", action="store_true", default=VIDEO_ONLY, help="Video-only mode (default: True)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    exit_code = 0
    summary: List[Dict[str, Any]] = []
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        secrets = load_secrets()
        groq_key = secrets["GROQ_API_KEY"]
        if not groq_key:
            raise RuntimeError("GROQ_API_KEY is missing. Add it to Kaggle Secrets before running.")

        ff_ok, _, _, ff_msg = check_ffmpeg()
        if not ff_ok:
            raise RuntimeError(ff_msg)

        install_kokoro_tts(Path(args.models_dir), default_kokoro_voice=args.kokoro_voice)
        install_groq_only_router(
            groq_api_key=groq_key,
            groq_model=args.groq_model,
            min_interval_sec=args.llm_pause,
            max_tpm=GROQ_MAX_TPM,
        )

        queue_root = Path(args.queue_dir).resolve()
        for unit_id in args.units:
            try:
                st = run_unit_video_only(
                    unit_id=unit_id.strip(),
                    queue_root=queue_root,
                    output_root=output_root,
                    groq_model=args.groq_model,
                    kokoro_voice=args.kokoro_voice,
                    rate_pct=args.rate,
                )
                summary.append(st)
                if st["failed"]:
                    exit_code = 1
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                _log(f"[FATAL UNIT] {unit_id}: {err_msg}")
                traceback.print_exc()
                summary.append({
                    "unit_id": unit_id,
                    "total_episodes": 0,
                    "rendered_episodes": 0,
                    "built": [],
                    "skipped": [],
                    "failed": [{"episode": "UNIT", "error": err_msg}],
                })
                exit_code = 1

        # Save single clean batch summary manifest
        summary_path = output_root / "batch_summary.json"
        summary_path.write_text(json.dumps({"video_only": True, "units": summary}, indent=2), encoding="utf-8")

        _log("==================== COMPLETION GATE ====================")
        for st in summary:
            _log(f"  {st['unit_id']}: {st['rendered_episodes']} / {st['total_episodes']} episodes rendered")
            for f_item in st["failed"]:
                _log(f"    FAILED -> {f_item['episode']}: {f_item['error']}")
        _log(f"Summary saved: {summary_path}")
        _log(f"EXIT CODE: {exit_code}")
    finally:
        _clean_teardown()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
