"""Self-contained Kaggle GPU T4 x2 sequential batch runner for KTR CORΞBOOK.

Reuses the existing ktr-corebook-studio codebase (watermarks, slide renderer,
two-pass <8 MB FFmpeg compressor, syllabus_gate, bundle_assets, manifest_r2)
while swapping in:
  1. TTS: kokoro-onnx + soundfile + onnxruntime-gpu (NO edge-tts!)
  2. LLM routing (2 providers, 3 roles, strict 7s pause between calls):
     - HIGH     : gemini-helium / gemini-4-hydrogen -> gemini-3.5-flash-lite on 429/503
     - QUANTITY : gemini-3.5-flash-lite primary (fallback: gemini-3.1-flash-lite)
     - BACKUP   : Groq (https://api.groq.com/openai/v1) openai/gpt-oss-120b
                  ONLY after Gemini fails twice, with chunked text slices (<=3500 input tokens).
  3. Checkpointing: Immediate upload of every finished asset to Cloudinary under
     ktr-corebook/<unit_id>/ + local backup under /kaggle/working/output/<unit_id>/.
     Skips any episode or asset already present locally or in Cloudinary.
"""

from __future__ import annotations

import argparse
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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from pydantic import ValidationError

from batch_cli import parse_unit_dir_meta
from engine import bundle_assets, llm_planner, pipeline, syllabus_gate, tts_engine
from engine.config import (
    DEFAULT_RATE_PCT,
    HIGH_TIER_CHOICES,
    check_ffmpeg,
    fix_tts_pronunciation,
    get_bundle_dirs,
    normalize_unit,
    sanitize_code,
    sanitize_semester,
)
from engine.manifest_r2 import (
    load_or_init_manifest,
    update_manifest_asset,
    update_manifest_video,
)
from engine.pdf_builder import check_weasyprint
from engine.pdf_extractor import extract_pdf_bytes
from engine.syllabus_gate import (
    UnitSpine,
    build_unit_spine,
    get_episode_sliced_text,
    spine_to_plan_items,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MAX_INPUT_TOKENS = 3500
# Conservative token approximation (~3.6 chars/token) so chunked prompts stay <=3500 tokens
GROQ_MAX_INPUT_CHARS = int(GROQ_MAX_INPUT_TOKENS * 3.6)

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
CLOUDINARY_ROOT_FOLDER = "ktr-corebook"
DEFAULT_LLM_PAUSE_SEC = 7.0

# Mapping legacy edge-tts voice names -> natural Kokoro voices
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
# 1. Secrets Loading (kaggle_secrets first, os.environ fallback)
# ---------------------------------------------------------------------------

SECRET_NAMES = (
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "CLOUDINARY_CLOUD_NAME",
    "CLOUDINARY_API_KEY",
    "CLOUDINARY_API_SECRET",
)


def load_secrets() -> Dict[str, str]:
    """Read required secrets strictly via UserSecretsClient with os.environ fallback."""
    secrets: Dict[str, str] = {}
    client = None
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
        _log("Using kaggle_secrets.UserSecretsClient() for secret lookup.")
    except Exception:
        _log("kaggle_secrets not available — falling back to os.environ.")

    for name in SECRET_NAMES:
        val = ""
        if client is not None:
            try:
                raw = client.get_secret(name)
                val = (raw or "").strip()
            except Exception:
                val = ""
        if not val:
            val = (os.getenv(name) or "").strip()
        secrets[name] = val
        if val:
            os.environ[name] = val

    # Populate GEMINI_API_KEY_1 mirror if unset so engine helpers see it cleanly
    if secrets["GEMINI_API_KEY"] and not os.getenv("GEMINI_API_KEY_1"):
        os.environ["GEMINI_API_KEY_1"] = secrets["GEMINI_API_KEY"]

    # Safe diagnostic line (never prints full values)
    _log(
        "Secrets check — "
        f"GEMINI_API_KEY={_mask_tail(secrets['GEMINI_API_KEY'])} | "
        f"GROQ_API_KEY={_mask_tail(secrets['GROQ_API_KEY'])} | "
        f"CLOUDINARY_CLOUD_NAME={'set' if secrets['CLOUDINARY_CLOUD_NAME'] else 'missing'} | "
        f"CLOUDINARY_API_KEY={_mask_tail(secrets['CLOUDINARY_API_KEY'])} | "
        f"CLOUDINARY_API_SECRET={_mask_tail(secrets['CLOUDINARY_API_SECRET'])}"
    )
    return secrets


# ---------------------------------------------------------------------------
# 2. Kokoro-ONNX GPU TTS Engine (replaces edge-tts completely)
# ---------------------------------------------------------------------------

_kokoro_instance = None
_kokoro_lock = threading.Lock()


def ensure_kokoro_models(models_dir: Path = DEFAULT_MODELS_DIR) -> Tuple[Path, Path]:
    """Download kokoro-v1.0.int8.onnx and voices-v1.0.bin once if missing."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = models_dir / "kokoro-v1.0.int8.onnx"
    voices_path = models_dir / "voices-v1.0.bin"

    for url, dest in ((KOKORO_MODEL_URL, onnx_path), (KOKORO_VOICES_URL, voices_path)):
        if dest.exists() and dest.stat().st_size > 1_000_000:
            _log(f"Kokoro asset cached: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        _log(f"Downloading {dest.name} -> {dest} ...")
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp_dest)
        tmp_dest.replace(dest)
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
            _log(f"ONNX Runtime available providers: {providers}")
            if "CUDAExecutionProvider" in providers:
                os.environ.setdefault("ONNX_PROVIDER", "CUDAExecutionProvider")
        except Exception as exc:
            _log(f"ONNX Runtime provider probe skipped ({exc}); using Kokoro default.")

        _kokoro_instance = Kokoro(str(onnx_path), str(voices_path))
        _log(f"Kokoro-ONNX initialized from {models_dir}")
        return _kokoro_instance


def _resolve_kokoro_voice(requested_voice: str, default_voice: str = "bm_george") -> Tuple[str, str]:
    """Return (kokoro_voice_name, lang_code)."""
    v = (requested_voice or "").strip()
    if v in _KOKORO_VOICE_MAP:
        v = _KOKORO_VOICE_MAP[v]
    elif not re.match(r"^[ab][mf]_[a-z]+$", v):
        v = default_voice
    lang = "en-gb" if v.startswith(("bm_", "bf_")) else "en-us"
    return v, lang


def _split_for_kokoro(text: str, max_chars: int = 380) -> List[str]:
    """Split narration cleanly at sentence/clause boundaries for Kokoro's token window."""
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
            # Break very long sentence on commas/semicolons or word limits
            subparts = re.split(r"(?<=[,;:\u2014])\s+", sent)
            for sp in subparts:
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
                        words = sp.split()
                        buf = ""
                        for w in words:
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


def install_kokoro_tts(models_dir: Path, default_kokoro_voice: str = "bm_george") -> None:
    """Monkey-patch engine.pipeline & engine.tts_engine to synthesize strictly via Kokoro-ONNX."""
    kokoro = _load_kokoro(models_dir)
    ok_ff, ffmpeg_path, ffprobe_path, ff_msg = check_ffmpeg()
    if not ok_ff or not ffmpeg_path or not ffprobe_path:
        raise RuntimeError(ff_msg)

    def _kokoro_synthesize_slide_audio(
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
                sample_parts: List[Any] = []
                sample_rate = 24000
                for c_idx, chunk in enumerate(chunks):
                    audio, sr = kokoro.create(chunk, voice=k_voice, speed=speed, lang=lang)
                    sample_rate = int(sr)
                    sample_parts.append(np.asarray(audio, dtype=np.float32))
                    if c_idx + 1 < len(chunks):
                        sample_parts.append(np.zeros(int(sample_rate * 0.06), dtype=np.float32))

                full_audio = np.concatenate(sample_parts) if len(sample_parts) > 1 else sample_parts[0]
                sf.write(str(wav_tmp), full_audio, sample_rate)

                # Encode to genuine MP3 matching expected extension (fallback to WAV copy if needed)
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
                    wait = 1.5 * (attempt + 1)
                    _log(f"Kokoro TTS retry {attempt + 1}/{max_retries} in {wait:.1f}s: {exc}")
                    sleep_fn(wait)
            finally:
                wav_tmp.unlink(missing_ok=True)

        raise RuntimeError(f"Kokoro-ONNX TTS failed after {max_retries} attempts: {last_exc}")

    tts_engine.synthesize_slide_audio = _kokoro_synthesize_slide_audio
    pipeline.synthesize_slide_audio = _kokoro_synthesize_slide_audio
    _log(f"Patched pipeline TTS -> Kokoro-ONNX (default voice={default_kokoro_voice}; edge-tts disabled).")


# ---------------------------------------------------------------------------
# 3. 2-Provider, 3-Role LLM Router (Gemini + Groq Backup, Strict 7s Pause)
# ---------------------------------------------------------------------------

_llm_pace_lock = threading.Lock()
_last_llm_call_ts: float = 0.0
_HIGH_QUALITY_SCHEMAS = {
    "_SpineLLMOutput",
    "PYQVaultData",
    "_MasteryPassOverview",
    "_MasteryPassModules",
    "_MasteryPassRevision",
    "EpisodeScript",
    "ExpansionPatch",
}


def _pace_llm(pause_sec: float) -> None:
    """Enforce strict sequential pause (default 7s) between consecutive LLM calls."""
    global _last_llm_call_ts
    with _llm_pace_lock:
        now = time.monotonic()
        if _last_llm_call_ts > 0.0 and pause_sec > 0.0:
            elapsed = now - _last_llm_call_ts
            if elapsed < pause_sec:
                wait = pause_sec - elapsed
                _log(f"Sequential LLM pacing: waiting {wait:.1f}s...")
                time.sleep(wait)
        _last_llm_call_ts = time.monotonic()


def _chunk_prompt_for_groq(user_prompt: str, max_chars: int = GROQ_MAX_INPUT_CHARS) -> str:
    """Keep Groq backup input strictly <= ~3500 input tokens while preserving instructions & boundaries."""
    txt = (user_prompt or "").strip()
    if len(txt) <= max_chars:
        return txt

    # Split into header/instructions and trailing source text block if present
    marker_match = re.search(r"(===\s*(?:IN_SYLLABUS|BASE LEARNING|ASSIGNED PDF|UPLOADED PYQ|QUESTION BANK).*?===)", txt)
    if marker_match and marker_match.start() < max_chars // 2:
        prefix = txt[: marker_match.end()].strip()
        source = txt[marker_match.end() :].strip()
        budget = max(1200, max_chars - len(prefix) - 220)
        head_len = int(budget * 0.65)
        tail_len = budget - head_len
        trimmed = (
            source[:head_len].rstrip()
            + "\n\n[...middle section trimmed to stay <=3500 tokens for Groq backup...]\n\n"
            + source[-tail_len:].lstrip()
        )
        return f"{prefix}\n{trimmed}"

    head_len = int(max_chars * 0.72)
    tail_len = max_chars - head_len - 90
    return (
        txt[:head_len].rstrip()
        + "\n\n[...trimmed to stay <=3500 tokens for Groq backup...]\n\n"
        + txt[-tail_len:].lstrip()
    )


def _call_groq_structured_json(
    groq_api_key: str,
    system_prompt: str,
    user_prompt: str,
    schema_cls,
    pause_sec: float = DEFAULT_LLM_PAUSE_SEC,
    max_tokens: int = 8192,
    status_cb: StatusCallback = None,
):
    """Surety backup via Groq OpenAI-compatible endpoint (openai/gpt-oss-120b, <=3500 input tokens)."""
    from openai import OpenAI  # type: ignore

    if not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is missing — cannot run Groq surety backup.")

    chunked_user = _chunk_prompt_for_groq(user_prompt, max_chars=GROQ_MAX_INPUT_CHARS)
    est_tokens = int(len(chunked_user) / 3.6)
    schema_hint = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
    # Keep system schema hint compact
    if len(schema_hint) > 4500:
        schema_hint = schema_hint[:4500]
    full_system = (
        f"{system_prompt}\n\n"
        "Return ONLY a single valid JSON object matching this JSON schema (no markdown fences, no commentary):\n"
        f"{schema_hint}"
    )

    client = OpenAI(api_key=groq_api_key, base_url=GROQ_BASE_URL)
    last_exc: Optional[Exception] = None

    for attempt in range(1, 3):
        _pace_llm(pause_sec)
        msg = (
            f"[GROQ BACKUP] Calling {GROQ_MODEL} for {schema_cls.__name__} "
            f"(~{est_tokens} input tok, attempt {attempt}/2)..."
        )
        _log(msg)
        if status_cb:
            status_cb(msg)
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": full_system},
                    {"role": "user", "content": chunked_user},
                ],
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
            )
            raw_text = (resp.choices[0].message.content or "").strip()
            if not raw_text:
                raise RuntimeError("Groq returned empty content.")
            try:
                data = json.loads(llm_planner._strip_json_fences(raw_text))
                return schema_cls.model_validate(data), GROQ_MODEL
            except (json.JSONDecodeError, ValidationError):
                data = json.loads(llm_planner._sanitize_raw_json(raw_text))
                return schema_cls.model_validate(data), GROQ_MODEL
        except Exception as exc:
            last_exc = exc
            _log(f"[GROQ BACKUP] Attempt {attempt}/2 failed: {type(exc).__name__}: {str(exc)[:180]}")
            if attempt < 2:
                chunked_user = _chunk_prompt_for_groq(user_prompt, max_chars=int(GROQ_MAX_INPUT_CHARS * 0.75))

    raise last_exc if last_exc else RuntimeError("Groq backup failed.")


def _build_kaggle_gemini_chain(tier: str, schema_name: str, locked_high_model: Optional[str]) -> List[str]:
    """
    2-Provider / 3-Role routing:
    - High quality (unit_spine, PYQ Vault, Mastery Notes, Video Scripts):
        gemini-helium / gemini-4-hydrogen -> gemini-3.5-flash-lite fallback on 429/503
    - Quantity & structured docs (Quick Notes, Q-Bank, Model Sweep, Short Notes, Formulas, Flashcards):
        gemini-3.5-flash-lite primary (-> gemini-3.1-flash-lite fallback)
    """
    tier_u = (tier or "HIGH").strip().upper()
    is_high = (tier_u == "HIGH") or (schema_name in _HIGH_QUALITY_SCHEMAS)
    if is_high:
        primary = (locked_high_model or HIGH_TIER_CHOICES[0]).strip()
        if primary not in HIGH_TIER_CHOICES:
            primary = HIGH_TIER_CHOICES[0]
        peer = [m for m in HIGH_TIER_CHOICES if m != primary]
        return [primary, *peer, "gemini-3.5-flash-lite"]
    return ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def install_kaggle_llm_router(
    gemini_api_key: str,
    groq_api_key: str,
    locked_high_model: str = "gemini-helium",
    pause_sec: float = DEFAULT_LLM_PAUSE_SEC,
) -> None:
    """Patch call_tier_structured_json across engine modules with Kaggle 2-provider router + 7s pause."""
    from google.genai import types

    def _kaggle_call_tier_structured_json(
        api_key: str,
        tier: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls,
        locked_high_model: Optional[str] = None,
        key_label: str = "Key 1",
        max_output_tokens: int = 16384,
        json_retries_per_model: int = 2,
        status_cb: StatusCallback = None,
        **kwargs,
    ):
        eff_gemini_key = (api_key or gemini_api_key or "").strip()
        eff_high = locked_high_model or "gemini-helium"
        chain = _build_kaggle_gemini_chain(tier, schema_cls.__name__, eff_high)
        client = llm_planner._build_client(eff_gemini_key) if eff_gemini_key else None

        gemini_failures = 0
        last_exc: Optional[Exception] = None
        if client is not None:
            for cur_model in chain:
                if llm_planner._is_model_exhausted("KAGGLE", cur_model):
                    _log(f"[GEMINI] Skipping quota-exhausted {cur_model}")
                    gemini_failures += 1
                    continue

                cur_max_tokens = int(max_output_tokens)
                cur_prompt = user_prompt
                for attempt in range(1, max(1, json_retries_per_model) + 1):
                    _pace_llm(pause_sec)
                    try:
                        _log(
                            f"[GEMINI] {schema_cls.__name__} [{tier}:{cur_model}] "
                            f"(attempt {attempt}/{max(1, json_retries_per_model)})"
                        )
                        resp = client.models.generate_content(
                            model=cur_model,
                            contents=cur_prompt,
                            config=types.GenerateContentConfig(
                                system_instruction=system_prompt,
                                max_output_tokens=cur_max_tokens,
                                response_mime_type="application/json",
                                response_schema=schema_cls,
                            ),
                        )
                        finish_reason = llm_planner._extract_finish_reason(resp)
                        raw_text = getattr(resp, "text", None) or ""
                        if llm_planner._is_truncated_reason(finish_reason):
                            _log(
                                f"[GEMINI TRUNCATED] {schema_cls.__name__} [{cur_model}] "
                                f"chars={len(raw_text)} finish={finish_reason}"
                            )
                        if not raw_text:
                            raise RuntimeError(f"{cur_model} returned empty response.")
                        try:
                            data = json.loads(llm_planner._strip_json_fences(raw_text))
                            return schema_cls.model_validate(data), cur_model
                        except (json.JSONDecodeError, ValidationError):
                            try:
                                data = json.loads(llm_planner._sanitize_raw_json(raw_text))
                                return schema_cls.model_validate(data), cur_model
                            except (json.JSONDecodeError, ValidationError) as je:
                                last_exc = je
                                gemini_failures += 1
                                llm_planner._log_json_failure(
                                    f"{schema_cls.__name__} [{cur_model}] finish={finish_reason}",
                                    raw_text, je, attempt, json_retries_per_model,
                                )
                                if attempt < json_retries_per_model:
                                    if llm_planner._is_truncated_reason(finish_reason) or "unterminated" in str(je).lower():
                                        cur_max_tokens = min(65536, cur_max_tokens * 2)
                                    cur_prompt = (
                                        user_prompt
                                        + "\n\nCRITICAL RETRY: Keep every string concise and return complete valid JSON only."
                                    )
                                    continue
                                break
                    except Exception as exc:
                        last_exc = exc
                        gemini_failures += 1
                        if llm_planner._is_quota_429_error(exc):
                            llm_planner._mark_model_exhausted("KAGGLE", cur_model)
                            _log(f"[GEMINI 429] {cur_model} exhausted — falling back...")
                            break
                        is_trans, reason = llm_planner._is_immediate_fallback_error(exc)
                        _log(f"[GEMINI ERROR] {cur_model}: {reason or type(exc).__name__} — advancing fallback...")
                        if is_trans:
                            time.sleep(random.uniform(3.0, 6.0))
                        break

                # If Gemini has already failed twice AND Groq backup key is configured, continue or trigger backup
                if gemini_failures >= 2 and cur_model == "gemini-3.5-flash-lite":
                    break
        else:
            gemini_failures = 2
            last_exc = RuntimeError("GEMINI_API_KEY not configured.")

        # Surety backup: ONLY if Gemini failed at least twice
        if gemini_failures >= 2 and groq_api_key:
            _log(f"[FAILOVER] Gemini failed {gemini_failures}x on {schema_cls.__name__} — invoking Groq ({GROQ_MODEL}) backup...")
            return _call_groq_structured_json(
                groq_api_key=groq_api_key,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema_cls=schema_cls,
                pause_sec=pause_sec,
                status_cb=status_cb,
            )

        raise last_exc if last_exc else RuntimeError(f"All providers failed for {schema_cls.__name__}.")

    llm_planner.call_tier_structured_json = _kaggle_call_tier_structured_json
    syllabus_gate.call_tier_structured_json = _kaggle_call_tier_structured_json
    bundle_assets.call_tier_structured_json = _kaggle_call_tier_structured_json
    _log(
        f"Patched LLM router -> HIGH={locked_high_model} (->3.5-flash-lite), "
        f"QUANTITY=3.5-flash-lite, BACKUP=Groq/{GROQ_MODEL}, pause={pause_sec:.1f}s"
    )


# ---------------------------------------------------------------------------
# 4. Cloudinary Checkpointing & Resume
# ---------------------------------------------------------------------------

class CloudinaryCheckpointer:
    """Uploads finished unit files immediately under ktr-corebook/<unit_id>/ and checks remote cache."""

    def __init__(self, cloud_name: str, api_key: str, api_secret: str) -> None:
        self.enabled = bool(cloud_name and api_key and api_secret)
        self._cloudinary = None
        self._uploader = None
        self._api = None
        if self.enabled:
            import cloudinary  # type: ignore
            import cloudinary.api  # type: ignore
            import cloudinary.uploader  # type: ignore

            cloudinary.config(
                cloud_name=cloud_name,
                api_key=api_key,
                api_secret=api_secret,
                secure=True,
            )
            self._cloudinary = cloudinary
            self._uploader = cloudinary.uploader
            self._api = cloudinary.api
            _log(f"Cloudinary checkpointing enabled (cloud={cloud_name}, folder={CLOUDINARY_ROOT_FOLDER}/<unit_id>/).")
        else:
            _log("Cloudinary credentials incomplete — running with local backup checkpointing only.")

    def _public_id_and_type(self, unit_id: str, rel_path: str) -> Tuple[str, str]:
        clean_rel = rel_path.replace("\\", "/").lstrip("/")
        is_video = clean_rel.lower().endswith((".mp4", ".mov", ".webm", ".mkv"))
        if is_video:
            stem = re.sub(r"\.[^.]+$", "", clean_rel)
            return f"{CLOUDINARY_ROOT_FOLDER}/{unit_id}/{stem}", "video"
        return f"{CLOUDINARY_ROOT_FOLDER}/{unit_id}/{clean_rel}", "raw"

    def remote_url_if_exists(self, unit_id: str, rel_path: str) -> Optional[str]:
        if not self.enabled:
            return None
        public_id, rtype = self._public_id_and_type(unit_id, rel_path)
        try:
            info = self._api.resource(public_id, resource_type=rtype)
            return info.get("secure_url") or info.get("url")
        except Exception:
            return None

    def download_if_exists(self, unit_id: str, rel_path: str, dest: Path) -> bool:
        url = self.remote_url_if_exists(unit_id, rel_path)
        if not url:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(url, dest)
            if dest.exists() and dest.stat().st_size > 0:
                _log(f"  [RESUME] Pulled {rel_path} from Cloudinary -> {dest}")
                return True
        except Exception as exc:
            _log(f"  [WARN] Could not pull {rel_path} from Cloudinary: {exc}")
        return False

    def upload_file(self, unit_id: str, rel_path: str, local_path: Path) -> Optional[str]:
        if not self.enabled or not local_path.exists() or local_path.stat().st_size == 0:
            return None
        public_id, rtype = self._public_id_and_type(unit_id, rel_path)
        try:
            res = self._uploader.upload(
                str(local_path),
                public_id=public_id,
                resource_type=rtype,
                overwrite=True,
                unique_filename=False,
                use_filename=False,
            )
            url = res.get("secure_url") or res.get("url")
            _log(f"  [CLOUD] Uploaded {rel_path} ({local_path.stat().st_size / 1e6:.2f} MB) -> {public_id}")
            return url
        except Exception as exc:
            _log(f"  [WARN] Cloudinary upload failed for {rel_path}: {exc}")
            return None


def _ensure_local_or_remote(
    cp: CloudinaryCheckpointer,
    unit_id: str,
    unit_backup_dir: Path,
    rel_paths: List[str],
) -> bool:
    """
    Return True if ALL files in rel_paths exist locally (non-empty) OR were pulled from Cloudinary.
    If present locally, ensure they are also backed up to Cloudinary.
    """
    all_ready = True
    for rel in rel_paths:
        local_f = unit_backup_dir / rel
        if local_f.exists() and local_f.stat().st_size > 0:
            continue
        if cp.download_if_exists(unit_id, rel, local_f):
            continue
        all_ready = False
    if all_ready:
        for rel in rel_paths:
            local_f = unit_backup_dir / rel
            if not cp.remote_url_if_exists(unit_id, rel):
                cp.upload_file(unit_id, rel, local_f)
    return all_ready


def _sync_files_to_backup_and_cloud(
    cp: CloudinaryCheckpointer,
    unit_id: str,
    bundle_root: Path,
    unit_backup_dir: Path,
    files: List[Path],
) -> List[Path]:
    """Copy generated files into /kaggle/working/output/<unit_id>/ and upload immediately to Cloudinary."""
    synced: List[Path] = []
    for f in files:
        f = Path(f)
        if not f.exists():
            continue
        try:
            rel = f.resolve().relative_to(bundle_root.resolve()).as_posix()
        except ValueError:
            rel = f.name
        backup_f = unit_backup_dir / rel
        backup_f.parent.mkdir(parents=True, exist_ok=True)
        if f.resolve() != backup_f.resolve():
            shutil.copy2(f, backup_f)
        cp.upload_file(unit_id, rel, backup_f)
        synced.append(backup_f)
    return synced


# ---------------------------------------------------------------------------
# 5. Unit Input Discovery (unit-level OR subject-level syllabus.pdf / pyqs.pdf)
# ---------------------------------------------------------------------------

def _read_text_or_pdf(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        parsed = extract_pdf_bytes(path.read_bytes(), filename=path.name)
        return parsed.full_text.strip()
    return path.read_text(encoding="utf-8", errors="replace").strip()


def resolve_unit_inputs(unit_dir: Path) -> Tuple[str, Path, str, str]:
    """
    Resolve (syllabus_text, material_pdf_path, pyq_text, pyq_source_name) from queue/<unit_id>/
    with subject-level fallback to queue/syllabus.pdf|txt and queue/pyqs.pdf.
    """
    queue_root = unit_dir.parent

    # Syllabus: unit syllabus.txt -> unit syllabus.pdf -> subject queue/syllabus.pdf -> queue/syllabus.txt
    syllabus_candidates = [
        unit_dir / "syllabus.txt",
        unit_dir / "syllabus.pdf",
        queue_root / "syllabus.pdf",
        queue_root / "syllabus.txt",
    ]
    syllabus_path = next((p for p in syllabus_candidates if p.exists()), None)
    if not syllabus_path:
        raise FileNotFoundError(
            f"Missing syllabus (checked {[str(p) for p in syllabus_candidates]})"
        )
    syllabus_text = _read_text_or_pdf(syllabus_path)
    if not syllabus_text:
        raise ValueError(f"Extracted syllabus text is empty from {syllabus_path}")

    material_path = unit_dir / "material.pdf"
    if not material_path.exists():
        raise FileNotFoundError(f"Missing required material.pdf in {unit_dir}")

    # PYQs: unit pyqs.pdf -> subject-level mixed queue/pyqs.pdf (filtered by syllabus_gate/pyq_vault)
    pyq_candidates = [unit_dir / "pyqs.pdf", queue_root / "pyqs.pdf"]
    pyq_path = next((p for p in pyq_candidates if p.exists()), None)
    pyq_text = ""
    pyq_name = ""
    if pyq_path:
        pyq_text = _read_text_or_pdf(pyq_path)
        pyq_name = str(pyq_path.relative_to(queue_root)) if queue_root in pyq_path.parents else pyq_path.name

    _log(f"Inputs — syllabus={syllabus_path.name} ({len(syllabus_text)} chars) | material={material_path.name} | pyqs={pyq_name or 'none'}")
    return syllabus_text, material_path, pyq_text, pyq_name


# ---------------------------------------------------------------------------
# 6. Sequential Per-Unit Runner (1 unit at a time, 1 asset at a time)
# ---------------------------------------------------------------------------

def run_unit_kaggle(
    unit_id: str,
    queue_root: Path,
    output_root: Path,
    secrets: Dict[str, str],
    cp: CloudinaryCheckpointer,
    locked_high_model: str = "gemini-helium",
    kokoro_voice: str = "bm_george",
    rate_pct: int = DEFAULT_RATE_PCT,
) -> Dict[str, Any]:
    unit_dir = queue_root / unit_id
    if not unit_dir.is_dir():
        raise FileNotFoundError(f"Queued unit directory not found: {unit_dir}")

    sem_def, subj_def, unit_def = parse_unit_dir_meta(unit_dir)
    semester = sanitize_semester(sem_def)
    subject_code = sanitize_code(subj_def)
    _, unit_tag = normalize_unit(unit_def)

    unit_backup_dir = output_root / unit_id
    unit_backup_dir.mkdir(parents=True, exist_ok=True)
    # Build staging root directly inside unit_backup_dir so relative paths stay clean
    bundle_root = unit_backup_dir
    work_base = output_root / "_staging"
    dirs = get_bundle_dirs(work_base, semester, subject_code, unit_tag)
    dirs["root"].mkdir(parents=True, exist_ok=True)
    # Sync helper targets unit_backup_dir
    for sub in ("videos", "pro", "plus", "_scripts"):
        (unit_backup_dir / sub).mkdir(parents=True, exist_ok=True)

    _log(f"================ UNIT: {unit_id} ({semester}/{subject_code}/{unit_tag}) ================")
    syllabus_text, material_path, pyq_text, pyq_name = resolve_unit_inputs(unit_dir)
    base_pdf = extract_pdf_bytes(material_path.read_bytes(), filename=material_path.name)
    _log(f"Loaded {material_path.name}: {base_pdf.page_count} pages, {base_pdf.word_count:,} words")

    gemini_key = secrets["GEMINI_API_KEY"]
    stats: Dict[str, Any] = {"unit_id": unit_id, "skipped": [], "built": [], "failed": []}

    # --- Step 0: unit_spine.json (HIGH quality) ---
    spine_backup = unit_backup_dir / "unit_spine.json"
    if _ensure_local_or_remote(cp, unit_id, unit_backup_dir, ["unit_spine.json"]):
        spine = UnitSpine.load(spine_backup)
        _log(f"[SKIP] unit_spine.json already exists ({spine.total_episodes} episodes).")
        stats["skipped"].append("unit_spine.json")
    else:
        spine = build_unit_spine(
            official_syllabus_text=syllabus_text,
            base_pdf_text=base_pdf.full_text,
            semester=semester,
            subject_code=subject_code,
            unit_tag=unit_tag,
            api_key=gemini_key,
            locked_high_model=locked_high_model,
            key_label="Kaggle",
            base_material_name=material_path.name,
            status_cb=_log,
        )
        spine.save(dirs["spine"])
        _sync_files_to_backup_and_cloud(cp, unit_id, dirs["root"], unit_backup_dir, [dirs["spine"]])
        stats["built"].append("unit_spine.json")

    load_or_init_manifest(
        bundle_root=dirs["root"],
        semester=semester,
        subject_code=subject_code,
        unit_value=unit_tag,
        unit_title=spine.unit_title,
        locked_high_model=spine.locked_high_model,
        total_episodes=spine.total_episodes,
        ai_synthesized_gaps=[g.model_dump() for g in spine.syllabus_gaps],
    )
    update_manifest_asset(dirs["root"], "unit_spine", [dirs["spine"]], spine.used_model, tier="CORE", model_tier="HIGH")

    # --- Asset #1: Progressive Blackboard Lecture Videos (1 episode at a time, Kokoro-ONNX) ---
    plan_items = spine_to_plan_items(spine)
    for s_ep, p_ep in zip(spine.episodes, plan_items):
        ep_rel = f"videos/EP{s_ep.ep_num:02d}.mp4"
        script_rel = f"_scripts/EP{s_ep.ep_num:02d}_script.json"
        if _ensure_local_or_remote(cp, unit_id, unit_backup_dir, [ep_rel]):
            _log(f"[SKIP] {ep_rel} already exists.")
            stats["skipped"].append(ep_rel)
            continue
        try:
            sliced = get_episode_sliced_text(base_pdf.full_text, s_ep, spine)
            _log(f"[#1 Lectures] Building {ep_rel} ({s_ep.ep_num}/{spine.total_episodes}): {s_ep.title}")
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
                api_key=gemini_key,
                model=spine.locked_high_model,
                unit_title=spine.unit_title,
                bundle_mode=True,
                key_label="Kaggle",
                use_strict_tier=True,
                gap_topics=s_ep.gap_topics,
                sliced_text_override=sliced,
                progress_cb=lambda pct, stg, dtl, epn=s_ep.ep_num: _log(f"  EP{epn:02d} [{int(pct*100):3d}%] {stg}: {dtl}"),
            )
            script_file = dirs["scripts"] / f"EP{s_ep.ep_num:02d}_script.json"
            to_sync = [summary.output_path] + ([script_file] if script_file.exists() else [])
            _sync_files_to_backup_and_cloud(cp, unit_id, dirs["root"], unit_backup_dir, to_sync)
            update_manifest_video(
                bundle_root=dirs["root"],
                ep_num=summary.ep_num,
                total_episodes=summary.total_episodes,
                title=summary.title,
                duration_sec=summary.duration_sec,
                size_mb=summary.size_mb,
                model_used=summary.used_model,
                video_path=summary.output_path,
                source=s_ep.source,
                isolation_warnings=summary.isolation_warnings,
            )
            stats["built"].append(ep_rel)
        except Exception as exc:
            _log(f"[ERROR] {ep_rel} failed: {exc}")
            traceback.print_exc()
            stats["failed"].append(f"{ep_rel}: {exc}")

    # Copy any previously resumed JSONs into dirs["root"] so dependent assets (#6 Model Sweep) find them
    for rel in ("pro/question_bank.json", "pro/pyq_vault.json"):
        src = unit_backup_dir / rel
        dst = dirs["root"] / rel
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # --- Assets #2–#9 (strictly 1 asset at a time with immediate checkpointing) ---
    asset_specs = [
        ("mastery_notes", ["pro/mastery_notes.pdf"], "PRO", "HIGH",
         lambda: bundle_assets.generate_mastery_notes(spine, base_pdf.full_text, dirs["pro"], gemini_key, "Kaggle", status_cb=_log)),
        ("quick_notes_3p", ["pro/quick_notes_3p.pdf"], "PRO", "MEDIUM",
         lambda: bundle_assets.generate_quick_notes_3p(spine, base_pdf.full_text, dirs["pro"], gemini_key, "Kaggle", status_cb=_log)),
        ("question_bank", ["pro/question_bank.json", "pro/question_bank.pdf"], "PRO", "MEDIUM",
         lambda: bundle_assets.generate_question_bank(spine, base_pdf.full_text, dirs["pro"], gemini_key, "Kaggle", status_cb=_log)),
        ("pyq_vault", ["pro/pyq_vault.json", "pro/pyq_vault.pdf"], "PRO", "HIGH",
         None if not pyq_text else (lambda: bundle_assets.generate_pyq_vault(spine, pyq_text, dirs["pro"], gemini_key, "Kaggle", status_cb=_log))),
        ("model_sweep", ["pro/model_sweep.json", "pro/model_sweep.pdf"], "PRO", "LOW",
         lambda: bundle_assets.generate_model_sweep(spine, dirs["pro"], gemini_key, "Kaggle", status_cb=_log)),
        ("short_notes", ["plus/short_notes.pdf"], "PLUS", "LOW",
         lambda: bundle_assets.generate_short_notes_plus(spine, base_pdf.full_text, dirs["plus"], gemini_key, "Kaggle", status_cb=_log)),
        ("formulas", ["plus/formulas.pdf"], "PLUS", "LOW",
         lambda: bundle_assets.generate_formulas_plus(spine, base_pdf.full_text, dirs["plus"], gemini_key, "Kaggle", status_cb=_log)),
        ("flashcards", ["plus/flashcards.json"], "PLUS", "LOW",
         lambda: bundle_assets.generate_flashcards_plus(spine, base_pdf.full_text, dirs["plus"], gemini_key, "Kaggle", status_cb=_log)),
    ]

    for key, rels, tier_badge, model_tier, fn in asset_specs:
        if fn is None:
            _log(f"[SKIP] {key}: no PYQ PDF found ({pyq_name or 'none'}).")
            update_manifest_asset(dirs["root"], key, [], "skipped (no pyqs.pdf)", status="skipped", tier=tier_badge, model_tier=model_tier)
            stats["skipped"].append(f"{key} (no pyqs)")
            continue
        if _ensure_local_or_remote(cp, unit_id, unit_backup_dir, rels):
            _log(f"[SKIP] {key} ({', '.join(rels)}) already exists.")
            # Ensure staging copy exists for downstream asset deps
            for r in rels:
                src, dst = unit_backup_dir / r, dirs["root"] / r
                if src.exists() and not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            stats["skipped"].append(key)
            continue
        try:
            _log(f"[ASSET] Generating {key} ({tier_badge} / {model_tier})...")
            files, used_model = fn()
            _sync_files_to_backup_and_cloud(cp, unit_id, dirs["root"], unit_backup_dir, files)
            update_manifest_asset(dirs["root"], key, files, used_model, tier=tier_badge, model_tier=model_tier)
            stats["built"].append(f"{key} ({used_model})")
        except Exception as exc:
            _log(f"[ERROR] Asset {key} failed: {exc}")
            traceback.print_exc()
            stats["failed"].append(f"{key}: {exc}")

    # Sync final manifest.json
    if dirs["manifest"].exists():
        _sync_files_to_backup_and_cloud(cp, unit_id, dirs["root"], unit_backup_dir, [dirs["manifest"]])
        stats["built"].append("manifest.json")

    _log(
        f"UNIT SUMMARY [{unit_id}] — built={len(stats['built'])}, "
        f"skipped={len(stats['skipped'])}, failed={len(stats['failed'])}"
    )
    return stats


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KTR CORΞBOOK Kaggle GPU Sequential Batch Runner")
    p.add_argument(
        "--units",
        nargs="+",
        required=True,
        help="Target unit folder names inside queue/, e.g. --units SEM2-bio_U1 SEM2-bio_U2",
    )
    p.add_argument("--queue-dir", default="queue", help="Path to queue/ directory (default: queue)")
    p.add_argument("--output-dir", default=str(DEFAULT_KAGGLE_OUTPUT_DIR), help="Backup output root (default: /kaggle/working/output)")
    p.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="Kokoro model dir (default: /kaggle/working/models)")
    p.add_argument("--high-model", default="gemini-helium", choices=HIGH_TIER_CHOICES, help="Primary high-quality Gemini model")
    p.add_argument("--kokoro-voice", default="bm_george", help="Kokoro-ONNX voice (e.g., bm_george, am_michael, af_heart, bf_emma)")
    p.add_argument("--rate", type=int, default=DEFAULT_RATE_PCT, help="Speech rate percent (default: +15)")
    p.add_argument("--llm-pause", type=float, default=DEFAULT_LLM_PAUSE_SEC, help="Strict pause in seconds between LLM calls (default: 7.0)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    secrets = load_secrets()

    ff_ok, _, _, ff_msg = check_ffmpeg()
    if not ff_ok:
        raise RuntimeError(ff_msg)
    wp_ok, wp_msg = check_weasyprint()
    _log(f"WeasyPrint check: {'OK' if wp_ok else 'WARNING'} — {wp_msg.splitlines()[0]}")

    install_kokoro_tts(Path(args.models_dir), default_kokoro_voice=args.kokoro_voice)
    install_kaggle_llm_router(
        gemini_api_key=secrets["GEMINI_API_KEY"],
        groq_api_key=secrets["GROQ_API_KEY"],
        locked_high_model=args.high_model,
        pause_sec=args.llm_pause,
    )
    cp = CloudinaryCheckpointer(
        cloud_name=secrets["CLOUDINARY_CLOUD_NAME"],
        api_key=secrets["CLOUDINARY_API_KEY"],
        api_secret=secrets["CLOUDINARY_API_SECRET"],
    )

    queue_root = Path(args.queue_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    all_stats: List[Dict[str, Any]] = []
    any_fatal = False
    for unit_id in args.units:
        try:
            st = run_unit_kaggle(
                unit_id=unit_id.strip(),
                queue_root=queue_root,
                output_root=output_root,
                secrets=secrets,
                cp=cp,
                locked_high_model=args.high_model,
                kokoro_voice=args.kokoro_voice,
                rate_pct=args.rate,
            )
            all_stats.append(st)
            if st["failed"]:
                any_fatal = True
        except Exception as exc:
            _log(f"[FATAL UNIT ERROR] {unit_id}: {exc}")
            traceback.print_exc()
            all_stats.append({"unit_id": unit_id, "built": [], "skipped": [], "failed": [str(exc)]})
            any_fatal = True

    _log("==================== FINAL BATCH SUMMARY ====================")
    for st in all_stats:
        _log(
            f"  {st['unit_id']}: built={len(st['built'])}, "
            f"skipped={len(st['skipped'])}, failed={len(st['failed'])}"
        )
        for err in st["failed"]:
            _log(f"    FAIL -> {err}")

    return 1 if any_fatal else 0


if __name__ == "__main__":
    sys.exit(main())
