"""Crisp Indian-English voiceover generation using edge-tts + pronunciation guard."""

from __future__ import annotations

import asyncio
import random
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

try:
    import edge_tts  # type: ignore
except ImportError:
    edge_tts = None  # optional when Kokoro-ONNX is used (e.g., Kaggle)

from .config import check_ffmpeg, fix_tts_pronunciation, format_rate_str

# Exponential backoff schedule (seconds) + random jitter across retries
TTS_RETRY_DELAYS_SEC = (3.0, 6.0, 12.0, 20.0, 30.0, 45.0)
TTS_PACING_MIN_SEC = 0.4
TTS_PACING_MAX_SEC = 0.8

_MALE_VOICE_FALLBACKS = [
    "en-IN-PrabhatNeural",
    "en-GB-RyanNeural",
    "en-US-GuyNeural",
    "en-US-AndrewNeural",
]
_FEMALE_VOICE_FALLBACKS = [
    "en-IN-NeerjaNeural",
    "en-US-AriaNeural",
    "en-US-JennyNeural",
    "en-GB-SoniaNeural",
]
_KNOWN_FEMALE_HINTS = ("neerja", "aria", "jenny", "sonia", "libby", "ava", "emma", "michelle", "natasha")
_CONN_ERR_TOKENS = (
    "1006",
    "closed the connection",
    "connection",
    "noaudio",
    "no audio",
    "websocket",
    "timeout",
    "timed out",
    "reset",
    "eof",
    "server disconnected",
    "503",
    "429",
)

_pacing_lock = threading.Lock()
_last_tts_call_ts: float = 0.0


def _is_connection_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__} {exc}".lower()
    return any(tok in msg for tok in _CONN_ERR_TOKENS)


def _build_voice_chain(primary_voice: str) -> List[str]:
    """Build a deduplicated gender/locale-matched voice chain starting with primary_voice."""
    prim = (primary_voice or "en-IN-PrabhatNeural").strip()
    is_female = any(hint in prim.lower() for hint in _KNOWN_FEMALE_HINTS)
    pool = _FEMALE_VOICE_FALLBACKS if is_female else _MALE_VOICE_FALLBACKS
    chain = [prim]
    for v in pool:
        if v not in chain:
            chain.append(v)
    return chain


def _pace_between_beats(sleep_fn: Callable[[float], None]) -> None:
    """Insert a gentle 0.4s–0.8s spacing delay between consecutive edge-tts requests."""
    global _last_tts_call_ts
    with _pacing_lock:
        now = time.monotonic()
        if _last_tts_call_ts > 0.0:
            target_gap = random.uniform(TTS_PACING_MIN_SEC, TTS_PACING_MAX_SEC)
            elapsed = now - _last_tts_call_ts
            if elapsed < target_gap:
                sleep_fn(target_gap - elapsed)
        _last_tts_call_ts = time.monotonic()


def probe_media_duration(file_path: Path, ffprobe_path: Optional[str] = None) -> float:
    """Return exact media duration in seconds via ffprobe."""
    if not ffprobe_path:
        ok, _, ffprobe_path, msg = check_ffmpeg()
        if not ok or not ffprobe_path:
            raise RuntimeError(msg)

    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {file_path}: {proc.stderr.strip()}")
    val = proc.stdout.strip()
    if not val or val.upper() == "N/A":
        raise RuntimeError(f"ffprobe returned invalid duration for {file_path}")
    return max(0.2, float(val))


async def _save_edge_tts_async(text: str, out_path: Path, voice: str, rate_str: str) -> None:
    if edge_tts is None:
        raise RuntimeError(
            "edge-tts is not installed. Install it (`pip install edge-tts`) or use Kokoro-ONNX via kaggle_batch.py."
        )
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
    await communicate.save(str(out_path))


def _run_coro_fresh_loop(coro) -> None:
    """Run an async coroutine safely inside Streamlit threads or CLI."""
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(coro)
    finally:
        try:
            loop.close()
        finally:
            asyncio.set_event_loop(None)


def synthesize_slide_audio(
    raw_narration: str,
    out_mp3_path: Path,
    voice: str = "en-IN-PrabhatNeural",
    rate_pct: int = 18,
    max_retries: int = 6,
    status_cb: Optional[Callable[[str], None]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> float:
    """
    Generate crisp edge-tts MP3 for one slide/beat and return its duration in seconds.

    Applies pronunciation fix ONLY to audio text (e.g., 'KTR' -> 'K T R',
    'CORΞBOOK' -> 'Corebook') without modifying on-screen text.
    Hardened against edge-tts rate limiting / WebSocket close code 1006:
    - Pacing delay (0.4s–0.8s) between consecutive beat calls
    - Up to 6 retries with exponential backoff + jitter (3s, 6s, 12s, 20s, 30s, 45s)
    - Gender/locale-matched fallback voice rotation after repeated connection errors
    """
    out_mp3_path = Path(out_mp3_path)
    out_mp3_path.parent.mkdir(parents=True, exist_ok=True)

    clean_text = fix_tts_pronunciation(raw_narration)
    if not clean_text or not re.search(r"[A-Za-z0-9]", clean_text):
        clean_text = "Let us review this step carefully."

    rate_str = format_rate_str(rate_pct)
    voice_chain = _build_voice_chain(voice)
    voice_idx = 0
    conn_failures = 0
    last_exc: Optional[Exception] = None

    for attempt in range(max_retries):
        cur_voice = voice_chain[voice_idx % len(voice_chain)]
        _pace_between_beats(sleep_fn)
        try:
            _run_coro_fresh_loop(_save_edge_tts_async(clean_text, out_mp3_path, cur_voice, rate_str))
            if out_mp3_path.exists() and out_mp3_path.stat().st_size > 200:
                if cur_voice != voice:
                    msg = f"[TTS FALLBACK] Beat audio synthesized via fallback voice {cur_voice} (primary: {voice})"
                    print(msg, flush=True)
                    if status_cb:
                        status_cb(msg)
                return probe_media_duration(out_mp3_path)
            raise RuntimeError("edge-tts produced an empty MP3 file.")
        except Exception as exc:
            last_exc = exc
            if out_mp3_path.exists():
                try:
                    out_mp3_path.unlink()
                except OSError:
                    pass
            if _is_connection_error(exc):
                conn_failures += 1
            if attempt + 1 >= max_retries:
                break

            base_wait = TTS_RETRY_DELAYS_SEC[min(attempt, len(TTS_RETRY_DELAYS_SEC) - 1)]
            wait = base_wait + random.uniform(0.4, 1.8)

            # After 2 failures (especially 1006/connection errors), rotate to next similar voice
            rotated = False
            if (conn_failures >= 2 or attempt >= 2) and len(voice_chain) > 1:
                voice_idx = (voice_idx + 1) % len(voice_chain)
                rotated = True

            next_voice = voice_chain[voice_idx % len(voice_chain)]
            short_err = str(exc).splitlines()[0][:120]
            if rotated:
                msg = (
                    f"edge-tts hiccup ({cur_voice}: {short_err}) — retrying in {wait:.1f}s "
                    f"({attempt + 1}/{max_retries}) -> switching voice to {next_voice}"
                )
            else:
                msg = (
                    f"edge-tts hiccup ({cur_voice}: {short_err}) — retrying in {wait:.1f}s "
                    f"({attempt + 1}/{max_retries})"
                )
            print(f"[TTS RETRY] {msg}", flush=True)
            if status_cb:
                status_cb(msg)
            sleep_fn(wait)

    raise RuntimeError(f"edge-tts failed after {max_retries} attempts (voices tried: {voice_chain}): {last_exc}")
