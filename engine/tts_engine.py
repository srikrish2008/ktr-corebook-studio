"""Crisp Indian-English voiceover generation using edge-tts + pronunciation guard."""

from __future__ import annotations

import asyncio
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

import edge_tts

from .config import check_ffmpeg, fix_tts_pronunciation, format_rate_str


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
    max_retries: int = 3,
    status_cb: Optional[Callable[[str], None]] = None,
) -> float:
    """
    Generate crisp edge-tts MP3 for one slide and return its duration in seconds.

    Applies pronunciation fix ONLY to audio text (e.g., 'KTR' -> 'K T R',
    'CORΞBOOK' -> 'Corebook') without modifying on-screen text.
    """
    out_mp3_path = Path(out_mp3_path)
    out_mp3_path.parent.mkdir(parents=True, exist_ok=True)

    clean_text = fix_tts_pronunciation(raw_narration)
    if not clean_text or not re.search(r"[A-Za-z0-9]", clean_text):
        clean_text = "Let us review this step carefully."

    rate_str = format_rate_str(rate_pct)
    last_exc: Optional[Exception] = None

    for attempt in range(max_retries):
        try:
            _run_coro_fresh_loop(_save_edge_tts_async(clean_text, out_mp3_path, voice, rate_str))
            if out_mp3_path.exists() and out_mp3_path.stat().st_size > 200:
                return probe_media_duration(out_mp3_path)
            raise RuntimeError("edge-tts produced an empty MP3 file.")
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_retries:
                break
            wait = 2.0 * (attempt + 1)
            if status_cb:
                status_cb(f"edge-tts hiccup — retrying in {wait:.0f}s ({attempt + 1}/{max_retries})...")
            time.sleep(wait)

    raise RuntimeError(f"edge-tts failed after {max_retries} attempts: {last_exc}")
