"""Two-pass FFmpeg video assembly: preset fast, <8 MB, Pause & Predict silence, Cheat Sheet hold."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

from .config import (
    AUDIO_BITRATE_KBPS,
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE,
    MAX_SIZE_MB,
    PULSE_HALF_PERIOD_SEC,
    SLIDE_TAIL_PAUSE_SEC,
    TARGET_SIZE_MB,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    check_ffmpeg,
    compute_target_video_kbps,
)
from .tts_engine import probe_media_duration

StatusCallback = Optional[Callable[[str], None]]


@dataclass
class BeatRenderItem:
    img_bright: Path
    img_soft: Optional[Path]
    mp3_path: Path
    extra_pause_sec: float = 0.0        # e.g., 2.0s silent Pause & Predict hold
    min_duration_sec: float = 0.0       # e.g., 10.0s Final Cheat Sheet screenshot hold
    complete_img: Optional[Path] = None # 100% brightness board-complete hold frame
    complete_hold_sec: float = 0.0      # brief un-dimmed hold when a board finishes


@dataclass
class BuildResult:
    output_path: Path
    duration_sec: float
    size_bytes: int
    size_mb: float
    target_video_kbps: int
    beat_count: int


def _concat_escape(path: Path) -> str:
    p = str(path.resolve()).replace("\\", "/")
    return p.replace("'", "'\\''")


def _cleanup_passlogs(passlog_prefix: Path) -> None:
    for pat in (f"{passlog_prefix}*", "ffmpeg2pass-0.log*"):
        for match in glob.glob(pat):
            try:
                Path(match).unlink(missing_ok=True)
            except OSError:
                pass


def _run_ffmpeg(cmd: List[str], step_label: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").splitlines()[-22:])
        raise RuntimeError(f"FFmpeg {step_label} failed (code {proc.returncode}):\n{tail}")


def _build_padded_wav(
    ffmpeg_path: str,
    ffprobe_path: str,
    slide_mp3: Path,
    out_wav: Path,
    tail_pause_sec: float,
    min_duration_sec: float = 0.0,
) -> float:
    raw_dur = probe_media_duration(slide_mp3, ffprobe_path=ffprobe_path)
    total_pad = max(0.0, tail_pause_sec)
    if min_duration_sec > 0 and (raw_dur + total_pad) < min_duration_sec:
        total_pad = min_duration_sec - raw_dur
    af_filters = [f"apad=pad_dur={total_pad:.3f}"] if total_pad > 0 else []
    cmd = [ffmpeg_path, "-y", "-i", str(slide_mp3)]
    if af_filters:
        cmd += ["-af", ",".join(af_filters)]
    cmd += [
        "-ac", str(AUDIO_CHANNELS),
        "-ar", str(AUDIO_SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    _run_ffmpeg(cmd, f"audio prep ({slide_mp3.name})")
    return probe_media_duration(out_wav, ffprobe_path=ffprobe_path)


def _expand_pulsing_frames(
    img_bright: Path,
    img_soft: Optional[Path],
    duration_sec: float,
    complete_img: Optional[Path] = None,
    complete_hold_sec: float = 0.0,
    half_period: float = PULSE_HALF_PERIOD_SEC,
) -> List[Tuple[Path, float]]:
    entries: List[Tuple[Path, float]] = []
    hold = min(max(0.0, complete_hold_sec), max(0.0, duration_sec - 0.5)) if complete_img else 0.0
    active_dur = duration_sec - hold

    if img_soft is None or active_dur < half_period * 1.5:
        entries.append((img_bright, active_dur))
    else:
        remaining = active_dur
        use_bright = True
        while remaining > 0.05:
            step = min(remaining, half_period)
            entries.append((img_bright if use_bright else img_soft, step))
            remaining -= step
            use_bright = not use_bright

    if complete_img is not None and hold > 0.05:
        entries.append((complete_img, hold))
    return entries


def _encode_two_pass(
    ffmpeg_path: str,
    frames_txt: Path,
    audio_wav: Path,
    output_mp4: Path,
    passlog_prefix: Path,
    target_kbps: int,
    duration_sec: float,
    status_cb: StatusCallback = None,
) -> None:
    null_sink = "NUL" if os.name == "nt" else "/dev/null"
    vf = f"scale=-2:{VIDEO_HEIGHT},fps={VIDEO_FPS}"
    maxrate_kbps = max(200, target_kbps * 5)
    bufsize_kbps = max(400, target_kbps * 8)

    if status_cb:
        status_cb(f"FFmpeg pass 1/2 preset fast (target video {target_kbps} kbps, audio {AUDIO_BITRATE_KBPS}k)...")

    pass1_cmd = [
        ffmpeg_path, "-y",
        "-f", "concat", "-safe", "0", "-i", str(frames_txt),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-tune", "stillimage", "-pix_fmt", "yuv420p",
        "-b:v", f"{target_kbps}k", "-maxrate", f"{maxrate_kbps}k", "-bufsize", f"{bufsize_kbps}k",
        "-pass", "1", "-passlogfile", str(passlog_prefix),
        "-t", f"{duration_sec:.3f}",
        "-an", "-f", "null", null_sink,
    ]
    _run_ffmpeg(pass1_cmd, "pass 1")

    if status_cb:
        status_cb("FFmpeg pass 2/2 preset fast (64k AAC mono + faststart)...")

    pass2_cmd = [
        ffmpeg_path, "-y",
        "-f", "concat", "-safe", "0", "-i", str(frames_txt),
        "-i", str(audio_wav),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-tune", "stillimage", "-pix_fmt", "yuv420p",
        "-b:v", f"{target_kbps}k", "-maxrate", f"{maxrate_kbps}k", "-bufsize", f"{bufsize_kbps}k",
        "-pass", "2", "-passlogfile", str(passlog_prefix),
        "-c:a", "aac", "-ac", str(AUDIO_CHANNELS), "-b:a", f"{AUDIO_BITRATE_KBPS}k", "-ar", str(AUDIO_SAMPLE_RATE),
        "-t", f"{duration_sec:.3f}",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    _run_ffmpeg(pass2_cmd, "pass 2")


def _normalize_items(
    beat_items: Sequence[Union[BeatRenderItem, Tuple[Path, Optional[Path], Path]]]
) -> List[BeatRenderItem]:
    out: List[BeatRenderItem] = []
    for item in beat_items:
        if isinstance(item, BeatRenderItem):
            out.append(item)
        else:
            b, s, m = item
            out.append(BeatRenderItem(img_bright=b, img_soft=s, mp3_path=m))
    return out


def build_episode_mp4(
    beat_items: Sequence[Union[BeatRenderItem, Tuple[Path, Optional[Path], Path]]],
    output_mp4: Path,
    tail_pause_sec: float = SLIDE_TAIL_PAUSE_SEC,
    target_mb: float = TARGET_SIZE_MB,
    cleanup_inputs: bool = True,
    status_cb: StatusCallback = None,
) -> BuildResult:
    ok, ffmpeg_path, ffprobe_path, msg = check_ffmpeg()
    if not ok or not ffmpeg_path or not ffprobe_path:
        raise RuntimeError(msg)

    items = _normalize_items(beat_items)
    if not items:
        raise ValueError("No beat frame/audio items provided.")

    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    work_dir = Path(tempfile.mkdtemp(prefix="ktr_vid_"))
    passlog_prefix = work_dir / "ffmpeg2pass-0.log"
    tmp_out = work_dir / "episode_final.mp4"

    try:
        wav_files: List[Path] = []
        durations: List[float] = []
        for idx, it in enumerate(items, start=1):
            wav_path = work_dir / f"beat_{idx:03d}.wav"
            beat_tail = tail_pause_sec + max(0.0, it.extra_pause_sec) + max(0.0, it.complete_hold_sec)
            dur = _build_padded_wav(
                ffmpeg_path,
                ffprobe_path,
                it.mp3_path,
                wav_path,
                tail_pause_sec=beat_tail,
                min_duration_sec=it.min_duration_sec,
            )
            wav_files.append(wav_path)
            durations.append(dur)

        audio_txt = work_dir / "audio_concat.txt"
        audio_txt.write_text("\n".join(f"file '{_concat_escape(w)}'" for w in wav_files) + "\n", encoding="utf-8")
        full_wav = work_dir / "full_audio.wav"
        _run_ffmpeg(
            [ffmpeg_path, "-y", "-f", "concat", "-safe", "0", "-i", str(audio_txt), "-c", "copy", str(full_wav)],
            "audio concat",
        )
        total_duration = probe_media_duration(full_wav, ffprobe_path=ffprobe_path)

        frames_txt = work_dir / "frames_concat.txt"
        lines: List[str] = []
        last_img: Optional[Path] = None
        for it, dur in zip(items, durations):
            for img_p, seg_dur in _expand_pulsing_frames(
                it.img_bright,
                it.img_soft,
                dur,
                complete_img=it.complete_img,
                complete_hold_sec=it.complete_hold_sec,
            ):
                lines.append(f"file '{_concat_escape(img_p)}'")
                lines.append(f"duration {seg_dur:.4f}")
                last_img = img_p
        if last_img is not None:
            lines.append(f"file '{_concat_escape(last_img)}'")
        frames_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        target_kbps = compute_target_video_kbps(total_duration, target_mb=target_mb)
        _encode_two_pass(
            ffmpeg_path=ffmpeg_path,
            frames_txt=frames_txt,
            audio_wav=full_wav,
            output_mp4=tmp_out,
            passlog_prefix=passlog_prefix,
            target_kbps=target_kbps,
            duration_sec=total_duration,
            status_cb=status_cb,
        )

        size_bytes = tmp_out.stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        if size_mb > MAX_SIZE_MB:
            adjusted_kbps = max(25, int(target_kbps * (target_mb / size_mb) * 0.88))
            if status_cb:
                status_cb(f"Output {size_mb:.2f} MB exceeded {MAX_SIZE_MB:.1f} MB — tightening to {adjusted_kbps} kbps...")
            _cleanup_passlogs(passlog_prefix)
            _encode_two_pass(
                ffmpeg_path=ffmpeg_path,
                frames_txt=frames_txt,
                audio_wav=full_wav,
                output_mp4=tmp_out,
                passlog_prefix=passlog_prefix,
                target_kbps=adjusted_kbps,
                duration_sec=total_duration,
                status_cb=status_cb,
            )
            target_kbps = adjusted_kbps
            size_bytes = tmp_out.stat().st_size
            size_mb = size_bytes / (1024 * 1024)

        shutil.move(str(tmp_out), str(output_mp4))
        return BuildResult(
            output_path=output_mp4,
            duration_sec=total_duration,
            size_bytes=size_bytes,
            size_mb=size_mb,
            target_video_kbps=target_kbps,
            beat_count=len(items),
        )
    finally:
        _cleanup_passlogs(passlog_prefix)
        shutil.rmtree(work_dir, ignore_errors=True)
        if cleanup_inputs:
            seen = set()
            for it in items:
                for p in (it.img_bright, it.img_soft, it.complete_img, it.mp3_path):
                    if p is not None and p not in seen:
                        seen.add(p)
                        try:
                            Path(p).unlink(missing_ok=True)
                        except OSError:
                            pass
