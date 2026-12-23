"""End-to-end single-episode progressive blackboard pipeline orchestrator."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from .config import CHEAT_SHEET_HOLD_SEC, get_episode_output_path, normalize_unit
from .llm_planner import EpisodePlanItem, EpisodeScript, generate_episode_script
from .slide_renderer import render_board_beat_png
from .tts_engine import synthesize_slide_audio
from .video_builder import BeatRenderItem, BuildResult, build_episode_mp4

STAGES = [
    "Scripting JSON",
    "Voiceover (edge-tts)",
    "Rendering Slides",
    "FFmpeg <8MB Compress",
    "Done",
]

ProgressCallback = Optional[Callable[[float, str, str], None]]


@dataclass
class EpisodeRunSummary:
    ep_num: int
    total_episodes: int
    title: str
    output_path: Path
    duration_sec: float
    size_mb: float
    target_video_kbps: int
    board_count: int
    beat_count: int
    word_count: int
    used_model: str
    isolation_warnings: List[str]
    script: EpisodeScript


def run_episode_pipeline(
    pdf_text: str,
    semester: str,
    subject_code: str,
    unit_value: str | int,
    episode_plan: EpisodePlanItem,
    all_episodes: List[EpisodePlanItem],
    output_base_dir: str | Path,
    voice: str,
    rate_pct: int,
    api_key: str,
    model: str,
    unit_title: str = "",
    bundle_mode: bool = False,
    key_label: str = "Key 1",
    use_strict_tier: bool = False,
    gap_topics: Optional[List[str]] = None,
    sliced_text_override: Optional[str] = None,
    pyq_context_text: str = "",
    pre_script: Optional[EpisodeScript] = None,
    progress_cb: ProgressCallback = None,
) -> EpisodeRunSummary:
    """Run one strictly isolated, high-retention progressive blackboard episode end-to-end."""
    _, unit_tag = normalize_unit(unit_value)
    ep_num = int(episode_plan.ep_num)
    total_episodes = max(1, len(all_episodes))
    output_mp4 = get_episode_output_path(
        output_base_dir, subject_code, unit_tag, ep_num, semester=semester, bundle_mode=bundle_mode
    )
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    # In bundle mode save script JSONs in bundle/_scripts/ instead of videos/_scripts/
    script_cache = (output_mp4.parent.parent / "_scripts") if bundle_mode else (output_mp4.parent / "_scripts")

    def _emit(pct: float, stage: str, detail: str = "") -> None:
        if progress_cb:
            progress_cb(max(0.0, min(1.0, pct)), stage, detail)

    temp_dir = Path(tempfile.mkdtemp(prefix=f"ktr_ep{ep_num:02d}_"))
    try:
        # 1. Scripting JSON (assigned page slice ONLY + FORBIDDEN_TOPICS + MODEL_PRIORITY fallback)
        if pre_script is not None:
            script = pre_script
            _emit(
                0.18,
                "Scripting JSON",
                f"Loaded pre-built script ({len(script.boards)} boards, {script.total_beats} beats, {script.total_words} words).",
            )
        else:
            _emit(0.04, "Scripting JSON", f"Generating EP {ep_num:02d}/{total_episodes} (isolated page slice)...")
            script = generate_episode_script(
                pdf_text=pdf_text,
                semester=semester,
                subject_code=subject_code,
                unit_tag=unit_tag,
                episode=episode_plan,
                all_episodes=all_episodes,
                api_key=api_key,
                model=model,
                unit_title=unit_title,
                key_label=key_label,
                use_strict_tier=use_strict_tier,
                gap_topics=gap_topics,
                sliced_text_override=sliced_text_override,
                pyq_context_text=pyq_context_text,
                status_cb=lambda msg: _emit(0.10, "Scripting JSON", msg),
            )
            _emit(
                0.20,
                "Scripting JSON",
                f"Ready via {script.used_model}: {len(script.boards)} boards, {script.total_beats} beats, {script.total_words} words.",
            )

        total_boards = max(1, len(script.boards))
        total_beats = max(1, script.total_beats)
        used_model = script.used_model or ("pre_script" if pre_script is not None else model)
        if not script.used_model:
            script.used_model = used_model

        # Save JSON script snapshot (includes used_model, models_used, isolation_warnings)
        script_cache.mkdir(parents=True, exist_ok=True)
        (script_cache / f"EP{ep_num:02d}_script.json").write_text(
            script.model_dump_json(indent=2), encoding="utf-8"
        )

        # 2. Voiceover (edge-tts) — per beat for exact reveal sync
        mp3_paths: List[Path] = []
        beat_refs = []
        g_idx = 0
        for b_idx, board in enumerate(script.boards, start=1):
            for local_idx, beat in enumerate(board.beats):
                g_idx += 1
                frac = 0.20 + 0.30 * (g_idx - 1) / total_beats
                _emit(frac, "Voiceover (edge-tts)", f"Beat {g_idx}/{total_beats} (Board {b_idx}/{total_boards})...")
                mp3_path = temp_dir / f"ep{ep_num:02d}_b{b_idx:02d}_t{local_idx+1:02d}.mp3"
                synthesize_slide_audio(
                    raw_narration=beat.narration,
                    out_mp3_path=mp3_path,
                    voice=voice,
                    rate_pct=rate_pct,
                    status_cb=lambda msg, f=frac: _emit(f, "Voiceover (edge-tts)", msg),
                )
                mp3_paths.append(mp3_path)
                beat_refs.append((b_idx, board, local_idx, beat, g_idx))
        _emit(0.50, "Voiceover (edge-tts)", f"All {total_beats} beat voiceover clips generated.")

        # 3. Progressive Blackboard Frame Rendering (spotlight dimming + board-complete 100% + Cheat Sheet)
        beat_items: List[BeatRenderItem] = []
        for idx, ((b_idx, board, local_idx, beat, g_idx), mp3_path) in enumerate(zip(beat_refs, mp3_paths)):
            frac = 0.50 + 0.24 * idx / total_beats
            _emit(frac, "Rendering Slides", f"Board {b_idx}/{total_boards} · Beat {g_idx}/{total_beats}...")
            is_cheat = bool(getattr(board, "is_cheat_sheet", False) or getattr(board, "cheat_sheet", None))
            is_last_beat_of_board = (local_idx == len(board.beats) - 1)

            png_bright = temp_dir / f"ep{ep_num:02d}_g{g_idx:03d}_a.png"
            render_board_beat_png(
                board=board,
                beat_idx=local_idx,
                out_png_path=png_bright,
                ep_num=ep_num,
                board_idx=b_idx,
                total_boards=total_boards,
                global_beat_idx=g_idx,
                total_beats=total_beats,
                semester=semester,
                subject_code=subject_code,
                unit_tag=unit_tag,
                total_episodes=total_episodes,
                pulse_soft=False,
                board_complete=False,
            )

            png_soft: Optional[Path] = None
            complete_img: Optional[Path] = None
            complete_hold_sec = 0.0
            min_dur = CHEAT_SHEET_HOLD_SEC if is_cheat else 0.0

            if not is_cheat:
                png_soft = temp_dir / f"ep{ep_num:02d}_g{g_idx:03d}_b.png"
                render_board_beat_png(
                    board=board,
                    beat_idx=local_idx,
                    out_png_path=png_soft,
                    ep_num=ep_num,
                    board_idx=b_idx,
                    total_boards=total_boards,
                    global_beat_idx=g_idx,
                    total_beats=total_beats,
                    semester=semester,
                    subject_code=subject_code,
                    unit_tag=unit_tag,
                    total_episodes=total_episodes,
                    pulse_soft=True,
                    board_complete=False,
                )
                # Bring ALL beats on the board back to 100% brightness when the board finishes
                if is_last_beat_of_board and len(board.beats) >= 2:
                    complete_img = temp_dir / f"ep{ep_num:02d}_g{g_idx:03d}_full.png"
                    render_board_beat_png(
                        board=board,
                        beat_idx=local_idx,
                        out_png_path=complete_img,
                        ep_num=ep_num,
                        board_idx=b_idx,
                        total_boards=total_boards,
                        global_beat_idx=g_idx,
                        total_beats=total_beats,
                        semester=semester,
                        subject_code=subject_code,
                        unit_tag=unit_tag,
                        total_episodes=total_episodes,
                        pulse_soft=False,
                        board_complete=True,
                    )
                    complete_hold_sec = 0.65

            beat_items.append(
                BeatRenderItem(
                    img_bright=png_bright,
                    img_soft=png_soft,
                    mp3_path=mp3_path,
                    extra_pause_sec=float(getattr(beat, "pause_after_sec", 0.0) or 0.0),
                    min_duration_sec=min_dur,
                    complete_img=complete_img,
                    complete_hold_sec=complete_hold_sec,
                )
            )
        _emit(0.74, "Rendering Slides", f"Rendered {total_beats} progressive beats ({total_boards} boards).")

        # 4. Two-pass FFmpeg compression (preset fast, <8 MB)
        _emit(0.76, "FFmpeg <8MB Compress", "Starting two-pass x264 compression (preset fast)...")
        build_res: BuildResult = build_episode_mp4(
            beat_items=beat_items,
            output_mp4=output_mp4,
            cleanup_inputs=True,
            status_cb=lambda msg: _emit(0.86, "FFmpeg <8MB Compress", msg),
        )

        _emit(
            1.0,
            "Done",
            f"EP {ep_num:02d} done via {used_model} — saved {output_mp4.name} "
            f"({build_res.size_mb:.2f} MB, {build_res.duration_sec/60:.2f} min, "
            f"{total_beats} beats, {script.total_words} words)",
        )
        return EpisodeRunSummary(
            ep_num=ep_num,
            total_episodes=total_episodes,
            title=script.title,
            output_path=build_res.output_path,
            duration_sec=build_res.duration_sec,
            size_mb=build_res.size_mb,
            target_video_kbps=build_res.target_video_kbps,
            board_count=total_boards,
            beat_count=total_beats,
            word_count=script.total_words,
            used_model=used_model,
            isolation_warnings=list(script.isolation_warnings or []),
            script=script,
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
