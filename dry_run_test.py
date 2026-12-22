"""End-to-end 1-episode progressive blackboard dry-run test (no Gemini key required)."""

from __future__ import annotations

import glob
import json
import subprocess
from pathlib import Path

from engine.config import (
    DEFAULT_RATE_PCT,
    DEFAULT_VOICE,
    check_ffmpeg,
    compute_target_video_kbps,
    fix_math_spelling,
    fix_tts_pronunciation,
)
from engine.llm_planner import (
    BoardBeat,
    BoardScreen,
    ComparisonRow,
    DiagramBlock,
    DiagramSegment,
    EpisodePlanItem,
    EpisodeScript,
    call_with_exponential_backoff,
    sanitize_episode_script,
)
from engine.pipeline import run_episode_pipeline


def _test_guards() -> None:
    raw = "Welcome to KTR CORΞBOOK. Look at the 5′ cap and Schwartz's theorem."
    tts = fix_tts_pronunciation(raw)
    assert "K T R" in tts and "Corebook" in tts and "Ξ" not in tts
    assert "5 prime" in tts and "Schwarz's theorem" in tts
    assert "KTR CORΞBOOK" in fix_math_spelling("KTR CORΞBOOK")

    attempts = {"n": 0}
    waits = []

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: retry in 2.5s")
        return '{"ok": true}'

    res = call_with_exponential_backoff(flaky, max_retries=4, sleep_fn=lambda s: waits.append(s))
    assert res == '{"ok": true}' and attempts["n"] == 3 and len(waits) == 2

    kbps = compute_target_video_kbps(600.0)
    assert kbps == max(25, int((7.5 * 8192 / 600.0) - 64))
    print("[PASS] All guards passed.")


def _sample_script() -> EpisodeScript:
    return sanitize_episode_script(
        EpisodeScript(
            ep_num=1,
            episode_label="VIDEO 1 OF 9",
            title="Transcription & Pre-mRNA Splicing",
            subtitle="Progressive blackboard sample",
            boards=[
                BoardScreen(
                    board_num=1,
                    section_tag="RNA SPLICING",
                    title="Pre-mRNA Processing & Splicing",
                    diagram=DiagramBlock(
                        diagram_type="sequence_bar",
                        title="Pre-mRNA Primary Transcript",
                        segments=[
                            DiagramSegment(label="5′ Cap", sublabel="mod-G", color="cyan", is_end_mod=True),
                            DiagramSegment(label="Exon 1", sublabel="keep", color="green"),
                            DiagramSegment(label="Intron 1", sublabel="cut", color="red", is_cutout=True),
                            DiagramSegment(label="Exon 2", sublabel="keep", color="green"),
                            DiagramSegment(label="Poly-A", sublabel="tail", color="amber", is_end_mod=True),
                        ],
                        cutout_note="Spliceosome removes Intron 1",
                        result_label="Mature mRNA (joined exons)",
                    ),
                    beats=[
                        BoardBeat(beat_num=1, kind="line", text="Start with raw **pre-mRNA**: exons and introns.", accent="white", diagram_stage=1, narration="Welcome to Video 1 of 10 on KTR CORΞBOOK. Look at the raw pre-mRNA bar on the board: it carries both exons and introns."),
                        BoardBeat(beat_num=2, kind="arrow_note", tag="ENDS", text="Add **5′ cap** and [[3′ poly-A tail]].", accent="cyan", diagram_stage=2, narration="Next, five prime capping adds a modified guanine nucleotide at the five prime end, and polyadenylation adds the poly-A tail at the three prime end."),
                        BoardBeat(beat_num=3, kind="trap", tag="TRAP", text="Do NOT keep !!introns!! — spliceosome removes them.", accent="red", diagram_stage=3, narration="Common exam trap: students swap introns and exons. Remember, introns are intervening sequences cut out by the spliceosome."),
                        BoardBeat(beat_num=4, kind="result", tag="KEY", text="{{Exons join}} to form **mature mRNA** for export.", accent="green", diagram_stage=4, narration="Finally, the retained exons join together to form mature mRNA ready for transport to the cytoplasm."),
                    ],
                ),
                BoardScreen(
                    board_num=2,
                    section_tag="QUICK CONTRAST",
                    title="DNA vs RNA (2M Exam Check)",
                    diagram=DiagramBlock(
                        diagram_type="comparison",
                        title="Core Contrast",
                        left_title="DNA",
                        right_title="RNA",
                        rows=[
                            ComparisonRow(left="Stable storage", right="Temporary working copy"),
                            ComparisonRow(left="Has T (Thymine)", right="Has U (Uracil)"),
                        ],
                    ),
                    beats=[
                        BoardBeat(beat_num=1, kind="question", tag="2M Q", text="Compare [[DNA]] role vs **RNA** role.", accent="amber", diagram_stage=1, narration="For a two mark question, compare the roles of DNA and RNA."),
                        BoardBeat(beat_num=2, kind="result", tag="KEY", text="DNA uses [[T (Thymine)]]; RNA uses **U (Uracil)**.", accent="green", diagram_stage=2, narration="Always underline the base difference: DNA contains Thymine while RNA contains Uracil."),
                    ],
                ),
            ],
        ),
        ep_num=1,
    )


def main() -> None:
    ok, _, ffprobe_path, msg = check_ffmpeg()
    if not ok or not ffprobe_path:
        raise RuntimeError(msg)
    _test_guards()

    script = _sample_script()
    assert script.episode_label == "VIDEO 1 OF 10"
    plan_item = EpisodePlanItem(ep_num=1, title=script.title, pdf_pages="Pages 1-12", scope_summary="Dry run")
    summary = run_episode_pipeline(
        pdf_text="DRY RUN",
        semester="R2027 Sem 2",
        subject_code="SEM2-bio",
        unit_value="U3",
        episode_plan=plan_item,
        all_episodes=[plan_item],
        output_base_dir=Path("./dry_run_output"),
        voice=DEFAULT_VOICE,
        rate_pct=DEFAULT_RATE_PCT,
        api_key="",
        model="gemini-helium",
        pre_script=script,
        progress_cb=lambda pct, stage, detail: print(f"  [{int(pct*100):3d}%] {stage}: {detail}"),
    )
    assert summary.size_mb < 8.0 and not glob.glob("ffmpeg2pass-0.log*")
    print(f"[PASS] Dry run complete: {summary.output_path} ({summary.size_mb:.2f} MB, {summary.duration_sec:.1f}s)")


if __name__ == "__main__":
    main()
