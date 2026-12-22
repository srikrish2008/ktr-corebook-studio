"""Headless cloud batch runner for KTR CORΞBOOK 9-Asset Unit Bundles.

Usage:
    python batch_cli.py --unit-dir queue/SEM2-bio_U1 --key-slot 1 --high-model gemini-helium --upload-r2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Tuple

from engine.bundle_assets import (
    generate_flashcards_plus,
    generate_formulas_plus,
    generate_mastery_notes,
    generate_model_sweep,
    generate_pyq_vault,
    generate_question_bank,
    generate_quick_notes_3p,
    generate_short_notes_plus,
)
from engine.config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RATE_PCT,
    DEFAULT_VOICE,
    HIGH_TIER_CHOICES,
    check_ffmpeg,
    get_api_keys_map,
    get_available_api_keys,
    get_bundle_dirs,
    normalize_unit,
    sanitize_code,
    sanitize_semester,
)
from engine.manifest_r2 import (
    load_or_init_manifest,
    update_manifest_asset,
    update_manifest_video,
    upload_bundle_to_r2,
)
from engine.pdf_builder import check_weasyprint
from engine.pdf_extractor import extract_pdf_bytes
from engine.pipeline import run_episode_pipeline
from engine.syllabus_gate import (
    UnitSpine,
    build_unit_spine,
    get_episode_sliced_text,
    spine_to_plan_items,
)

REQUIRED_R2_VARS = (
    "R2_ENDPOINT_URL",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "R2_BUCKET_NAME",
)


def _log(msg: str) -> None:
    print(f"[BATCH] {msg}", flush=True)


def _write_github_output(outputs: Dict[str, str]) -> None:
    """Append key=value lines to GITHUB_OUTPUT when running inside GitHub Actions."""
    gh_out = (os.getenv("GITHUB_OUTPUT") or "").strip()
    if not gh_out:
        return
    with open(gh_out, "a", encoding="utf-8") as fh:
        for k, v in outputs.items():
            fh.write(f"{k}={v}\n")


def _r2_env_ready() -> bool:
    return all((os.getenv(k) or "").strip() for k in REQUIRED_R2_VARS)


def _resolve_slot_key(key_slot: str) -> Tuple[str, str]:
    """Return (api_key, key_label) preferring --key-slot 1 or 2, with GEMINI_API_KEY fallback."""
    keys_map = get_api_keys_map()
    preferred_full = "Key 1 (Account A)" if key_slot == "1" else "Key 2 (Account B)"
    fallback_full = "Key 2 (Account B)" if key_slot == "1" else "Key 1 (Account A)"

    pref_val = keys_map.get(preferred_full, "")
    if pref_val:
        return pref_val, f"Key {key_slot}"

    fb_val = keys_map.get(fallback_full, "")
    if fb_val:
        fb_slot = "2" if key_slot == "1" else "1"
        _log(f"Key {key_slot} is not configured — starting with Key {fb_slot} instead.")
        return fb_val, f"Key {fb_slot}"

    raise RuntimeError(
        "No Gemini API keys configured. Set GEMINI_API_KEY_1 / GEMINI_API_KEY_2 "
        "(or GEMINI_API_KEY) in GitHub Actions secrets or your .env file."
    )


def parse_unit_dir_meta(unit_dir: Path) -> Tuple[str, str, str]:
    """
    Derive (semester, subject_code, unit_tag) from meta.json if present,
    otherwise parse folder names such as:
      - queue/SEM2-bio_U1          -> ('R2027-Sem2', 'SEM2-bio', 'U1')
      - queue/R2027-Sem2_CS101_U3  -> ('R2027-Sem2', 'CS101', 'U3')
    """
    meta_file = unit_dir / "meta.json"
    if meta_file.exists():
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        sem = sanitize_semester(raw.get("semester", "R2027-Sem2"))
        subj = sanitize_code(raw.get("subject_code", unit_dir.name))
        _, unit_tag = normalize_unit(raw.get("unit", "U1"))
        return sem, subj, unit_tag

    name = unit_dir.name.strip()
    unit_match = re.search(r"(?:^|[_\-])(U\d{1,2})$", name, flags=re.IGNORECASE)
    if unit_match:
        _, unit_tag = normalize_unit(unit_match.group(1))
        stem = name[: unit_match.start()].strip("_-")
    else:
        unit_tag = "U1"
        stem = name

    # Check if folder starts with explicit semester token like R2027-Sem2_...
    sem_prefix = re.match(r"^(R\d{4}[-\s]*Sem\s*\d+)[_-](.+)$", stem, flags=re.IGNORECASE)
    if sem_prefix:
        sem = sanitize_semester(sem_prefix.group(1))
        subj = sanitize_code(sem_prefix.group(2))
    else:
        sem_hint = re.search(r"SEM(\d+)", stem, flags=re.IGNORECASE)
        sem = sanitize_semester(f"R2027 Sem {sem_hint.group(1)}") if sem_hint else "R2027-Sem2"
        subj = sanitize_code(stem or name)
    return sem, subj, unit_tag


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KTR CORΞBOOK Headless 9-Asset Unit Bundle Builder")
    p.add_argument("--unit-dir", required=True, help="Path to unit folder inside queue/ (e.g., queue/SEM2-bio_U1)")
    p.add_argument("--key-slot", required=True, choices=["1", "2"], help="API key slot (1 -> GEMINI_API_KEY_1, 2 -> GEMINI_API_KEY_2)")
    p.add_argument("--high-model", required=True, choices=HIGH_TIER_CHOICES, help="Locked HIGH_TIER model for this unit")
    p.add_argument("--upload-r2", action="store_true", help="Upload finished bundle to Cloudflare R2 if credentials are set")
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output base directory (default: ./output)")
    p.add_argument("--voice", default=DEFAULT_VOICE, help="edge-tts voice name")
    p.add_argument("--rate", type=int, default=DEFAULT_RATE_PCT, help="Speech rate percent (default: +15)")
    p.add_argument("--semester", default="", help="Optional semester override")
    p.add_argument("--subject", default="", help="Optional subject code override")
    p.add_argument("--unit", default="", help="Optional unit override (e.g., U1)")
    return p


def _mask_key_tail(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return "missing"
    if len(k) <= 4:
        return "****"
    return f"...{k[-4:]}"


def _log_api_key_check() -> None:
    raw_legacy = (os.getenv("GEMINI_API_KEY") or "").strip()
    raw_k1 = (os.getenv("GEMINI_API_KEY_1") or "").strip()
    raw_k2 = (os.getenv("GEMINI_API_KEY_2") or "").strip()
    eff_k1 = raw_k1 or raw_legacy
    eff_k2 = raw_k2 or (raw_legacy if raw_legacy and raw_legacy != eff_k1 else "")
    _log(f"Key check — Key 1: {_mask_key_tail(eff_k1)} | Key 2: {_mask_key_tail(eff_k2)}")
    if raw_k1 and raw_k2 and raw_k1 == raw_k2:
        print("[WARNING] GEMINI_API_KEY_1 and GEMINI_API_KEY_2 are identical!", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    unit_dir = Path(args.unit_dir).resolve()
    if not unit_dir.is_dir():
        raise FileNotFoundError(f"Unit directory not found: {unit_dir}")

    syllabus_path = unit_dir / "syllabus.txt"
    material_path = unit_dir / "material.pdf"
    pyqs_path = unit_dir / "pyqs.pdf"

    if not syllabus_path.exists():
        raise FileNotFoundError(f"Missing required syllabus.txt in {unit_dir}")
    if not material_path.exists():
        raise FileNotFoundError(f"Missing required material.pdf in {unit_dir}")

    syllabus_text = syllabus_path.read_text(encoding="utf-8", errors="replace").strip()
    if not syllabus_text:
        raise ValueError(f"syllabus.txt is empty in {unit_dir}")

    _log_api_key_check()
    api_key, key_label = _resolve_slot_key(args.key_slot)
    available_keys = get_available_api_keys(preferred_key=api_key, preferred_label=key_label)
    _log(
        f"Loaded {len(available_keys)} API key(s) "
        f"[{', '.join(lbl for lbl, _ in available_keys)}] — starting with {key_label}"
    )
    ff_ok, _, _, ff_msg = check_ffmpeg()
    if not ff_ok:
        raise RuntimeError(ff_msg)
    wp_ok, wp_msg = check_weasyprint()
    _log(f"WeasyPrint check: {'OK' if wp_ok else 'WARNING'} — {wp_msg.splitlines()[0]}")

    sem_def, subj_def, unit_def = parse_unit_dir_meta(unit_dir)
    semester = sanitize_semester(args.semester) if args.semester else sem_def
    subject_code = sanitize_code(args.subject) if args.subject else subj_def
    _, unit_tag = normalize_unit(args.unit or unit_def)

    dirs = get_bundle_dirs(args.output_dir, semester, subject_code, unit_tag)
    dirs["root"].mkdir(parents=True, exist_ok=True)
    _log(
        f"Unit: {semester}/{subject_code}/{unit_tag} | key_slot={args.key_slot} ({key_label}) | "
        f"locked_high_model={args.high_model} | output={dirs['root']}"
    )

    # Extract Base PDF & optional PYQs PDF
    base_pdf = extract_pdf_bytes(material_path.read_bytes(), filename=material_path.name)
    _log(f"Loaded {material_path.name}: {base_pdf.page_count} pages, {base_pdf.word_count:,} words")
    pyq_text = ""
    if pyqs_path.exists():
        pyq_parsed = extract_pdf_bytes(pyqs_path.read_bytes(), filename=pyqs_path.name)
        pyq_text = pyq_parsed.full_text
        _log(f"Loaded {pyqs_path.name}: {pyq_parsed.page_count} pages, {pyq_parsed.word_count:,} words")
    else:
        _log("No pyqs.pdf found — #5 PYQ Vault will be skipped cleanly.")

    # Step 0: Build or reuse unit_spine.json (HIGH_TIER)
    if dirs["spine"].exists():
        spine = UnitSpine.load(dirs["spine"])
        _log(f"Loaded existing unit_spine.json ({len(spine.episodes)} episodes).")
    else:
        spine = build_unit_spine(
            official_syllabus_text=syllabus_text,
            base_pdf_text=base_pdf.full_text,
            semester=semester,
            subject_code=subject_code,
            unit_tag=unit_tag,
            api_key=api_key,
            locked_high_model=args.high_model,
            key_label=key_label,
            base_material_name=material_path.name,
            status_cb=_log,
        )
        spine.save(dirs["spine"])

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

    # Asset #1: Progressive Blackboard Lecture Videos (dynamic 5–7 eps, HIGH_TIER)
    plan_items = spine_to_plan_items(spine)
    for s_ep, p_ep in zip(spine.episodes, plan_items):
        sliced = get_episode_sliced_text(base_pdf.full_text, s_ep, spine)
        _log(f"[#1 Lectures] Building EP {s_ep.ep_num:02d}/{spine.total_episodes}: {s_ep.title}")
        summary = run_episode_pipeline(
            pdf_text=base_pdf.full_text,
            semester=semester,
            subject_code=subject_code,
            unit_value=unit_tag,
            episode_plan=p_ep,
            all_episodes=plan_items,
            output_base_dir=args.output_dir,
            voice=args.voice,
            rate_pct=args.rate,
            api_key=api_key,
            model=spine.locked_high_model,
            unit_title=spine.unit_title,
            bundle_mode=True,
            key_label=key_label,
            use_strict_tier=True,
            gap_topics=s_ep.gap_topics,
            sliced_text_override=sliced,
            progress_cb=lambda pct, stg, dtl, epn=s_ep.ep_num: _log(f"  EP {epn:02d} [{int(pct*100):3d}%] {stg}: {dtl}"),
        )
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

    # Asset #2: Mastery Notes (PRO, HIGH_TIER)
    files, used = generate_mastery_notes(spine, base_pdf.full_text, dirs["pro"], api_key, key_label, status_cb=_log)
    update_manifest_asset(dirs["root"], "mastery_notes", files, used, tier="PRO", model_tier="HIGH")

    # Asset #3: 3-Page Quick Notes (PRO, MEDIUM_TIER)
    files, used = generate_quick_notes_3p(spine, base_pdf.full_text, dirs["pro"], api_key, key_label, status_cb=_log)
    update_manifest_asset(dirs["root"], "quick_notes_3p", files, used, tier="PRO", model_tier="MEDIUM")

    # Asset #4: Solved Question Bank (PRO, MEDIUM_TIER)
    files, used = generate_question_bank(spine, base_pdf.full_text, dirs["pro"], api_key, key_label, status_cb=_log)
    update_manifest_asset(dirs["root"], "question_bank", files, used, tier="PRO", model_tier="MEDIUM")

    # Asset #5: PYQ Vault (PRO, HIGH_TIER — optional when pyqs.pdf is present)
    if pyq_text:
        files, used = generate_pyq_vault(spine, pyq_text, dirs["pro"], api_key, key_label, status_cb=_log)
        update_manifest_asset(dirs["root"], "pyq_vault", files, used, tier="PRO", model_tier="HIGH")
    else:
        update_manifest_asset(dirs["root"], "pyq_vault", [], "skipped (no pyqs.pdf)", status="skipped", tier="PRO", model_tier="HIGH")

    # Asset #6: Model Sweep (PRO, LOW_TIER — derived from #5 + #4)
    files, used = generate_model_sweep(spine, dirs["pro"], api_key, key_label, status_cb=_log)
    update_manifest_asset(dirs["root"], "model_sweep", files, used, tier="PRO", model_tier="LOW")

    # Asset #7: Short Notes (PLUS, LOW_TIER, plain #FFFFFF)
    files, used = generate_short_notes_plus(spine, base_pdf.full_text, dirs["plus"], api_key, key_label, status_cb=_log)
    update_manifest_asset(dirs["root"], "short_notes", files, used, tier="PLUS", model_tier="LOW")

    # Asset #8: Formulas (PLUS, LOW_TIER, plain #FFFFFF)
    files, used = generate_formulas_plus(spine, base_pdf.full_text, dirs["plus"], api_key, key_label, status_cb=_log)
    update_manifest_asset(dirs["root"], "formulas", files, used, tier="PLUS", model_tier="LOW")

    # Asset #9: Flashcards (PLUS, LOW_TIER)
    files, used = generate_flashcards_plus(spine, base_pdf.full_text, dirs["plus"], api_key, key_label, status_cb=_log)
    update_manifest_asset(dirs["root"], "flashcards", files, used, tier="PLUS", model_tier="LOW")

    # Emit exact bundle_dir for GitHub Actions artifact upload
    bundle_dir_str = str(dirs["root"].resolve())
    r2_ready = _r2_env_ready()
    uploaded_r2 = False

    if args.upload_r2:
        if r2_ready:
            _log("Uploading finished bundle to Cloudflare R2...")
            res = upload_bundle_to_r2(dirs["root"], status_cb=_log)
            _log(f"R2 upload complete: {res['uploaded_count']} files -> {res['bucket']}/{res['prefix']}")
            uploaded_r2 = True
        else:
            print("R2 credentials not configured — skipping R2 upload (saved locally for GitHub Artifact).", flush=True)
    else:
        _log("R2 upload flag not passed — bundle saved locally.")

    _write_github_output({
        "bundle_dir": bundle_dir_str,
        "r2_configured": "true" if uploaded_r2 else "false",
    })
    _log(f"COMPLETE: {bundle_dir_str}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
