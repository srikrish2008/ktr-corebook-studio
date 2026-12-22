"""KTR CORΞBOOK — 9-Asset Syllabus-Locked Unit Bundle Studio (Streamlit @ localhost)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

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
    ACCOUNT_KEY_OPTIONS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RATE_PCT,
    ENV_PATH,
    HIGH_TIER_CHOICES,
    LOW_TIER_MODELS,
    MAX_EPISODES,
    MEDIUM_TIER_MODELS,
    UNIT_OPTIONS,
    VOICE_OPTIONS,
    check_ffmpeg,
    format_rate_str,
    get_api_keys_map,
    get_bundle_dirs,
    get_env_model,
    is_r2_configured,
    normalize_unit,
    resolve_api_key,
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
from engine.pdf_extractor import ExtractedPDF, extract_pdf_bytes
from engine.pipeline import run_episode_pipeline
from engine.subject_workspace import (
    SubjectMap,
    analyze_subject_and_build_map,
    ensure_subject_dirs,
    evaluate_unit_readiness,
    export_units_to_cloud_queue,
    find_full_syllabus_file,
    find_libreoffice,
    list_existing_workspaces,
    list_joint_pyq_files,
    list_unit_files,
    make_workspace_id,
)
from engine.syllabus_gate import (
    UnitSpine,
    build_unit_spine,
    get_episode_sliced_text,
    spine_to_plan_items,
)

# ---------------------------------------------------------------------------
# Page Setup & Unclamped Scroll CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="KTR CORΞBOOK — 9-Asset Unit Bundle Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      html, body, .stApp, [data-testid="stAppViewContainer"], .main, [data-testid="stMain"] {
        height: auto !important;
        min-height: 100vh !important;
        max-height: none !important;
        overflow-x: hidden;
        overflow-y: auto !important;
        -webkit-overflow-scrolling: touch;
      }
      [data-testid="stSidebar"] {
        height: auto !important;
        max-height: 100vh !important;
        overflow-x: hidden;
        overflow-y: auto !important;
        -webkit-overflow-scrolling: touch;
      }
      [data-testid="stSidebar"] > div:first-child, [data-testid="stSidebarContent"] {
        height: auto !important;
        max-height: none !important;
        overflow-y: visible !important;
      }
      .brand-title { font-size: 1.65rem; font-weight: 800; letter-spacing: 0.04em; color: #F1F5F9; margin-bottom: 0.1rem; }
      .brand-xi { color: #22D3EE; }
      .brand-sub { color: #94A3B8; font-size: 0.88rem; margin-bottom: 0.9rem; }
      .badge-pro { display:inline-block; padding:1px 8px; border-radius:4px; background:#0E2230; border:1px solid #22D3EE; color:#22D3EE; font-size:0.72rem; font-weight:700; font-family:Consolas,monospace; }
      .badge-plus { display:inline-block; padding:1px 8px; border-radius:4px; background:#1E293B; border:1px solid #94A3B8; color:#E2E8F0; font-size:0.72rem; font-weight:700; font-family:Consolas,monospace; }
      .badge-tier { display:inline-block; padding:1px 7px; border-radius:4px; background:#2A220F; border:1px solid #FBBF24; color:#FBBF24; font-size:0.70rem; font-weight:700; font-family:Consolas,monospace; margin-left:5px; }
      .badge-done { display:inline-block; padding:1px 8px; border-radius:99px; background:#10261F; border:1px solid #4ADE80; color:#4ADE80; font-size:0.72rem; font-weight:700; margin-left:6px; }
      .badge-gap { display:inline-block; padding:1px 7px; border-radius:99px; background:#3B290E; border:1px solid #F59E0B; color:#FCD34D; font-size:0.70rem; font-weight:700; margin-left:6px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_uploaded_text(files) -> str:
    """Extract concatenated text from one or more uploaded PDF/TXT files."""
    if not files:
        return ""
    if not isinstance(files, list):
        files = [files]
    chunks: List[str] = []
    for f in files:
        raw = f.getvalue()
        if f.name.lower().endswith(".txt"):
            chunks.append(f"=== FILE: {f.name} ===\n{raw.decode('utf-8', errors='replace')}")
        else:
            parsed = extract_pdf_bytes(raw, filename=f.name)
            chunks.append(f"=== FILE: {f.name} ===\n{parsed.full_text}")
    return "\n\n".join(chunks).strip()


def _load_disk_manifest(bundle_root: Path) -> Dict:
    mp = bundle_root / "manifest.json"
    if mp.exists():
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


# ---------------------------------------------------------------------------
# Session State Defaults
# ---------------------------------------------------------------------------

st.session_state.setdefault("base_pdf", None)
st.session_state.setdefault("base_pdf_sha", "")
st.session_state.setdefault("unit_spine", None)
st.session_state.setdefault("last_status", "")


# ---------------------------------------------------------------------------
# Sidebar — 2-API-Key Switcher, Locked High Model, R2 & Audio Settings
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="brand-title">KTR COR<span class="brand-xi">Ξ</span>BOOK</div>'
        '<div class="brand-sub">9-Asset Syllabus-Locked Unit Studio</div>',
        unsafe_allow_html=True,
    )

    ff_ok, _, _, ff_msg = check_ffmpeg()
    if ff_ok:
        st.success("FFmpeg & FFprobe ready")
    else:
        st.error(ff_msg)

    wp_ok, wp_msg = check_weasyprint()
    if wp_ok:
        st.success(wp_msg)
    else:
        st.warning("WeasyPrint GTK/Pango runtime missing — PDFs save as HTML until GTK is added.")
        with st.expander("WeasyPrint Windows Setup"):
            st.code(wp_msg, language="text")

    st.divider()
    st.subheader("2-API-Key & 3-Tier Router")
    keys_map = get_api_keys_map()
    k1_tag = "loaded" if keys_map["Key 1 (Account A)"] else "empty"
    k2_tag = "loaded" if keys_map["Key 2 (Account B)"] else "empty"
    st.caption(f"`.env`: Key 1 ({k1_tag}) · Key 2 ({k2_tag})")

    account_choice = st.selectbox("Account / API Key", options=ACCOUNT_KEY_OPTIONS, index=0)
    active_key = resolve_api_key(account_choice)
    key_override = st.text_input(
        "Active Key Override (optional)",
        value=active_key,
        type="password",
        help="Loaded from GEMINI_API_KEY_1 / GEMINI_API_KEY_2 (fallback: GEMINI_API_KEY).",
    )
    effective_key = key_override.strip()

    default_high = get_env_model()
    high_idx = HIGH_TIER_CHOICES.index(default_high) if default_high in HIGH_TIER_CHOICES else 0
    locked_high_model = st.selectbox(
        "Locked High Model (this Unit)",
        options=HIGH_TIER_CHOICES,
        index=high_idx,
        help="Strictly locked for unit_spine, Lectures, Mastery Notes & PYQ Vault (never silently downgrades to Flash-Lite).",
    )
    st.caption(
        f"**HIGH:** `{locked_high_model}`  \n"
        f"**MEDIUM:** `{MEDIUM_TIER_MODELS[0]}`  \n"
        f"**LOW:** `{' → '.join(LOW_TIER_MODELS)}`"
    )

    st.divider()
    st.subheader("Unit & Voice Settings")
    semester = st.text_input("Semester", value="R2027 Sem 2")
    subject_code = st.text_input("Subject Code", value="SEM2-bio")
    unit_tag = st.selectbox("Unit Number", options=UNIT_OPTIONS, index=2)
    voice_label = st.selectbox("Voice (Indian English)", options=list(VOICE_OPTIONS.keys()), index=0)
    selected_voice = VOICE_OPTIONS[voice_label]
    rate_pct = st.slider(
        "Speech Rate",
        min_value=-10,
        max_value=40,
        value=DEFAULT_RATE_PCT,
        step=1,
        format="%+d%%",
        help="Default +15% note-taking pace (~5.5–10 min depending on topic density).",
    )
    output_dir = st.text_input("Output Base Folder", value=DEFAULT_OUTPUT_DIR)

    sem_slug = sanitize_semester(semester)
    subj_slug = sanitize_code(subject_code)
    _, clean_unit = normalize_unit(unit_tag)
    dirs = get_bundle_dirs(output_dir, sem_slug, subj_slug, clean_unit)
    st.caption(f"Bundle root:\n`{dirs['root']}\\`  \n`{format_rate_str(rate_pct)}` · AAC mono 64k")


# ---------------------------------------------------------------------------
# Main Header & 3 Inputs (Syllabus, Base Material, PYQs)
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="brand-title">9-Asset Syllabus-Locked Unit Bundle Builder</div>'
    '<div class="brand-sub">'
    'Strict Gatekeeper (<code>unit_spine.json</code>) · Unit-Locked 3-Tier Routing · '
    '6 PRO Assets + 3 PLUS Assets · <code>manifest.json</code> + Cloudflare R2 Ready'
    '</div>',
    unsafe_allow_html=True,
)


# Extra light badges for Mentor's View traffic-light cards
st.markdown(
    """
    <style>
      .tl-green { display:inline-block; padding:2px 9px; border-radius:99px; background:#0D281E; border:1px solid #22C55E; color:#4ADE80; font-size:0.74rem; font-weight:700; }
      .tl-amber { display:inline-block; padding:2px 9px; border-radius:99px; background:#2E2109; border:1px solid #F59E0B; color:#FCD34D; font-size:0.74rem; font-weight:700; }
      .tl-red   { display:inline-block; padding:2px 9px; border-radius:99px; background:#2D1111; border:1px solid #EF4444; color:#FCA5A5; font-size:0.74rem; font-weight:700; }
      .mv-card-title { font-size:1.0rem; font-weight:700; color:#F1F5F9; margin-bottom:2px; }
      .mv-meta { font-size:0.79rem; color:#94A3B8; line-height:1.45; }
    </style>
    """,
    unsafe_allow_html=True,
)

tab_mentor, tab_local, tab_cloud = st.tabs([
    "Mentor's View (Subject Dashboard)",
    "Local 9-Asset Studio",
    "Manual Cloud Queue",
])

with tab_mentor:
    st.subheader("Subject-Wide Mentor's View")
    st.caption(
        "Upload a **combined 5-unit syllabus** and **joint PYQ papers (CA1, CA2, Sem)** once per subject, "
        "drop PPT/PPTX/PDF material into Units 1–5, auto-map everything, and hit **Do it** to push up to 4 ready units to GitHub Actions."
    )

    if find_libreoffice() is None:
        st.info(
            "LibreOffice not detected on PATH — `.pptx` uploads will convert via clean `python-pptx` text fallback "
            "(install LibreOffice if you want original slide graphics preserved in `material.pdf`)."
        )

    # Workspace Selector (Semester 1–8 -> Subject)
    existing_ws = list_existing_workspaces()
    ws_c1, ws_c2, ws_c3 = st.columns([1.1, 1.3, 1.6])
    with ws_c1:
        mv_sem = st.selectbox("Semester", options=[f"Sem {i}" for i in range(1, 9)], index=1, key="mv_sem")
    with ws_c2:
        mv_subj = st.text_input("Subject Code", value="bio", key="mv_subj", help="e.g., bio, CS101, MATH2")
    with ws_c3:
        ws_pick = st.selectbox(
            "Or switch saved workspace",
            options=["(use Semester + Subject above)"] + existing_ws,
            index=0,
            key="mv_ws_pick",
        )

    ws_id = ws_pick if ws_pick != "(use Semester + Subject above)" else make_workspace_id(mv_sem, mv_subj)
    ws_dirs = ensure_subject_dirs(ws_id)
    st.caption(f"Local workspace (gitignored): `workspace/{ws_id}/`")

    # Subject-Level Inputs (uploaded once per subject)
    s_c1, s_c2 = st.columns(2)
    with s_c1:
        st.markdown("**a) Official 5-Unit Syllabus** *(single combined PDF or TXT)*")
        mv_syl_up = st.file_uploader("Upload 5-Unit Syllabus", type=["pdf", "txt"], key=f"mv_syl_{ws_id}")
        if mv_syl_up is not None:
            ext = ".txt" if mv_syl_up.name.lower().endswith(".txt") else ".pdf"
            # Remove stale alternate extension if switching PDF <-> TXT
            for alt in ("syllabus_full.pdf", "syllabus_full.txt"):
                ap = ws_dirs["root"] / alt
                if ap.exists() and ap.name != f"syllabus_full{ext}":
                    ap.unlink(missing_ok=True)
            (ws_dirs["root"] / f"syllabus_full{ext}").write_bytes(mv_syl_up.getvalue())
        cur_syl = find_full_syllabus_file(ws_dirs)
        if cur_syl:
            st.caption(f"Saved: `{cur_syl.name}` ({cur_syl.stat().st_size / 1024:.1f} KB)")
        else:
            st.caption("No syllabus saved yet.")

    with s_c2:
        st.markdown("**b) Joint PYQ Vault** *(CA1, CA2, Sem/Model PDFs — multi-upload)*")
        mv_pyq_ups = st.file_uploader(
            "Upload Joint PYQs",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key=f"mv_pyq_{ws_id}",
        )
        if mv_pyq_ups:
            for pf in mv_pyq_ups:
                (ws_dirs["pyqs_joint"] / pf.name).write_bytes(pf.getvalue())
        cur_pyqs = list_joint_pyq_files(ws_dirs)
        if cur_pyqs:
            st.caption("Saved: " + ", ".join(f"`{pf.name}`" for pf in cur_pyqs))
        else:
            st.caption("No joint PYQs uploaded yet *(optional)*.")

    # Unit Material Slots (Units 1–5)
    st.markdown("**c) Unit Material Slots** *(.pdf, .ppt, .pptx — multiple files per unit allowed)*")
    u_cols = st.columns(5)
    for u_num, col in zip(range(1, 6), u_cols):
        with col:
            st.caption(f"**Unit {u_num}**")
            u_ups = st.file_uploader(
                f"U{u_num} files",
                type=["pdf", "ppt", "pptx"],
                accept_multiple_files=True,
                key=f"mv_u{u_num}_{ws_id}",
                label_visibility="collapsed",
            )
            if u_ups:
                for uf in u_ups:
                    (ws_dirs[f"u{u_num}"] / uf.name).write_bytes(uf.getvalue())
            u_files = list_unit_files(ws_dirs, u_num)
            if u_files:
                st.caption(f"{len(u_files)} file(s): " + ", ".join(f.name for f in u_files[:2]) + (" ..." if len(u_files) > 2 else ""))
            else:
                st.caption("Empty")

    # AI Syllabus Analyzer & Auto-Structure
    analyze_btn = st.button(
        f"Analyze Subject & Build Unit Structure (HIGH: {locked_high_model})",
        type="secondary",
        use_container_width=True,
        disabled=(cur_syl is None),
        key="mv_analyze_btn",
    )
    if analyze_btn:
        if not effective_key:
            st.error("API key missing. Add `GEMINI_API_KEY_1` / `GEMINI_API_KEY_2` to `.env` or paste in the sidebar.")
        else:
            ab = st.empty()
            with st.spinner("Splitting 5-unit syllabus & mapping joint PYQs..."):
                try:
                    built_map = analyze_subject_and_build_map(
                        workspace_id=ws_id,
                        semester=mv_sem,
                        subject_code=mv_subj,
                        api_key=effective_key,
                        locked_high_model=locked_high_model,
                        key_label=account_choice,
                        status_cb=lambda m: ab.info(m),
                    )
                    ab.success(
                        f"Analyzed `{ws_id}` via **`{built_map.used_model}`** — saved `subject_map.json`!"
                    )
                    st.rerun()
                except Exception as exc:
                    ab.error(f"Analysis failed: {exc}")

    # Load saved subject_map.json if available
    smap = SubjectMap.load(ws_dirs["map"]) if ws_dirs["map"].exists() else None
    if smap:
        st.caption(f"Subject map loaded: **{smap.subject_title}** (model: `{smap.used_model}`)")

    # 5-Unit Mentor's View Readiness Cards
    st.markdown("### Readiness Overview (Units 1–5)")
    card_cols = st.columns(5)
    selected_green: List[int] = []
    for u_num, col in zip(range(1, 6), card_cols):
        rd = evaluate_unit_readiness(ws_dirs, smap, u_num)
        light = rd["light"]
        if light == "green":
            badge_html = '<span class="tl-green">GREEN · READY</span>'
        elif light == "amber":
            badge_html = '<span class="tl-amber">AMBER · PARTIAL</span>'
        else:
            badge_html = '<span class="tl-red">RED · MISSING</span>'

        u_entry = smap.get_unit(u_num) if smap else None
        u_title = (u_entry.unit_title if u_entry and u_entry.unit_title else f"Unit {u_num}")[:38]
        syl_line = f"✓ {rd['topic_count']} topics" if rd["has_syllabus"] else "✗ Syllabus not split"
        mat_line = f"✓ {len(rd['material_files'])} file(s)" if rd["has_material"] else "✗ No material"
        pyq_line = (
            f"✓ {rd['pyq_count']} items ({', '.join(rd['pyq_tags'])})"
            if rd["pyq_count"]
            else "— 0 PYQs matched"
        )

        with col:
            with st.container(border=True):
                st.markdown(
                    f"{badge_html}"
                    f'<div class="mv-card-title" style="margin-top:6px">U{u_num}: {u_title}</div>'
                    f'<div class="mv-meta">'
                    f'<strong>Syllabus:</strong> {syl_line}<br>'
                    f'<strong>Material:</strong> {mat_line}<br>'
                    f'<strong>PYQs:</strong> {pyq_line}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if light == "green":
                    if st.checkbox("Do it ready", value=True, key=f"mv_chk_{ws_id}_u{u_num}"):
                        selected_green.append(u_num)
                else:
                    for miss in rd["missing"]:
                        st.caption(f"• {miss}")

    # Single Action Button: "Do it — Queue Selected Green Units to Cloud (max 4)"
    if len(selected_green) > 4:
        st.warning(f"{len(selected_green)} units checked — GitHub Actions runs **max 4** per push; only the first 4 (`{selected_green[:4]}`) will be queued.")

    if st.button(
        "Do it — Queue Selected Green Units to Cloud (max 4)",
        type="primary",
        use_container_width=True,
        disabled=(smap is None or len(selected_green) == 0),
        key="mv_doit_btn",
    ):
        db = st.empty()
        with st.spinner("Exporting syllabus.txt, material.pdf, pyqs.pdf to queue/ & pushing to GitHub..."):
            try:
                res = export_units_to_cloud_queue(
                    workspace_id=ws_id,
                    smap=smap,
                    selected_units=selected_green[:4],
                    push_git=True,
                    status_cb=lambda m: db.info(m),
                )
                for w in res["warnings"]:
                    st.warning(w)
                actions_url = "https://github.com/srikrish2008/ktr-corebook-studio/actions"
                db.success(
                    f"Queued and pushed **{', '.join(res['exported'])}** to `origin main`!  \n"
                    f"Track parallel cloud renders live: [{actions_url}]({actions_url})"
                )
            except Exception as exc:
                db.error(f"Cloud queue export failed: {exc}")


with tab_cloud:
    st.subheader("Send Unit to GitHub Actions Cloud Queue")
    st.caption(
        "Drop files here and click **Queue & Push to Cloud** — saves `queue/{UNIT_ID}/`, "
        "commits `queue/`, and pushes to `origin main` so up to 4 units render simultaneously in the cloud."
    )

    q_c1, q_c2 = st.columns([1.2, 1.8])
    with q_c1:
        raw_unit_id = st.text_input(
            "Unit ID",
            value="SEM2-bio_U1",
            key="cloud_unit_id",
            help="Folder name created under queue/ (e.g., SEM2-bio_U1, R2027-Sem2_CS101_U2).",
        )
        safe_unit_id = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw_unit_id or "").strip()).strip("_")
        st.caption(f"Target folder: `queue/{safe_unit_id or 'UNIT_ID'}/`")
        q_mat_file = st.file_uploader("material.pdf (required)", type=["pdf"], key="cloud_mat_up")
        q_pyq_file = st.file_uploader("pyqs.pdf (optional)", type=["pdf"], key="cloud_pyq_up")
    with q_c2:
        q_syl_file = st.file_uploader("Upload syllabus.txt (optional if pasting)", type=["txt"], key="cloud_syl_up")
        q_syl_paste = st.text_area(
            "Official Syllabus Text",
            height=190,
            key="cloud_syl_paste",
            placeholder="Paste the exact official syllabus lines for this unit...",
        )
        q_syl_text = (
            (q_syl_file.getvalue().decode("utf-8", errors="replace").strip() + "\n\n" if q_syl_file else "")
            + (q_syl_paste or "").strip()
        ).strip()

    # Show currently queued folders
    repo_root = Path(__file__).resolve().parent
    queue_root = repo_root / "queue"
    if queue_root.is_dir():
        queued_dirs = sorted(p.name for p in queue_root.iterdir() if p.is_dir() and not p.name.startswith("."))
        if queued_dirs:
            st.caption("Currently in `queue/`: " + ", ".join(f"`{d}`" for d in queued_dirs))
        else:
            st.caption("Currently in `queue/`: *(empty — ready for up to 4 units)*")

    if st.button(
        "Queue & Push to Cloud",
        type="primary",
        use_container_width=True,
        key="cloud_push_btn",
    ):
        if not safe_unit_id:
            st.error("Please enter a valid Unit ID (letters, numbers, `-`, `_`).")
        elif not q_syl_text:
            st.error("Please provide Official Syllabus text (upload `.txt` or paste).")
        elif q_mat_file is None:
            st.error("Please upload `material.pdf`.")
        else:
            status_box = st.empty()
            try:
                target_dir = queue_root / safe_unit_id
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / "syllabus.txt").write_text(q_syl_text, encoding="utf-8")
                (target_dir / "material.pdf").write_bytes(q_mat_file.getvalue())
                if q_pyq_file is not None:
                    (target_dir / "pyqs.pdf").write_bytes(q_pyq_file.getvalue())

                status_box.info(f"Saved files to `queue/{safe_unit_id}/` — pushing to GitHub...")

                add_res = subprocess.run(
                    ["git", "add", "queue/"],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                )
                if add_res.returncode != 0:
                    raise RuntimeError(f"git add failed: {add_res.stderr.strip() or add_res.stdout.strip()}")

                commit_msg = f"Queue {safe_unit_id}"
                commit_res = subprocess.run(
                    ["git", "commit", "-m", commit_msg],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                )
                if commit_res.returncode != 0:
                    out_low = (commit_res.stdout + commit_res.stderr).lower()
                    if "nothing to commit" not in out_low:
                        raise RuntimeError(f"git commit failed: {commit_res.stderr.strip() or commit_res.stdout.strip()}")

                push_res = subprocess.run(
                    ["git", "push", "origin", "main"],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                )
                if push_res.returncode != 0:
                    raise RuntimeError(f"git push failed: {push_res.stderr.strip() or push_res.stdout.strip()}")

                actions_url = "https://github.com/srikrish2008/ktr-corebook-studio/actions"
                status_box.success(
                    f"Queued and pushed **`queue/{safe_unit_id}/`** (`{commit_msg}`) to `origin main`!  \n"
                    f"Track the cloud render live: [{actions_url}]({actions_url})"
                )
            except Exception as exc:
                status_box.error(f"Cloud queue push failed: {exc}")

with tab_local:
    # Load saved spine if present on disk
    if st.session_state["unit_spine"] is None and dirs["spine"].exists():
        try:
            st.session_state["unit_spine"] = UnitSpine.load(dirs["spine"])
        except Exception:
            pass

    in_c1, in_c2, in_c3 = st.columns(3)
    with in_c1:
        st.markdown("**1. Official Syllabus Text** *(required)*")
        syllabus_file = st.file_uploader("Upload Syllabus (PDF/TXT)", type=["pdf", "txt"], key="syl_up")
        syllabus_paste = st.text_area(
            "Or paste official syllabus lines",
            height=130,
            placeholder="Paste exact syllabus topics for this unit...",
        )
        official_syllabus_text = (
            (_read_uploaded_text(syllabus_file) + "\n\n" if syllabus_file else "") + (syllabus_paste or "")
        ).strip()

    with in_c2:
        st.markdown("**2. Base Learning Material** *(PPT/PDF)*")
        base_upload = st.file_uploader("Upload Base Notes (PDF)", type=["pdf"], key="base_up")
        if base_upload is not None:
            raw_b = base_upload.getvalue()
            try:
                parsed_b = extract_pdf_bytes(raw_b, filename=base_upload.name)
                if parsed_b.sha256 != st.session_state["base_pdf_sha"]:
                    st.session_state["base_pdf"] = parsed_b
                    st.session_state["base_pdf_sha"] = parsed_b.sha256
                st.caption(f"Loaded `{parsed_b.filename}` — {parsed_b.page_count} pgs · {parsed_b.word_count:,} words")
            except Exception as exc:
                st.error(f"Base PDF error: {exc}")

    with in_c3:
        st.markdown("**3. Past Year Question Papers** *(optional)*")
        pyq_uploads = st.file_uploader(
            "Upload PYQs (PDF/TXT, multiple allowed)",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="pyq_up",
        )
        pyq_text = _read_uploaded_text(pyq_uploads) if pyq_uploads else ""
        if pyq_uploads:
            st.caption(f"Loaded {len(pyq_uploads)} PYQ file(s) · {len(pyq_text.split()):,} words")

    base_pdf: Optional[ExtractedPDF] = st.session_state["base_pdf"]
    spine: Optional[UnitSpine] = st.session_state["unit_spine"]

    st.divider()

    # ---------------------------------------------------------------------------
    # Step 0: Build unit_spine.json (Syllabus Gatekeeper — HIGH_TIER)
    # ---------------------------------------------------------------------------

    gate_c1, gate_c2 = st.columns([1.4, 1.4])
    build_spine_btn = gate_c1.button(
        f"Build unit_spine.json (Gatekeeper · HIGH: {locked_high_model})",
        type="secondary",
        use_container_width=True,
        disabled=(not official_syllabus_text or base_pdf is None),
    )
    run_all_btn = gate_c2.button(
        "Run Full 9-Asset Unit Bundle",
        type="primary",
        use_container_width=True,
        disabled=(spine is None or base_pdf is None),
    )

    if build_spine_btn:
        if not effective_key:
            st.error("API key missing. Add `GEMINI_API_KEY_1` / `GEMINI_API_KEY_2` to `.env` or paste override.")
        else:
            sb = st.empty()
            with st.spinner("Running Syllabus Gatekeeper (HIGH_TIER)..."):
                try:
                    new_spine = build_unit_spine(
                        official_syllabus_text=official_syllabus_text,
                        base_pdf_text=base_pdf.full_text,
                        semester=sem_slug,
                        subject_code=subj_slug,
                        unit_tag=clean_unit,
                        api_key=effective_key,
                        locked_high_model=locked_high_model,
                        key_label=account_choice,
                        base_material_name=base_pdf.filename,
                        status_cb=lambda m: sb.info(m),
                    )
                    new_spine.save(dirs["spine"])
                    load_or_init_manifest(
                        bundle_root=dirs["root"],
                        semester=sem_slug,
                        subject_code=subj_slug,
                        unit_value=clean_unit,
                        unit_title=new_spine.unit_title,
                        locked_high_model=new_spine.locked_high_model,
                        total_episodes=new_spine.total_episodes,
                        ai_synthesized_gaps=[g.model_dump() for g in new_spine.syllabus_gaps],
                    )
                    update_manifest_asset(
                        bundle_root=dirs["root"],
                        asset_key="unit_spine",
                        files=[dirs["spine"]],
                        model_used=new_spine.used_model,
                        tier="CORE",
                        model_tier="HIGH",
                    )
                    st.session_state["unit_spine"] = new_spine
                    spine = new_spine
                    sb.success(
                        f"`unit_spine.json` locked via **`{new_spine.used_model}`**: "
                        f"**{len(new_spine.episodes)} eps** · {len(new_spine.in_syllabus_pages)} IN_SYLLABUS pgs · "
                        f"{len(new_spine.out_of_syllabus_pages)} OUT_OF_SYLLABUS dropped · "
                        f"{len(new_spine.syllabus_gaps)} SYLLABUS_GAP flagged."
                    )
                    st.rerun()
                except Exception as exc:
                    sb.error(f"Gatekeeper error: {exc}")

    if spine is not None:
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Episodes", f"{len(spine.episodes)} (dynamic)")
        mc2.metric("IN_SYLLABUS Pgs", len(spine.in_syllabus_pages))
        mc3.metric("Dropped Pgs", len(spine.out_of_syllabus_pages))
        mc4.metric("Gaps (ai_synth)", len(spine.syllabus_gaps))
        with st.expander(f"Inspect unit_spine.json — {spine.unit_title} (locked: {spine.locked_high_model})"):
            for ep in spine.episodes:
                badge = f' <span class="badge-gap">{ep.source}</span>' if ep.source != "pdf" else ""
                st.markdown(
                    f"**EP {ep.ep_num:02d}:** {ep.title} (`{ep.pdf_pages}`){badge} — {ep.scope_summary}",
                    unsafe_allow_html=True,
                )


    # ---------------------------------------------------------------------------
    # Asset Runners
    # ---------------------------------------------------------------------------

    def _ensure_manifest() -> None:
        assert spine is not None
        load_or_init_manifest(
            bundle_root=dirs["root"],
            semester=sem_slug,
            subject_code=subj_slug,
            unit_value=clean_unit,
            unit_title=spine.unit_title,
            locked_high_model=spine.locked_high_model,
            total_episodes=spine.total_episodes,
            ai_synthesized_gaps=[g.model_dump() for g in spine.syllabus_gaps],
        )


    def _run_asset(asset_key: str, box) -> bool:
        assert spine is not None
        if not effective_key:
            box.error("API key missing in sidebar / `.env`.")
            return False
        _ensure_manifest()
        try:
            if asset_key == "lectures":
                if base_pdf is None:
                    box.error("Upload Base Learning Material PDF first.")
                    return False
                if not ff_ok:
                    box.error("FFmpeg missing on PATH.")
                    return False
                plan_items = spine_to_plan_items(spine)
                for s_ep, p_ep in zip(spine.episodes, plan_items):
                    sliced = get_episode_sliced_text(base_pdf.full_text, s_ep, spine)
                    pb = box.progress(0.0, text=f"EP {s_ep.ep_num:02d}/{spine.total_episodes}...")
                    summary = run_episode_pipeline(
                        pdf_text=base_pdf.full_text,
                        semester=sem_slug,
                        subject_code=subj_slug,
                        unit_value=clean_unit,
                        episode_plan=p_ep,
                        all_episodes=plan_items,
                        output_base_dir=output_dir,
                        voice=selected_voice,
                        rate_pct=rate_pct,
                        api_key=effective_key,
                        model=spine.locked_high_model,
                        unit_title=spine.unit_title,
                        bundle_mode=True,
                        key_label=account_choice,
                        use_strict_tier=True,
                        gap_topics=s_ep.gap_topics,
                        sliced_text_override=sliced,
                        progress_cb=lambda pct, stg, dtl, bar=pb, epn=s_ep.ep_num: bar.progress(
                            pct, text=f"EP {epn:02d} — {stg}: {dtl}"
                        ),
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
                box.success(f"All {len(spine.episodes)} lecture videos saved to `{dirs['videos']}`!")
                return True

            if asset_key == "mastery_notes":
                files, used = generate_mastery_notes(spine, base_pdf.full_text, dirs["pro"], effective_key, account_choice, status_cb=lambda m: box.info(m))
                update_manifest_asset(dirs["root"], "mastery_notes", files, used, tier="PRO", model_tier="HIGH")
            elif asset_key == "quick_notes_3p":
                files, used = generate_quick_notes_3p(spine, base_pdf.full_text, dirs["pro"], effective_key, account_choice, status_cb=lambda m: box.info(m))
                update_manifest_asset(dirs["root"], "quick_notes_3p", files, used, tier="PRO", model_tier="MEDIUM")
            elif asset_key == "question_bank":
                files, used = generate_question_bank(spine, base_pdf.full_text, dirs["pro"], effective_key, account_choice, status_cb=lambda m: box.info(m))
                update_manifest_asset(dirs["root"], "question_bank", files, used, tier="PRO", model_tier="MEDIUM")
            elif asset_key == "pyq_vault":
                files, used = generate_pyq_vault(spine, pyq_text, dirs["pro"], effective_key, account_choice, status_cb=lambda m: box.info(m))
                update_manifest_asset(dirs["root"], "pyq_vault", files, used, tier="PRO", model_tier="HIGH")
            elif asset_key == "model_sweep":
                files, used = generate_model_sweep(spine, dirs["pro"], effective_key, account_choice, status_cb=lambda m: box.info(m))
                update_manifest_asset(dirs["root"], "model_sweep", files, used, tier="PRO", model_tier="LOW")
            elif asset_key == "short_notes":
                files, used = generate_short_notes_plus(spine, base_pdf.full_text, dirs["plus"], effective_key, account_choice, status_cb=lambda m: box.info(m))
                update_manifest_asset(dirs["root"], "short_notes", files, used, tier="PLUS", model_tier="LOW")
            elif asset_key == "formulas":
                files, used = generate_formulas_plus(spine, base_pdf.full_text, dirs["plus"], effective_key, account_choice, status_cb=lambda m: box.info(m))
                update_manifest_asset(dirs["root"], "formulas", files, used, tier="PLUS", model_tier="LOW")
            elif asset_key == "flashcards":
                files, used = generate_flashcards_plus(spine, base_pdf.full_text, dirs["plus"], effective_key, account_choice, status_cb=lambda m: box.info(m))
                update_manifest_asset(dirs["root"], "flashcards", files, used, tier="PLUS", model_tier="LOW")
            else:
                return False

            names = ", ".join(f.name for f in files)
            box.success(f"Done via `{used}` → `{names}`")
            return True
        except Exception as exc:
            box.error(f"Failed: {exc}")
            return False


    # ---------------------------------------------------------------------------
    # 9-Asset Generation Checklist UI
    # ---------------------------------------------------------------------------

    st.divider()
    st.subheader("9-Asset Generation Checklist")

    manifest = _load_disk_manifest(dirs["root"])
    assets_state = manifest.get("assets", {})

    ASSET_ROWS = [
        ("lectures", "#1 Lectures (5–7 MP4s, <8 MB each)", "PRO", "HIGH", "videos/EP01.mp4 ..."),
        ("mastery_notes", "#2 Mastery Notes (15–20 pgs, SVG + traps)", "PRO", "HIGH", "pro/mastery_notes.pdf"),
        ("quick_notes_3p", "#3 3-Page Quick Notes (Formulas/Playbook/Traps)", "PRO", "MEDIUM", "pro/quick_notes_3p.pdf"),
        ("question_bank", "#4 Solved Question Bank (2M/4M/12M)", "PRO", "MEDIUM", "pro/question_bank.json + .pdf"),
        ("pyq_vault", "#5 PYQ Vault (tagged + solved)", "PRO", "HIGH", "pro/pyq_vault.json + .pdf"),
        ("model_sweep", "#6 Model Sweep (M01, M02... from #5+#4)", "PRO", "LOW", "pro/model_sweep.json + .pdf"),
        ("short_notes", "#7 Short Notes (~9 pgs, plain #FFFFFF)", "PLUS", "LOW", "plus/short_notes.pdf"),
        ("formulas", "#8 Formulas (plain #FFFFFF table only)", "PLUS", "LOW", "plus/formulas.pdf"),
        ("flashcards", "#9 Flashcards ({front, back, topic})", "PLUS", "LOW", "plus/flashcards.json"),
    ]

    clicked_key: Optional[str] = None
    status_boxes: Dict[str, object] = {}

    for key, title, tier_lbl, model_tier, out_hint in ASSET_ROWS:
        st_info = assets_state.get(key, {})
        cur_status = st_info.get("status", "pending")
        cur_model = st_info.get("model_used", "")
        badge_cls = "badge-pro" if tier_lbl == "PRO" else "badge-plus"
        done_html = f'<span class="badge-done">✓ {cur_status}</span>' if cur_status in ("done", "partial") else ""

        with st.container(border=True):
            cl, cm, cr = st.columns([4.8, 2.2, 1.8])
            with cl:
                st.markdown(
                    f'<span class="{badge_cls}">{tier_lbl}</span>'
                    f'<span class="badge-tier">{model_tier}</span>'
                    f' &nbsp;<strong>{title}</strong>{done_html}<br>'
                    f'<span style="color:#94A3B8;font-size:0.8rem"><code>{out_hint}</code>'
                    + (f' · via <code>{cur_model}</code>' if cur_model else "")
                    + '</span>',
                    unsafe_allow_html=True,
                )
            with cm:
                status_boxes[key] = st.empty()
            with cr:
                btn_lbl = "Regenerate" if cur_status == "done" else "Generate"
                disabled = spine is None or (key != "pyq_vault" and key != "model_sweep" and base_pdf is None)
                if key == "pyq_vault" and not pyq_text:
                    disabled = True
                if st.button(btn_lbl, key=f"gen_{key}", use_container_width=True, disabled=disabled):
                    clicked_key = key

    if clicked_key:
        _run_asset(clicked_key, status_boxes[clicked_key])

    if run_all_btn and spine is not None:
        overall = st.empty()
        order = [k for k, *_ in ASSET_ROWS if not (k == "pyq_vault" and not pyq_text)]
        ok_ct = 0
        for idx, key in enumerate(order, start=1):
            overall.info(f"Running bundle ({idx}/{len(order)}): `{key}`...")
            if _run_asset(key, status_boxes[key]):
                ok_ct += 1
        if ok_ct == len(order):
            overall.success(f"Full unit bundle complete ({ok_ct}/{len(order)}) in `{dirs['root']}`!")
        else:
            overall.warning(f"Bundle finished with {ok_ct}/{len(order)} assets complete. Retry any paused/failed row above.")


    # ---------------------------------------------------------------------------
    # Cloudflare R2 Upload (Optional)
    # ---------------------------------------------------------------------------

    st.divider()
    r2_ready = is_r2_configured()
    r2_c1, r2_c2 = st.columns([3.0, 1.5])
    with r2_c1:
        st.markdown(f"**Cloudflare R2 Packaging** — Bundle path: `{dirs['root']}\\manifest.json`")
        if not r2_ready:
            st.caption("Configure `R2_ENDPOINT_URL`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET_NAME` in `.env` to enable upload.")
    with r2_c2:
        if st.button("Upload Bundle to Cloudflare R2", use_container_width=True, disabled=(not r2_ready or not dirs["manifest"].exists())):
            r2_box = st.empty()
            try:
                res = upload_bundle_to_r2(dirs["root"], status_cb=lambda m: r2_box.info(m))
                r2_box.success(f"Uploaded {res['uploaded_count']} files to `{res['bucket']}/{res['prefix']}`!")
            except Exception as exc:
                r2_box.error(f"R2 upload failed: {exc}")
