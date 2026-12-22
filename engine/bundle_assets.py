"""All remaining 8 unit-bundle asset generators (Assets #2 through #9).

ONE source of truth: unit_spine.json (zero OUT_OF_SYLLABUS leakage!).
Strict 3-Tier Model Routing:
- #2 Mastery Notes (15-20 pgs, 3-4 passes)   -> HIGH_TIER (locked per unit)
- #3 3-Page Quick Notes (strictly 3 pages)   -> MEDIUM_TIER (gemini-3.8-flash)
- #4 Question Bank (2M/4M/12M JSON + PDF)    -> MEDIUM_TIER (gemini-3.8-flash)
- #5 PYQ Vault (tagged + solved JSON + PDF)  -> HIGH_TIER (locked per unit)
- #6 Model Sweep (derived from #5 + #4)      -> LOW_TIER (gemini-3.5-flash-lite -> 3.1-flash-lite)
- #7 Short Notes (~9 pgs, plain #FFFFFF)     -> LOW_TIER
- #8 Formulas (plain #FFFFFF, table only)    -> LOW_TIER
- #9 Flashcards ({front, back, topic} JSON)  -> LOW_TIER
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from .llm_planner import call_tier_structured_json
from .pdf_builder import (
    build_inline_svg_flow,
    esc,
    render_html_to_pdf,
    wrap_plus_html,
    wrap_pro_html,
)
from .syllabus_gate import UnitSpine, get_in_syllabus_text

StatusCallback = Optional[Callable[[str], None]]


# ---------------------------------------------------------------------------
# Pydantic Schemas for Bundle Assets (#2–#9)
# ---------------------------------------------------------------------------

class FormulaRow(BaseModel):
    name: str
    expression: str
    when_to_use: str = ""


class ComparisonPair(BaseModel):
    feature: str
    left: str
    right: str


class WorkedExampleBlock(BaseModel):
    title: str
    steps: List[str] = Field(default_factory=list)
    final_result: str = ""


class MasteryModuleSection(BaseModel):
    ep_num: int
    title: str
    source: str = "pdf"
    core_concepts: List[str] = Field(default_factory=list)
    formulas: List[FormulaRow] = Field(default_factory=list)
    svg_flow_steps: List[str] = Field(default_factory=list, description="3-5 concise inline SVG flowchart steps.")
    comparison_left_header: str = ""
    comparison_right_header: str = ""
    comparison_rows: List[ComparisonPair] = Field(default_factory=list)
    worked_example: Optional[WorkedExampleBlock] = None
    exam_traps: List[str] = Field(default_factory=list)


class _MasteryPassOverview(BaseModel):
    war_map_summary: str
    war_map_flow: List[str] = Field(default_factory=list)
    master_formulas: List[FormulaRow] = Field(default_factory=list)


class _MasteryPassModules(BaseModel):
    modules: List[MasteryModuleSection]


class RevisionMatrixRow(BaseModel):
    topic: str
    key_rule: str
    common_trap: str
    likely_marks: str = "4M"


class AnswerSkeleton(BaseModel):
    mark_tier: str = Field(..., description="'2M', '4M', or '12M'")
    target_structure: List[str] = Field(default_factory=list)
    sample_prompt: str = ""


class _MasteryPassRevision(BaseModel):
    revision_matrix: List[RevisionMatrixRow] = Field(default_factory=list)
    answer_skeletons: List[AnswerSkeleton] = Field(default_factory=list)


class QuickNotes3P(BaseModel):
    # Page 1: Core Formula Sheet
    formulas: List[FormulaRow] = Field(default_factory=list)
    # Page 2: Solving-Method Playbook
    playbook_steps: List[WorkedExampleBlock] = Field(default_factory=list)
    # Page 3: Exam Traps & Fast Checks
    exam_traps: List[str] = Field(default_factory=list)
    fast_checks: List[str] = Field(default_factory=list)


class QBankItem(BaseModel):
    qid: str
    topic: str
    difficulty: str = "Medium"
    question: str
    answer: str
    source: str = "pdf"


class QuestionBankData(BaseModel):
    tier_2m: List[QBankItem] = Field(default_factory=list)
    tier_4m: List[QBankItem] = Field(default_factory=list)
    tier_12m: List[QBankItem] = Field(default_factory=list)


class PYQItem(BaseModel):
    session: str = Field(..., description="Exam session e.g. '2025 Nov', '2025 May', '2024 Nov'.")
    marks: str = Field(..., description="'2M', '4M', '8M', or '12M'.")
    topic: str
    question: str
    solved_answer: str
    in_syllabus: bool = True


class PYQVaultData(BaseModel):
    questions: List[PYQItem] = Field(default_factory=list)
    filtered_out_notes: str = ""


class ModelSweepItem(BaseModel):
    model_id: str = Field(..., description="'M01', 'M02', ...")
    model_name: str
    marks: str = Field(..., description="e.g. '4M' or '12M'")
    topic: str
    signature_question: str
    key_steps: List[str] = Field(default_factory=list)


class ModelSweepData(BaseModel):
    models: List[ModelSweepItem] = Field(default_factory=list)


class ShortNoteSection(BaseModel):
    heading: str
    bullets: List[str] = Field(default_factory=list)


class ShortNotesData(BaseModel):
    sections: List[ShortNoteSection] = Field(default_factory=list)


class FormulasOnlyData(BaseModel):
    formulas: List[FormulaRow] = Field(default_factory=list)


class FlashcardItem(BaseModel):
    front: str
    back: str
    topic: str


class FlashcardsData(BaseModel):
    cards: List[FlashcardItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def _spine_summary_text(spine: UnitSpine) -> str:
    eps = "\n".join(
        f"  EP {e.ep_num:02d} [{e.source}]: {e.title} ({e.pdf_pages}) — {e.scope_summary}"
        + (f" | GAP_TOPICS(ai_synthesized): {', '.join(e.gap_topics)}" if e.gap_topics else "")
        for e in spine.episodes
    )
    gaps = "\n".join(f"  - {g.topic} (EP {g.assigned_ep_num:02d}, ai_synthesized)" for g in spine.syllabus_gaps) or "  None"
    return (
        f"UNIT: {spine.unit_title} ({spine.semester} · {spine.subject_code} · {spine.unit_tag})\n"
        f"IN_SYLLABUS PAGES: {spine.in_syllabus_pages}\n"
        f"OUT_OF_SYLLABUS PAGES (HARD-DROPPED): {spine.out_of_syllabus_pages}\n"
        f"EPISODES:\n{eps}\n"
        f"SYLLABUS GAPS (synthesize accurately & tag ai_synthesized):\n{gaps}\n"
        f"OFFICIAL SYLLABUS:\n{spine.official_syllabus_text}"
    )


def _gap_badge_html(source: str) -> str:
    if source in ("ai_synthesized", "mixed"):
        return '<span class="gap-badge">ai_synthesized</span>'
    return ""


# ---------------------------------------------------------------------------
# #2 Mastery Notes (HIGH_TIER, 3–4 passes, 15–20 pages editorial Pro PDF)
# ---------------------------------------------------------------------------

def generate_mastery_notes(
    spine: UnitSpine,
    base_pdf_text: str,
    pro_dir: Path,
    api_key: str,
    key_label: str,
    status_cb: StatusCallback = None,
) -> Tuple[List[Path], str]:
    safe_text = get_in_syllabus_text(base_pdf_text, spine)
    spine_ctx = _spine_summary_text(spine)
    models_used: List[str] = []

    def _track(m: str) -> None:
        if m not in models_used:
            models_used.append(m)

    # Pass 1: War Map & Master Formula Table
    if status_cb:
        status_cb("Mastery Notes pass 1/4: Unit War Map & Formula Table (HIGH_TIER)...")
    ov, m1 = call_tier_structured_json(
        api_key=api_key, tier="HIGH", locked_high_model=spine.locked_high_model, key_label=key_label,
        system_prompt="Create Pg 1 Unit War Map & Master Formula Table strictly from IN_SYLLABUS content + synthesize any SYLLABUS_GAP topics accurately. Crisp editorial style, zero bloat.",
        user_prompt=f"{spine_ctx}\n\n=== IN_SYLLABUS SOURCE ===\n{safe_text[:18000]}",
        schema_cls=_MasteryPassOverview, status_cb=status_cb,
    )
    _track(m1)

    # Pass 2 & Pass 3: Episode Modules (split into two halves to stay crisp & inside 8192 tokens)
    eps = spine.episodes
    mid = max(1, (len(eps) + 1) // 2)
    all_modules: List[MasteryModuleSection] = []
    for pass_idx, chunk in enumerate((eps[:mid], eps[mid:]), start=2):
        if not chunk:
            continue
        if status_cb:
            status_cb(f"Mastery Notes pass {pass_idx}/4: Deep Modules EP {chunk[0].ep_num:02d}–{chunk[-1].ep_num:02d} (HIGH_TIER)...")
        ep_desc = "\n".join(f"EP {e.ep_num:02d} [{e.source}]: {e.title} — {e.scope_summary} | gaps={e.gap_topics}" for e in chunk)
        mod_res, mp = call_tier_structured_json(
            api_key=api_key, tier="HIGH", locked_high_model=spine.locked_high_model, key_label=key_label,
            system_prompt=(
                "Write concise, high-signal Mastery Notes modules (~2.5 print pages per episode, total unit 15-20 pgs MAX — ZERO 40-page bloat!). "
                "For each episode include: core concepts, boxed formulas, 3-5 step inline `svg_flow_steps`, comparison table rows, 1 worked step-by-step example, and exam traps. "
                "For SYLLABUS_GAP topics, synthesize accurate university-level content and keep `source='ai_synthesized'` or `'mixed'`."
            ),
            user_prompt=f"{spine_ctx}\n\nTARGET MODULES FOR THIS PASS:\n{ep_desc}\n\n=== IN_SYLLABUS SOURCE ===\n{safe_text[:20000]}",
            schema_cls=_MasteryPassModules, status_cb=status_cb,
        )
        _track(mp)
        all_modules.extend(mod_res.modules)

    # Pass 4: Revision Matrix + 2M/4M/12M Exam Answer Skeleton
    if status_cb:
        status_cb("Mastery Notes pass 4/4: Revision Matrix & 2M/4M/12M Answer Skeleton (HIGH_TIER)...")
    rev, m4 = call_tier_structured_json(
        api_key=api_key, tier="HIGH", locked_high_model=spine.locked_high_model, key_label=key_label,
        system_prompt="Build a tight High-Speed Revision Matrix + 2M/4M/12M Exam Answer Skeleton strictly for this unit's syllabus. Concise editorial tone.",
        user_prompt=spine_ctx,
        schema_cls=_MasteryPassRevision, status_cb=status_cb,
    )
    _track(m4)

    # Build Pro Editorial HTML
    parts: List[str] = []
    # Pg 1: War Map & Formula Table
    parts.append('<h2 class="sec-head">Unit War Map &amp; Master Formula Table</h2>')
    parts.append(f"<p>{esc(ov.war_map_summary)}</p>")
    parts.append(build_inline_svg_flow(ov.war_map_flow))
    if ov.master_formulas:
        rows = "".join(
            f"<tr><td><strong>{esc(f.name)}</strong></td><td><code>{esc(f.expression)}</code></td><td>{esc(f.when_to_use)}</td></tr>"
            for f in ov.master_formulas
        )
        parts.append(f"<table><tr><th>Concept / Formula</th><th>Expression</th><th>When to Use</th></tr>{rows}</table>")
    if spine.syllabus_gaps:
        gap_li = "".join(f"<li>{esc(g.topic)} (EP {g.assigned_ep_num:02d}) {_gap_badge_html('ai_synthesized')}</li>" for g in spine.syllabus_gaps)
        parts.append(f'<div class="example-box"><strong>Syllabus Gap Coverage (spot-check recommended):</strong><ul>{gap_li}</ul></div>')

    # Pgs 2–16: Episode Modules
    for mod in all_modules:
        parts.append('<div class="page-break"></div>')
        parts.append(f'<h2 class="sec-head">EP {mod.ep_num:02d}: {esc(mod.title)} {_gap_badge_html(mod.source)}</h2>')
        if mod.svg_flow_steps:
            parts.append(build_inline_svg_flow(mod.svg_flow_steps))
        if mod.core_concepts:
            parts.append("<h3>Core Concepts</h3><ul>" + "".join(f"<li>{esc(c)}</li>" for c in mod.core_concepts) + "</ul>")
        for f in mod.formulas:
            parts.append(f'<div class="formula-box"><strong>{esc(f.name)}:</strong> {esc(f.expression)}' + (f' <span style="color:#475569">({esc(f.when_to_use)})</span>' if f.when_to_use else "") + "</div>")
        if mod.comparison_rows:
            lh = esc(mod.comparison_left_header or "Column A")
            rh = esc(mod.comparison_right_header or "Column B")
            crows = "".join(f"<tr><td><strong>{esc(r.feature)}</strong></td><td>{esc(r.left)}</td><td>{esc(r.right)}</td></tr>" for r in mod.comparison_rows)
            parts.append(f"<h3>Key Comparison</h3><table><tr><th>Feature</th><th>{lh}</th><th>{rh}</th></tr>{crows}</table>")
        if mod.worked_example:
            we = mod.worked_example
            sli = "".join(f"<li>{esc(s)}</li>" for s in we.steps)
            parts.append(f'<div class="example-box"><strong>Worked Example — {esc(we.title)}</strong><ul>{sli}</ul><p><strong>Result:</strong> {esc(we.final_result)}</p></div>')
        if mod.exam_traps:
            tli = "".join(f"<li>{esc(t)}</li>" for t in mod.exam_traps)
            parts.append(f'<div class="trap-box"><strong>Exam Traps</strong><ul>{tli}</ul></div>')

    # Pgs 17–20: Revision Matrix + 2M/4M/12M Skeleton
    parts.append('<div class="page-break"></div>')
    parts.append('<h2 class="sec-head">High-Speed Revision Matrix</h2>')
    rm_rows = "".join(
        f"<tr><td><strong>{esc(r.topic)}</strong></td><td>{esc(r.key_rule)}</td><td>{esc(r.common_trap)}</td><td><span class='mark-badge'>{esc(r.likely_marks)}</span></td></tr>"
        for r in rev.revision_matrix
    )
    parts.append(f"<table><tr><th>Topic</th><th>Key Rule / Formula</th><th>Common Trap</th><th>Marks</th></tr>{rm_rows}</table>")

    parts.append('<div class="page-break"></div>')
    parts.append('<h2 class="sec-head">2M / 4M / 12M Exam Answer Skeleton</h2>')
    for sk in rev.answer_skeletons:
        sli = "".join(f"<li>{esc(s)}</li>" for s in sk.target_structure)
        parts.append(f'<div class="q-card"><div class="q-head"><span class="mark-badge">{esc(sk.mark_tier)}</span>{esc(sk.sample_prompt)}</div><ul>{sli}</ul></div>')

    html = wrap_pro_html(
        title=f"{spine.unit_title} — Mastery Notes",
        subtitle=f"{spine.semester} · {spine.subject_code} · {spine.unit_tag} · Model: {', '.join(models_used)}",
        eyebrow="KTR CORΞBOOK  ·  PRO TIER  ·  ASSET #2",
        body_html="\n".join(parts),
    )
    out_path, _, _ = render_html_to_pdf(html, pro_dir / "mastery_notes.pdf")
    return [out_path], ", ".join(models_used)


# ---------------------------------------------------------------------------
# #3 3-Page Quick Notes (MEDIUM_TIER, strictly 3 pages!)
# ---------------------------------------------------------------------------

def generate_quick_notes_3p(
    spine: UnitSpine,
    base_pdf_text: str,
    pro_dir: Path,
    api_key: str,
    key_label: str,
    status_cb: StatusCallback = None,
) -> Tuple[List[Path], str]:
    safe_text = get_in_syllabus_text(base_pdf_text, spine)
    if status_cb:
        status_cb("Generating #3 3-Page Quick Notes (MEDIUM_TIER: gemini-3.8-flash)...")
    data, used = call_tier_structured_json(
        api_key=api_key, tier="MEDIUM", key_label=key_label,
        system_prompt="Generate strictly 3-page Quick Notes: (1) Core Formula Sheet, (2) Solving-Method Playbook (3-5 concise worked patterns), (3) Exam Traps & Fast Checks. Strictly IN_SYLLABUS only.",
        user_prompt=f"{_spine_summary_text(spine)}\n\n=== IN_SYLLABUS SOURCE ===\n{safe_text[:18000]}",
        schema_cls=QuickNotes3P, status_cb=status_cb,
    )
    f_rows = "".join(f"<tr><td><strong>{esc(f.name)}</strong></td><td><code>{esc(f.expression)}</code></td><td>{esc(f.when_to_use)}</td></tr>" for f in data.formulas)
    pb_html = "".join(
        f'<div class="example-box"><strong>{esc(p.title)}</strong><ul>' + "".join(f"<li>{esc(s)}</li>" for s in p.steps) + f'</ul><p><strong>Check:</strong> {esc(p.final_result)}</p></div>'
        for p in data.playbook_steps
    )
    tr_html = "".join(f"<li>{esc(t)}</li>" for t in data.exam_traps)
    fc_html = "".join(f"<li>{esc(c)}</li>" for c in data.fast_checks)

    body = (
        '<h2 class="sec-head">Page 1 — Core Formula Sheet</h2>'
        f"<table><tr><th>Formula / Term</th><th>Expression</th><th>Use</th></tr>{f_rows}</table>"
        '<div class="page-break"></div>'
        '<h2 class="sec-head">Page 2 — Solving-Method Playbook</h2>'
        f"{pb_html}"
        '<div class="page-break"></div>'
        '<h2 class="sec-head">Page 3 — Exam Traps &amp; Fast Checks</h2>'
        f'<div class="trap-box"><strong>Top Exam Traps</strong><ul>{tr_html}</ul></div>'
        f'<div class="example-box"><strong>Last-Minute Fast Checks</strong><ul>{fc_html}</ul></div>'
    )
    html = wrap_pro_html(
        title=f"{spine.unit_title} — 3-Page Quick Notes",
        subtitle=f"{spine.semester} · {spine.subject_code} · {spine.unit_tag} · Model: {used}",
        eyebrow="KTR CORΞBOOK  ·  PRO TIER  ·  ASSET #3",
        body_html=body,
    )
    out_path, _, _ = render_html_to_pdf(html, pro_dir / "quick_notes_3p.pdf")
    return [out_path], used


# ---------------------------------------------------------------------------
# #4 Question Bank (MEDIUM_TIER, JSON + PDF grouped 2M / 4M / 12M)
# ---------------------------------------------------------------------------

def generate_question_bank(
    spine: UnitSpine,
    base_pdf_text: str,
    pro_dir: Path,
    api_key: str,
    key_label: str,
    status_cb: StatusCallback = None,
) -> Tuple[List[Path], str]:
    safe_text = get_in_syllabus_text(base_pdf_text, spine)
    if status_cb:
        status_cb("Generating #4 Solved Question Bank 2M/4M/12M (MEDIUM_TIER: gemini-3.8-flash)...")
    data, used = call_tier_structured_json(
        api_key=api_key, tier="MEDIUM", key_label=key_label,
        system_prompt="Build a strictly IN_SYLLABUS solved Question Bank grouped into `tier_2m` (8-10 Qs), `tier_4m` (6-8 Qs), and `tier_12m` (4-5 Qs). Tag each with `topic`, `difficulty` ('Easy'|'Medium'|'Hard'), and `source` ('pdf' or 'ai_synthesized' for gap topics).",
        user_prompt=f"{_spine_summary_text(spine)}\n\n=== IN_SYLLABUS SOURCE ===\n{safe_text[:18000]}",
        schema_cls=QuestionBankData, status_cb=status_cb,
    )
    pro_dir.mkdir(parents=True, exist_ok=True)
    json_path = pro_dir / "question_bank.json"
    json_path.write_text(data.model_dump_json(indent=2), encoding="utf-8")

    sections = []
    for label, items in (("2M Short Questions", data.tier_2m), ("4M Analytical Questions", data.tier_4m), ("12M Long University Questions", data.tier_12m)):
        cards = "".join(
            f'<div class="q-card"><div class="q-head"><span class="mark-badge">{esc(q.qid)}</span>{esc(q.question)}'
            f'<span class="diff-badge">{esc(q.difficulty)}</span>{_gap_badge_html(q.source)}</div>'
            f'<div class="q-ans"><strong>Topic:</strong> {esc(q.topic)}<br>{esc(q.answer)}</div></div>'
            for q in items
        )
        sections.append(f'<h2 class="sec-head">{esc(label)}</h2>{cards}')
    html = wrap_pro_html(
        title=f"{spine.unit_title} — Solved Question Bank",
        subtitle=f"{spine.semester} · {spine.subject_code} · {spine.unit_tag} · Model: {used}",
        eyebrow="KTR CORΞBOOK  ·  PRO TIER  ·  ASSET #4",
        body_html="\n".join(sections),
    )
    pdf_path, _, _ = render_html_to_pdf(html, pro_dir / "question_bank.pdf")
    return [json_path, pdf_path], used


# ---------------------------------------------------------------------------
# #5 PYQ Vault (HIGH_TIER, tagged by exam session + solved)
# ---------------------------------------------------------------------------

def generate_pyq_vault(
    spine: UnitSpine,
    pyq_text: str,
    pro_dir: Path,
    api_key: str,
    key_label: str,
    status_cb: StatusCallback = None,
) -> Tuple[List[Path], str]:
    if not (pyq_text or "").strip():
        raise ValueError("Upload at least one Past Year Question Paper (PYQ) PDF/TXT to generate #5 PYQ Vault.")
    if status_cb:
        status_cb("Generating #5 PYQ Vault (HIGH_TIER)...")
    data, used = call_tier_structured_json(
        api_key=api_key, tier="HIGH", locked_high_model=spine.locked_high_model, key_label=key_label,
        system_prompt=(
            "Parse the uploaded Past Year Question Papers (PYQs). Keep ONLY questions belonging strictly to this unit's Official Syllabus. "
            "Tag every kept question with its exam `session` (e.g., '2025 Nov', '2025 May', '2024 Nov'), `marks`, `topic`, and write a complete exam-ready `solved_answer`. "
            "Briefly summarize skipped off-unit questions in `filtered_out_notes`."
        ),
        user_prompt=f"{_spine_summary_text(spine)}\n\n=== UPLOADED PYQ PAPERS ===\n{pyq_text[:24000]}",
        schema_cls=PYQVaultData, status_cb=status_cb,
    )
    pro_dir.mkdir(parents=True, exist_ok=True)
    json_path = pro_dir / "pyq_vault.json"
    json_path.write_text(data.model_dump_json(indent=2), encoding="utf-8")

    cards = "".join(
        f'<div class="q-card"><div class="q-head"><span class="mark-badge">{esc(q.session)} · {esc(q.marks)}</span>{esc(q.question)}</div>'
        f'<div class="q-ans"><strong>Topic:</strong> {esc(q.topic)}<br>{esc(q.solved_answer)}</div></div>'
        for q in data.questions if q.in_syllabus
    )
    note = f'<div class="example-box"><strong>Syllabus Filter Log:</strong> {esc(data.filtered_out_notes)}</div>' if data.filtered_out_notes else ""
    html = wrap_pro_html(
        title=f"{spine.unit_title} — Solved PYQ Vault",
        subtitle=f"{spine.semester} · {spine.subject_code} · {spine.unit_tag} · Model: {used}",
        eyebrow="KTR CORΞBOOK  ·  PRO TIER  ·  ASSET #5",
        body_html=note + cards,
    )
    pdf_path, _, _ = render_html_to_pdf(html, pro_dir / "pyq_vault.pdf")
    return [json_path, pdf_path], used


# ---------------------------------------------------------------------------
# #6 Model Sweep (LOW_TIER, derived directly from #5 PYQ Vault + #4 Q-Bank)
# ---------------------------------------------------------------------------

def generate_model_sweep(
    spine: UnitSpine,
    pro_dir: Path,
    api_key: str,
    key_label: str,
    status_cb: StatusCallback = None,
) -> Tuple[List[Path], str]:
    qb_path = pro_dir / "question_bank.json"
    pyq_path = pro_dir / "pyq_vault.json"
    qb_txt = qb_path.read_text(encoding="utf-8")[:14000] if qb_path.exists() else "(Question Bank not generated yet)"
    pyq_txt = pyq_path.read_text(encoding="utf-8")[:14000] if pyq_path.exists() else "(No PYQ Vault uploaded)"

    if status_cb:
        status_cb("Generating #6 Model Sweep from #5 PYQ Vault + #4 Question Bank (LOW_TIER)...")
    data, used = call_tier_structured_json(
        api_key=api_key, tier="LOW", key_label=key_label,
        system_prompt="Cluster all questions from the PYQ Vault and Question Bank into distinct exam models. Emit 1 signature question per model: M01, M02, ... with mark badge ('4M' or '12M'), topic, signature question, and 3-5 solving key_steps.",
        user_prompt=f"{_spine_summary_text(spine)}\n\n=== QUESTION BANK ===\n{qb_txt}\n\n=== PYQ VAULT ===\n{pyq_txt}",
        schema_cls=ModelSweepData, status_cb=status_cb,
    )
    pro_dir.mkdir(parents=True, exist_ok=True)
    json_path = pro_dir / "model_sweep.json"
    json_path.write_text(data.model_dump_json(indent=2), encoding="utf-8")

    cards = "".join(
        f'<div class="q-card"><div class="q-head"><span class="mark-badge">{esc(m.model_id)} · {esc(m.marks)}</span>{esc(m.model_name)}</div>'
        f'<p><strong>Signature Question:</strong> {esc(m.signature_question)}</p>'
        f'<ul>' + "".join(f"<li>{esc(s)}</li>" for s in m.key_steps) + '</ul></div>'
        for m in data.models
    )
    html = wrap_pro_html(
        title=f"{spine.unit_title} — Model Sweep",
        subtitle=f"{spine.semester} · {spine.subject_code} · {spine.unit_tag} · Model: {used}",
        eyebrow="KTR CORΞBOOK  ·  PRO TIER  ·  ASSET #6",
        body_html=cards,
    )
    pdf_path, _, _ = render_html_to_pdf(html, pro_dir / "model_sweep.pdf")
    return [json_path, pdf_path], used


# ---------------------------------------------------------------------------
# #7 Short Notes (PLUS TIER, LOW_TIER, plain #FFFFFF, ~9 pages, zero SVG/traps)
# ---------------------------------------------------------------------------

def generate_short_notes_plus(
    spine: UnitSpine,
    base_pdf_text: str,
    plus_dir: Path,
    api_key: str,
    key_label: str,
    status_cb: StatusCallback = None,
) -> Tuple[List[Path], str]:
    safe_text = get_in_syllabus_text(base_pdf_text, spine)
    if status_cb:
        status_cb("Generating #7 Plus Short Notes — plain white ~9 pages (LOW_TIER)...")
    data, used = call_tier_structured_json(
        api_key=api_key, tier="LOW", key_label=key_label,
        system_prompt="Write simple, clean Short Notes (plain headings + bullet points, target ~9 print pages total) strictly from IN_SYLLABUS content + SYLLABUS_GAP topics. NO trap boxes, NO editorial fluff, NO diagrams.",
        user_prompt=f"{_spine_summary_text(spine)}\n\n=== IN_SYLLABUS SOURCE ===\n{safe_text[:20000]}",
        schema_cls=ShortNotesData, status_cb=status_cb,
    )
    body = "".join(
        f"<h2>{esc(sec.heading)}</h2><ul>" + "".join(f"<li>{esc(b)}</li>" for b in sec.bullets) + "</ul>"
        for sec in data.sections
    )
    html = wrap_plus_html(
        title=f"{spine.unit_title} — Short Notes",
        subtitle=f"{spine.semester} | {spine.subject_code} | {spine.unit_tag} | Plus Edition",
        body_html=body,
    )
    out_path, _, _ = render_html_to_pdf(html, plus_dir / "short_notes.pdf")
    return [out_path], used


# ---------------------------------------------------------------------------
# #8 Formulas (PLUS TIER, LOW_TIER, plain #FFFFFF formula-only table)
# ---------------------------------------------------------------------------

def generate_formulas_plus(
    spine: UnitSpine,
    base_pdf_text: str,
    plus_dir: Path,
    api_key: str,
    key_label: str,
    status_cb: StatusCallback = None,
) -> Tuple[List[Path], str]:
    safe_text = get_in_syllabus_text(base_pdf_text, spine)
    if status_cb:
        status_cb("Generating #8 Plus Formulas Sheet — plain white table only (LOW_TIER)...")
    data, used = call_tier_structured_json(
        api_key=api_key, tier="LOW", key_label=key_label,
        system_prompt="Extract a clean formula/key-relation-ONLY list strictly from IN_SYLLABUS content. NO solving playbooks, NO exam traps.",
        user_prompt=f"{_spine_summary_text(spine)}\n\n=== IN_SYLLABUS SOURCE ===\n{safe_text[:18000]}",
        schema_cls=FormulasOnlyData, status_cb=status_cb,
    )
    rows = "".join(f"<tr><td>{esc(f.name)}</td><td>{esc(f.expression)}</td></tr>" for f in data.formulas)
    body = f"<table><tr><th>Name</th><th>Formula / Core Relation</th></tr>{rows}</table>"
    html = wrap_plus_html(
        title=f"{spine.unit_title} — Formulas",
        subtitle=f"{spine.semester} | {spine.subject_code} | {spine.unit_tag} | Plus Edition",
        body_html=body,
    )
    out_path, _, _ = render_html_to_pdf(html, plus_dir / "formulas.pdf")
    return [out_path], used


# ---------------------------------------------------------------------------
# #9 Flashcards (PLUS TIER, LOW_TIER, {front, back, topic} JSON)
# ---------------------------------------------------------------------------

def generate_flashcards_plus(
    spine: UnitSpine,
    base_pdf_text: str,
    plus_dir: Path,
    api_key: str,
    key_label: str,
    status_cb: StatusCallback = None,
) -> Tuple[List[Path], str]:
    safe_text = get_in_syllabus_text(base_pdf_text, spine)
    if status_cb:
        status_cb("Generating #9 Plus Flashcards JSON (LOW_TIER)...")
    data, used = call_tier_structured_json(
        api_key=api_key, tier="LOW", key_label=key_label,
        system_prompt="Create 25 to 35 concise flip-card flashcards `{front, back, topic}` covering key terms, definitions, contrasts, and formulas strictly from IN_SYLLABUS content + SYLLABUS_GAP topics.",
        user_prompt=f"{_spine_summary_text(spine)}\n\n=== IN_SYLLABUS SOURCE ===\n{safe_text[:18000]}",
        schema_cls=FlashcardsData, status_cb=status_cb,
    )
    plus_dir.mkdir(parents=True, exist_ok=True)
    out_path = plus_dir / "flashcards.json"
    out_path.write_text(data.model_dump_json(indent=2), encoding="utf-8")
    return [out_path], used
