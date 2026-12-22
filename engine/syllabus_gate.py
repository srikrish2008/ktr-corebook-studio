"""Strict Syllabus Gatekeeper & unit_spine.json builder (HIGH_TIER)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, Field

from .config import MAX_EPISODES, MIN_EPISODES, fix_math_spelling
from .llm_planner import EpisodePlanItem, call_tier_structured_json
from .pdf_extractor import slice_pdf_pages

StatusCallback = Optional[Callable[[str], None]]


class PageClassification(BaseModel):
    page_num: int = Field(..., ge=1)
    status: Literal["IN_SYLLABUS", "OUT_OF_SYLLABUS", "SYLLABUS_GAP"]
    topic_label: str = Field(default="")
    reason: str = Field(default="")


class SyllabusGapItem(BaseModel):
    topic: str = Field(..., description="Syllabus topic missing from the base PDF/PPT.")
    syllabus_line: str = Field(default="", description="Exact matching phrase from the official syllabus.")
    assigned_ep_num: int = Field(default=1, ge=1, le=10)
    source: Literal["ai_synthesized"] = "ai_synthesized"


class SpineEpisode(BaseModel):
    ep_num: int = Field(..., ge=1, le=10)
    title: str
    pdf_pages: str = Field(default="", description="Human-readable page slice, e.g., 'Pages 1-12'.")
    in_syllabus_pages: List[int] = Field(
        default_factory=list,
        description="ONLY IN_SYLLABUS page numbers belonging to this episode (zero OUT_OF_SYLLABUS pages).",
    )
    scope_summary: str
    key_terms: List[str] = Field(default_factory=list)
    gap_topics: List[str] = Field(
        default_factory=list,
        description="Any SYLLABUS_GAP topics assigned to this episode for ai_synthesized coverage.",
    )
    source: Literal["pdf", "ai_synthesized", "mixed"] = "pdf"
    forbidden_topics: List[str] = Field(
        default_factory=list,
        description="Auto-populated list of all OTHER episodes' topics to prevent topic bleed.",
    )


class _SpineLLMOutput(BaseModel):
    unit_title: str
    page_classifications: List[PageClassification] = Field(default_factory=list)
    syllabus_gaps: List[SyllabusGapItem] = Field(default_factory=list)
    episodes: List[SpineEpisode]


class UnitSpine(BaseModel):
    unit_title: str
    semester: str
    subject_code: str
    unit_tag: str
    locked_high_model: str
    used_model: str
    official_syllabus_text: str
    base_material_name: str = ""
    page_classifications: List[PageClassification] = Field(default_factory=list)
    in_syllabus_pages: List[int] = Field(default_factory=list)
    out_of_syllabus_pages: List[int] = Field(default_factory=list)
    syllabus_gaps: List[SyllabusGapItem] = Field(default_factory=list)
    episodes: List[SpineEpisode] = Field(default_factory=list)

    @property
    def total_episodes(self) -> int:
        return len(self.episodes)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "UnitSpine":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


SPINE_SYSTEM_PROMPT = f"""You are a strict university Syllabus Gatekeeper building `unit_spine.json` for KTR CORΞBOOK.

STRICT RULES (ZERO EXCEPTIONS):
1. Compare EVERY page/topic of the Base Learning Material against the Official Syllabus Text.
2. Classify each page in `page_classifications`:
   - `IN_SYLLABUS`: Page teaches a topic required by the Official Syllabus.
   - `OUT_OF_SYLLABUS`: Extra/unrelated/filler page (hard-dropped from all downstream assets!).
   - `SYLLABUS_GAP`: Syllabus topic missing from Base Material (also add to `syllabus_gaps` with `source: "ai_synthesized"`).
3. Split all `IN_SYLLABUS` content + `SYLLABUS_GAP` topics naturally into **{MIN_EPISODES} to {MAX_EPISODES} cohesive, non-overlapping episodes** (merge thin sub-topics).
4. Each episode's `in_syllabus_pages` MUST contain ONLY `IN_SYLLABUS` page numbers. Set `pdf_pages` cleanly (e.g., "Pages 4-11").
5. Keep ALL JSON string fields ultra-concise so output stays well under the token limit:
   - `topic_label`: 2–5 words max.
   - `reason`: leave empty `""` unless `OUT_OF_SYLLABUS` (then <= 6 words).
   - `scope_summary`: <= 16 words.
   - `syllabus_line`: <= 12 words.
   - `key_terms`: <= 8 short terms per episode.
   - `forbidden_topics`: leave empty `[]` (auto-populated in Python).
6. If an episode has `gap_topics`: set `source` to `"ai_synthesized"` or `"mixed"`; otherwise `"pdf"`.
7. Return complete, valid JSON matching `_SpineLLMOutput` only."""


def _populate_forbidden_and_sanitize(
    raw: _SpineLLMOutput,
    semester: str,
    subject_code: str,
    unit_tag: str,
    locked_high_model: str,
    used_model: str,
    official_syllabus_text: str,
    base_material_name: str,
) -> UnitSpine:
    """Hard-enforce zero OUT_OF_SYLLABUS leakage and auto-populate FORBIDDEN_TOPICS per episode."""
    in_pages: Set[int] = set()
    out_pages: Set[int] = set()
    for pc in raw.page_classifications:
        if pc.status == "IN_SYLLABUS":
            in_pages.add(pc.page_num)
        elif pc.status == "OUT_OF_SYLLABUS":
            out_pages.add(pc.page_num)
    # Remove any ambiguity — OUT_OF_SYLLABUS wins if somehow listed in both
    in_pages -= out_pages

    episodes = list(raw.episodes[:MAX_EPISODES])
    for idx, ep in enumerate(episodes, start=1):
        ep.ep_num = idx
        ep.title = fix_math_spelling(ep.title.strip())
        ep.scope_summary = fix_math_spelling(ep.scope_summary.strip())
        ep.key_terms = [fix_math_spelling(t.strip()) for t in ep.key_terms if t.strip()]
        # Hard-drop OUT_OF_SYLLABUS page numbers from every episode
        ep.in_syllabus_pages = sorted(p for p in set(ep.in_syllabus_pages) if p not in out_pages)
        if ep.in_syllabus_pages and not ep.pdf_pages:
            ep.pdf_pages = f"Pages {ep.in_syllabus_pages[0]}-{ep.in_syllabus_pages[-1]}"
        if ep.gap_topics:
            ep.source = "mixed" if ep.in_syllabus_pages else "ai_synthesized"
        else:
            ep.source = "pdf"

    # Assign any syllabus gaps to episodes cleanly
    gaps: List[SyllabusGapItem] = []
    for g in raw.syllabus_gaps:
        ep_n = max(1, min(len(episodes) or 1, int(g.assigned_ep_num)))
        gaps.append(
            SyllabusGapItem(
                topic=fix_math_spelling(g.topic.strip()),
                syllabus_line=fix_math_spelling(g.syllabus_line.strip()),
                assigned_ep_num=ep_n,
                source="ai_synthesized",
            )
        )
        if episodes:
            target_ep = episodes[ep_n - 1]
            if g.topic.strip() and g.topic.strip() not in target_ep.gap_topics:
                target_ep.gap_topics.append(fix_math_spelling(g.topic.strip()))
                target_ep.source = "mixed" if target_ep.in_syllabus_pages else "ai_synthesized"

    # Auto-populate explicit FORBIDDEN_TOPICS per episode
    for ep in episodes:
        ep.forbidden_topics = [
            f"EP {o.ep_num:02d}: {o.title} — {o.scope_summary}"
            for o in episodes
            if o.ep_num != ep.ep_num
        ]

    # Collect union of all surviving IN_SYLLABUS pages across episodes too
    for ep in episodes:
        in_pages.update(ep.in_syllabus_pages)
    in_pages -= out_pages

    return UnitSpine(
        unit_title=fix_math_spelling(raw.unit_title.strip()),
        semester=semester,
        subject_code=subject_code,
        unit_tag=unit_tag,
        locked_high_model=locked_high_model,
        used_model=used_model,
        official_syllabus_text=official_syllabus_text.strip(),
        base_material_name=base_material_name,
        page_classifications=raw.page_classifications,
        in_syllabus_pages=sorted(in_pages),
        out_of_syllabus_pages=sorted(out_pages),
        syllabus_gaps=gaps,
        episodes=episodes,
    )


def build_unit_spine(
    official_syllabus_text: str,
    base_pdf_text: str,
    semester: str,
    subject_code: str,
    unit_tag: str,
    api_key: str,
    locked_high_model: str,
    key_label: str = "Key 1",
    base_material_name: str = "base_material.pdf",
    status_cb: StatusCallback = None,
) -> UnitSpine:
    """Build strict unit_spine.json using HIGH_TIER (locked per unit)."""
    if not (official_syllabus_text or "").strip():
        raise ValueError("Official Syllabus Text is required before building unit_spine.json.")
    if status_cb:
        status_cb(f"Building unit_spine.json via HIGH_TIER ({locked_high_model}) on {key_label}...")

    user_prompt = (
        f"CONTEXT:\n"
        f"- Semester: {semester}\n"
        f"- Subject Code: {subject_code}\n"
        f"- Unit: {unit_tag}\n"
        f"- Base Material: {base_material_name}\n\n"
        f"=== OFFICIAL SYLLABUS (AUTHORITATIVE CONTRACT) ===\n"
        f"{official_syllabus_text.strip()}\n"
        f"=== END OFFICIAL SYLLABUS ===\n\n"
        f"=== BASE LEARNING MATERIAL (CLASSIFY EVERY PAGE) ===\n"
        f"{base_pdf_text.strip()}\n"
        f"=== END BASE LEARNING MATERIAL ==="
    )

    raw_out, used_model = call_tier_structured_json(
        api_key=api_key,
        tier="HIGH",
        locked_high_model=locked_high_model,
        key_label=key_label,
        system_prompt=SPINE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema_cls=_SpineLLMOutput,
        max_output_tokens=16384,
        status_cb=status_cb,
    )

    spine = _populate_forbidden_and_sanitize(
        raw=raw_out,
        semester=semester,
        subject_code=subject_code,
        unit_tag=unit_tag,
        locked_high_model=locked_high_model,
        used_model=used_model,
        official_syllabus_text=official_syllabus_text,
        base_material_name=base_material_name,
    )
    if status_cb:
        status_cb(
            f"unit_spine.json locked via {used_model}: {len(spine.episodes)} eps | "
            f"{len(spine.in_syllabus_pages)} IN_SYLLABUS | "
            f"{len(spine.out_of_syllabus_pages)} OUT_OF_SYLLABUS dropped | "
            f"{len(spine.syllabus_gaps)} SYLLABUS_GAP flagged."
        )
    return spine


def get_in_syllabus_text(full_pdf_text: str, spine: UnitSpine) -> str:
    """
    Hard-drop ALL OUT_OF_SYLLABUS pages from the base PDF text.
    Only IN_SYLLABUS pages ever reach downstream LLM prompts.
    """
    if not full_pdf_text:
        return ""
    out_set = set(spine.out_of_syllabus_pages or [])
    if not out_set:
        return full_pdf_text

    page_re = re.compile(r"(--- PDF PAGE (\d+) ---)")
    parts = page_re.split(full_pdf_text)
    if len(parts) < 4:
        return full_pdf_text

    chunks: List[str] = []
    i = 1
    while i + 2 < len(parts):
        header = parts[i]
        pnum = int(parts[i + 1])
        body = parts[i + 2].strip()
        if pnum not in out_set:
            chunks.append(f"{header}\n{body}" if body else header)
        i += 3
    return "\n\n".join(chunks).strip()


def get_episode_sliced_text(full_pdf_text: str, spine_ep: SpineEpisode, spine: UnitSpine) -> str:
    """Extract strictly THIS episode's IN_SYLLABUS pages (zero OUT_OF_SYLLABUS, zero other eps)."""
    safe_full = get_in_syllabus_text(full_pdf_text, spine)
    if spine_ep.in_syllabus_pages:
        spec = ", ".join(str(p) for p in sorted(spine_ep.in_syllabus_pages))
        sliced, matched = slice_pdf_pages(safe_full, spec)
        if matched:
            return sliced
    if spine_ep.pdf_pages:
        sliced, matched = slice_pdf_pages(safe_full, spine_ep.pdf_pages)
        if matched:
            return sliced
    return ""


def spine_to_plan_items(spine: UnitSpine) -> List[EpisodePlanItem]:
    """Convert UnitSpine episodes into EpisodePlanItem objects for the video pipeline."""
    return [
        EpisodePlanItem(
            ep_num=ep.ep_num,
            title=ep.title,
            pdf_pages=ep.pdf_pages,
            scope_summary=ep.scope_summary,
            key_terms=ep.key_terms,
        )
        for ep in spine.episodes
    ]
