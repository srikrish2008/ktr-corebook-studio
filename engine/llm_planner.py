"""Gemini API planner & high-retention progressive blackboard script generator.

Guarantees:
- MODEL_PRIORITY fallback chain: gemini-helium -> gemini-4-hydrogen -> gemini-3.5-flash-lite.
- Immediate fallback on HTTP 429, 503, 504/timeout, or 2 consecutive JSON/Pydantic failures.
- NEVER passes temperature, top_p, or top_k (safe for gemini-3.5-flash-lite).
- max_output_tokens = 8192 + JSON sanitizer + console failure snippet logging.
- Dynamic 5–7 natural lecture-sized episodes per unit (no forced 10-video padding).
- Dynamic 'VIDEO X OF N' labeling and flexible word range (floor 750, target 1,200–1,400, trim >1,450).
- Strict episode isolation: assigned page slice ONLY + FORBIDDEN_TOPICS + post-gen duplicate guard.
- High-retention rhythm: Hook -> Core Concept & Diagram -> Example -> Trap -> Exam (2M/4M/12M) -> 1-Page Cheat Sheet.
- On-screen notes capped <=10–12 words; Pause & Predict (2.0s silent hold) before a Trap/2M/4M answer.
"""

from __future__ import annotations

import json
import random
import re
import time
from typing import Callable, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, Field, ValidationError

from .config import (
    MAX_BEATS_PER_EPISODE,
    MAX_EPISODES,
    MAX_WORDS_GUARD,
    MIN_BEATS_PER_EPISODE,
    MIN_EPISODES,
    MIN_WORDS_GUARD,
    PAUSE_AND_PREDICT_SEC,
    TARGET_WORDS_MAX,
    TARGET_WORDS_MIN,
    build_model_chain,
    fix_math_spelling,
    get_available_api_keys,
    get_tier_model_chain,
    normalize_exam_tag_display,
)
from .pdf_extractor import slice_pdf_pages

StatusCallback = Optional[Callable[[str], None]]
ChalkColor = Literal["white", "cyan", "amber", "green", "red"]


# ---------------------------------------------------------------------------
# Structured JSON Schemas — Planning (Dynamic 5–7 Episodes)
# ---------------------------------------------------------------------------


class EpisodePlanItem(BaseModel):
    ep_num: int = Field(..., ge=1, le=10, description="Sequential episode number (1..N).")
    title: str = Field(..., description="Concise lecture title strictly from the PDF.")
    pdf_pages: str = Field(default="", description="Exact PDF page range, e.g., 'Pages 1-14'.")
    scope_summary: str = Field(
        ..., description="Brief strictly PDF-locked summary of definitions/derivations covered."
    )
    key_terms: List[str] = Field(
        default_factory=list, description="Exact mathematical/scientific terms from the PDF."
    )


class SyllabusPlan(BaseModel):
    unit_title: str = Field(..., description="Unit title strictly derived from the uploaded PDF.")
    used_model: str = Field(default="", description="Gemini model that produced this plan.")
    episodes: List[EpisodePlanItem] = Field(
        ...,
        description=(
            "5 to 7 natural lecture-sized episodes covering the full Unit PDF. "
            "Merge thin sub-topics instead of padding."
        ),
    )

    @property
    def total_episodes(self) -> int:
        return len(self.episodes)


# ---------------------------------------------------------------------------
# Structured JSON Schemas — Progressive Blackboard, Diagrams & Cheat Sheet
# ---------------------------------------------------------------------------


class DiagramSegment(BaseModel):
    label: str = Field(..., description="Short segment label, e.g., '5′ Cap', 'Exon 1', 'Intron 1', 'Poly-A'.")
    sublabel: str = Field(default="", description="Optional tiny note below segment.")
    color: ChalkColor = Field(default="cyan")
    is_cutout: bool = Field(default=False, description="If true, draw red dashed cut-out arrow.")
    is_end_mod: bool = Field(default=False, description="If true, reveal in stage 2 as end modification.")


class DiagramNode(BaseModel):
    label: str = Field(..., description="Short node title (1-4 words).")
    sublabel: str = Field(default="")
    color: ChalkColor = Field(default="cyan")


class DiagramEdge(BaseModel):
    from_idx: int = Field(..., ge=0)
    to_idx: int = Field(..., ge=0)
    label: str = Field(default="")
    color: ChalkColor = Field(default="amber")


class ComparisonRow(BaseModel):
    left: str = Field(..., description="Concise left-column chalk keyword/phrase (<=8 words).")
    right: str = Field(..., description="Concise right-column chalk keyword/phrase (<=8 words).")


class DiagramBlock(BaseModel):
    diagram_type: Literal[
        "sequence_bar",
        "flowchart",
        "comparison",
        "number_line",
        "graph",
        "matrix",
    ]
    title: str = Field(default="")
    segments: List[DiagramSegment] = Field(default_factory=list)
    cutout_note: str = Field(default="")
    result_label: str = Field(default="")
    nodes: List[DiagramNode] = Field(default_factory=list)
    edges: List[DiagramEdge] = Field(default_factory=list)
    direction: Literal["horizontal", "vertical"] = Field(default="horizontal")
    left_title: str = Field(default="")
    right_title: str = Field(default="")
    rows: List[ComparisonRow] = Field(default_factory=list)
    axis_min: float = Field(default=0.0)
    axis_max: float = Field(default=10.0)
    tick_labels: List[str] = Field(default_factory=list)
    highlight_points: List[str] = Field(default_factory=list)
    x_label: str = Field(default="x")
    y_label: str = Field(default="y")
    points: List[List[float]] = Field(default_factory=list)
    curve_label: str = Field(default="")
    matrix_rows: List[List[str]] = Field(default_factory=list)


class CheatSheetData(BaseModel):
    """Clean screenshot-ready 1-Page Cheat Sheet shown for 10s at the end of every episode."""

    core_definition: str = Field(
        ..., description="Crisp 1-line core definition (<=16 words)."
    )
    core_formula: str = Field(
        default="", description="Optional clean formula/key equation (no $ signs)."
    )
    mini_flow: List[str] = Field(
        default_factory=list,
        description="3 to 5 ultra-short visual flow steps (e.g., ['DNA', 'pre-mRNA', 'Splicing', 'Mature mRNA']).",
    )
    top_exam_trap: str = Field(
        ..., description="The #1 exam trap to avoid (<=14 words)."
    )


class BoardBeat(BaseModel):
    beat_num: int = Field(..., ge=1)
    kind: Literal[
        "line",
        "formula",
        "arrow_note",
        "result",
        "trap",
        "question",
        "diagram_step",
    ] = Field(default="line")
    tag: str = Field(
        default="",
        description="Plain ASCII pill label ONLY (no Unicode/emojis), e.g., '2M', '4M', '12M', 'TRAP', 'KEY', 'HOOK'.",
    )
    text: str = Field(
        default="",
        description=(
            "Crisp chalkboard note <= 10-12 words (keywords, formulas, arrows — NO full sentences!). "
            "Optional inline markers: **cyan**, [[amber]], {{green}}, !!red!!."
        ),
    )
    sub_points: List[str] = Field(
        default_factory=list,
        description=(
            "2 to 3 concise answer-checkpoint bullets (<=8-10 words each). "
            "REQUIRED on 2M/4M/12M question beats and summary/export boards."
        ),
    )
    equation: str = Field(default="", description="Optional clean LaTeX/Unicode formula (no $, no \\color).")
    accent: ChalkColor = Field(default="white")
    diagram_stage: int = Field(default=0, ge=0)
    pause_after_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=5.0,
        description="Set to 2.0 on at least one Pause & Predict question/trap beat before revealing its answer.",
    )
    narration: str = Field(
        ...,
        description=(
            "Conversational Indian-English spoken explanation for THIS beat (use 'you/we'). "
            "ZERO raw LaTeX backslashes, ZERO $ signs, ZERO markdown syntax, ZERO off-syllabus facts."
        ),
    )


class BoardScreen(BaseModel):
    board_num: int = Field(..., ge=1)
    section_tag: str = Field(default="")
    title: str = Field(...)
    diagram: Optional[DiagramBlock] = Field(default=None)
    is_cheat_sheet: bool = Field(
        default=False,
        description="True ONLY for the final 1-Page Cheat Sheet board (10s screenshot-ready summary).",
    )
    cheat_sheet: Optional[CheatSheetData] = Field(
        default=None,
        description="Populated ONLY on the final Cheat Sheet board: Core Def/Formula, Mini Visual Flow, #1 Exam Trap.",
    )
    beats: List[BoardBeat] = Field(
        ...,
        description="3 to 6 progressive beats revealed ONE AT A TIME synced to voiceover.",
    )


class EpisodeScript(BaseModel):
    ep_num: int = Field(..., ge=1, le=10)
    total_episodes: int = Field(default=7, ge=1, le=10)
    episode_label: str = Field(
        ..., description="MUST be 'VIDEO X OF N' matching ep_num and total_episodes."
    )
    title: str
    subtitle: str = ""
    used_model: str = Field(default="")
    models_used: List[str] = Field(default_factory=list)
    isolation_warnings: List[str] = Field(default_factory=list)
    boards: List[BoardScreen] = Field(...)

    @property
    def all_beats(self) -> List[BoardBeat]:
        out: List[BoardBeat] = []
        for b in self.boards:
            out.extend(b.beats)
        return out

    @property
    def total_beats(self) -> int:
        return sum(len(b.beats) for b in self.boards)

    @property
    def total_words(self) -> int:
        return sum(len((bt.narration or "").split()) for b in self.boards for bt in b.beats)


class ExpansionPatch(BaseModel):
    extra_boards: List[BoardScreen] = Field(
        ...,
        description="1 to 3 new progressive boards deepening ONLY the current episode's assigned pages.",
    )


class TightenedNarrationItem(BaseModel):
    board_num: int = Field(..., ge=1)
    beat_num: int = Field(..., ge=1)
    narration: str = Field(...)


class TightenPatch(BaseModel):
    items: List[TightenedNarrationItem] = Field(...)


# ---------------------------------------------------------------------------
# Hard Syllabus-Lock & High-Retention System Prompts
# ---------------------------------------------------------------------------

PLAN_SYSTEM_PROMPT = f"""You are a strict university syllabus architect for KTR CORΞBOOK.

HARD SYLLABUS-LOCK RULES (ZERO EXCEPTIONS):
1. Use ONLY the extracted text from the uploaded Unit PDF provided. ZERO outside topics or analogies.
2. Generate **{MIN_EPISODES} to {MAX_EPISODES} natural, lecture-sized episodes** based on page and topic density (do NOT pad up to 10; merge thin sub-topics cleanly into cohesive episodes!).
3. Assign **non-overlapping, sequential `pdf_pages`** (e.g., 'Pages 1-14', 'Pages 15-28', ...) so every episode owns its own clean page slice with zero overlap.
4. Keep `ep_num` sequential from 1 to N (N between {MIN_EPISODES} and {MAX_EPISODES}).
5. Double-check mathematical/scientific spelling (e.g., `Schwarz's theorem`, `Clairaut's theorem`, `Leibniz`, `Maclaurin`).
6. Return valid JSON matching `SyllabusPlan` only."""

EPISODE_SYSTEM_PROMPT = """You are a master educator blending Khan Academy clarity with Dr. E. Suresh's calm, high-retention blackboard style for KTR CORΞBOOK.

HARD SYLLABUS-LOCK & ISOLATION RULES (ZERO EXCEPTIONS):
1. Teach **100% strictly** from the ASSIGNED PAGE SLICE provided below. ZERO invented real-world examples, analogies, or outside theorems.
2. **STRICT EPISODE ISOLATION:** NEVER teach, summarize, repeat, or write exam questions for ANY topic listed under `FORBIDDEN_TOPICS`. Stay strictly inside this episode's assigned pages!
3. Keep exact dynamic numbering: `episode_label` MUST be `VIDEO X OF N` (matching `ep_num` and `total_episodes`).
4. **CONSISTENT LESSON RHYTHM** (mandatory board flow):
   - Board 1: **Hook / Visual Intuition** (~10s hook, ~20–25 words, NO table-of-contents overview!)
   - Middle Boards: **Core Concept & Diagram** (`sequence_bar`, `flowchart` with non-empty `nodes` & `edges`, `comparison` T-chart, `number_line`, `graph`, or `matrix`) → **Simple Example** (strictly from the PDF) → **Exam Trap** (`kind: "trap"`, red)
   - Penultimate Board: **Exam Walkthrough (2M / 4M / 12M — SRM pattern)** with **2–3 concise `sub_points`** answer checkpoints beneath each question beat! Use ONLY provided REAL MATCHED PYQs with their exact year/session and marks. If none are matched, label it `"Practice pattern — no direct PYQ tagged for this topic"` and NEVER fabricate a year or fake PYQ!
   - Final Board: **1-Page Cheat Sheet** (`is_cheat_sheet: true`, `cheat_sheet` populated with ONLY: (1) `core_definition` + optional `core_formula`, (2) `mini_flow` 3–5 short steps, (3) `top_exam_trap`). Include 1 brief wrap-up beat (~15–25 spoken words) so the final frame holds cleanly for 10 seconds!
5. **NO REDUNDANCY (NOTES VS. VOICE):**
   - Cap EVERY on-screen `beat.text` to **≤ 10–12 words** (crisp keywords, formulas, arrows, T-chart cells — NO full conversational paragraphs!).
   - Put the full natural conversational explanation ("you / we") strictly inside `narration`.
   - Use plain ASCII tags ONLY (`HOOK`, `DEF`, `STEP 1`, `EX`, `TRAP`, `2M`, `4M`, `12M`, `KEY`, `SHEET`) — ZERO Unicode emojis/symbols!
   - Semantic chalk markers (inside `text` only): `**cyan**`, `[[amber]]`, `{{green}}`, `!!red!!`.
6. **PAUSE & PREDICT CHECKPOINT (MANDATORY — AT LEAST 1 PER EPISODE):**
   - Before revealing at least one `TRAP` or `2M/4M` answer, create a prompt-only `question` beat whose narration ends with a short cue like "Pause for two seconds and think before we reveal it." and set **`pause_after_sec: 2.0`**. Reveal the answer in the very next beat!
7. **FLEXIBLE DURATION / WORD TARGET (+15% TTS RATE):**
   - Compact sub-topics: at least **750 spoken words** (~5.5–6 min).
   - Rich/complex topics: **1,200–1,400 spoken words** (~9–10 min). Do NOT exceed 1,450 words.
   - Aim for **12 to 24 progressive beats** across **5 to 7 boards** (including Cheat Sheet).
8. **Diagrams:**
   - `flowchart`: MUST populate non-empty `nodes` (2–6 short labels; include ALL steps in multi-step pipeline/mitosis diagrams!) & `edges` (0→1, 1→2...). Final beat reaches `diagram_stage = len(nodes)`.
   - **CRITICAL DIAGRAM ACCURACY:** Arrow `label` values MUST be 100% scientifically accurate from the PDF — NEVER invent wrong causal labels (e.g., do NOT label `Golgi → Lysosomes` as `"ATP"`!). If unsure, leave `edge.label` empty `""`.
   - NEVER put polarity notations (`5' → 3'`) or base-pairing lines (`A ↔ T | C ↔ G`) as split flowchart nodes!
   - `sequence_bar`: use `is_end_mod: true` for ends and `is_cutout: true` for removed segments (e.g., introns).
9. `narration`: ZERO raw LaTeX backslashes, ZERO `$` signs, ZERO markdown syntax. Say "five prime end", "partial derivative of f with respect to x", etc.
10. Double-check math/theorem spelling (e.g., `Schwarz's theorem`).
11. Never put literal double quotes inside string values; use single quotes instead (e.g. 'cell', not "cell"). Return complete, valid JSON matching `EpisodeScript` (5 to 7 full boards, 12 to 24 beats, >= 750 spoken words) only."""

EXPAND_SYSTEM_PROMPT = """You are deepening a KTR CORΞBOOK blackboard lecture script that came out under the 750-word floor.

HARD RULES:
1. Teach **100% strictly** from the ASSIGNED PAGE SLICE provided. NEVER pull outside topics or anything in `FORBIDDEN_TOPICS`.
2. NEVER repeat exam questions already covered in the draft! Deepen worked examples, visual diagrams, or exam traps strictly from the current episode's pages.
3. Keep on-screen `beat.text` **<= 10–12 words** (keywords/formulas only) and plain ASCII `tag` pills only.
4. Put rich conversational walkthroughs inside `narration` (ZERO LaTeX backslashes, ZERO `$` signs, ZERO markdown).
5. Never put literal double quotes inside string values; use single quotes instead (e.g. 'cell', not "cell"). Return valid JSON matching `ExpansionPatch` only."""

TIGHTEN_SYSTEM_PROMPT = """You are tightening spoken narration in a KTR CORΞBOOK blackboard script that exceeded 1,450 words.

HARD RULES:
1. Keep ALL facts, definitions, formulas, exam traps, Pause & Predict cues, and 2M/4M/12M checkpoints intact.
2. Trim redundant filler phrasing ONLY so total spoken words land cleanly in **1,200–1,400 words**.
3. Keep exact `board_num` and `beat_num` pairs. ZERO raw LaTeX backslashes, ZERO `$` signs, ZERO markdown inside `narration`.
4. Return valid JSON matching `TightenPatch` only."""


# ---------------------------------------------------------------------------
# Retry, Backoff & JSON Sanitization Helpers
# ---------------------------------------------------------------------------


def _extract_error_info(exc: Exception) -> tuple[Optional[int], str]:
    """Extract numeric HTTP status code (if any) and normalized text across GenAI ServerError/APIError."""
    code: Optional[int] = None
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            code = val
            break
        if isinstance(val, str) and val.strip().isdigit():
            code = int(val.strip())
            break

    parts = [type(exc).__name__, str(exc)]
    for attr in ("status", "message", "details"):
        val = getattr(exc, attr, None)
        if val is not None:
            parts.append(str(val))
    return code, " ".join(parts).lower()


def _is_retryable_error(exc: Exception) -> tuple[bool, bool]:
    code, msg = _extract_error_info(exc)
    is_429 = code == 429 or any(
        tok in msg for tok in ("429", "resource_exhausted", "rate limit", "quota", "too many requests")
    )
    if is_429:
        return True, True
    is_transient = (code in (500, 502, 503, 504)) or any(
        tok in msg
        for tok in (
            "500", "502", "503", "504",
            "unavailable", "high demand", "overloaded",
            "deadline exceeded", "deadline_exceeded",
            "timeout", "timed out", "connection reset", "internal error",
            "servererror",
        )
    )
    return is_transient, False


# Session-level cache of (key_tag, model) pairs that returned HTTP 429 / quota exhaustion.
# Switching Key 1 (Account A) <-> Key 2 (Account B) immediately unlocks fresh quota!
_EXHAUSTED_MODELS: Set[Tuple[str, str]] = set()


class TierPausedError(RuntimeError):
    """Raised when a locked HIGH_TIER (or MEDIUM_TIER) model hits 429/503/504 without downgrading."""


def reset_exhausted_models() -> None:
    """Clear the session-level exhausted model set."""
    _EXHAUSTED_MODELS.clear()


def _is_model_exhausted(key_tag: str, model_name: str) -> bool:
    return (key_tag, model_name) in _EXHAUSTED_MODELS


def _mark_model_exhausted(key_tag: str, model_name: str) -> None:
    _EXHAUSTED_MODELS.add((key_tag, model_name))


def _extract_finish_reason(resp) -> str:
    """Safely extract finish_reason string from a google-genai GenerateContentResponse."""
    try:
        candidates = getattr(resp, "candidates", None) or []
        if candidates:
            fr = getattr(candidates[0], "finish_reason", None)
            if fr is not None:
                name = getattr(fr, "name", None)
                return str(name if name else fr).upper()
    except Exception:
        pass
    return ""


def _is_truncated_reason(finish_reason: str) -> bool:
    fr = (finish_reason or "").upper()
    return any(tok in fr for tok in ("MAX_TOKENS", "LENGTH"))


TRANSIENT_BACKOFF_DELAYS_SEC = (15.0, 30.0, 60.0)


def call_tier_structured_json(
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
    extra_api_keys: Optional[List[Tuple[str, str]]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
):
    """
    Strict role-based 3-tier Gemini router with multi-key rotation & transient backoff:
    - HIGH   : chosen unit model first, failing over to peer HIGH model ONLY after ALL keys fail
               (NEVER silently downgrades to Flash-Lite!)
    - MEDIUM : gemini-3.8-flash (rotates across all configured keys)
    - LOW    : gemini-3.5-flash-lite -> gemini-3.1-flash-lite (rotates across all configured keys)
    On HTTP 429 / quota exhaustion: immediately rotates to the next API key on the SAME model;
      only when ALL keys are exhausted does it fail over to the next model in the tier.
    On HTTP 503 / UNAVAILABLE / 500 / transient connection errors: retries up to 3 times with
      exponential backoff (15s, 30s, 60s + jitter) while rotating across available API keys.
    NEVER passes temperature, top_p, or top_k.
    """
    from google.genai import types

    tier_u = (tier or "HIGH").strip().upper()
    chain = get_tier_model_chain(tier_u, locked_high_model=locked_high_model)

    if extra_api_keys is None:
        key_pool = get_available_api_keys(preferred_key=api_key, preferred_label=key_label)
    else:
        key_pool = []
        seen_vals: Set[str] = set()
        if (api_key or "").strip():
            key_pool.append(((key_label or "Key 1").strip(), api_key.strip()))
            seen_vals.add(api_key.strip())
        for lbl, val in extra_api_keys:
            cleaned = (val or "").strip()
            if cleaned and cleaned not in seen_vals:
                key_pool.append(((lbl or f"Key {len(key_pool) + 1}").strip(), cleaned))
                seen_vals.add(cleaned)

    if not key_pool:
        raise ValueError(
            "No GEMINI_API_KEY configured. Add GEMINI_API_KEY_1 / GEMINI_API_KEY_2 "
            "(or GEMINI_API_KEY) to your .env or GitHub Actions secrets."
        )

    clients_by_key = {}

    def _get_client(lbl: str, key_val: str):
        if lbl not in clients_by_key:
            clients_by_key[lbl] = _build_client(key_val)
        return clients_by_key[lbl]

    last_exc: Optional[Exception] = None
    attempts_per_model = max(1, json_retries_per_model)
    max_transient_retries = len(TRANSIENT_BACKOFF_DELAYS_SEC)

    for m_idx, cur_model in enumerate(chain):
        next_model = chain[m_idx + 1] if m_idx + 1 < len(chain) else None

        active_keys = [(lbl, val) for lbl, val in key_pool if not _is_model_exhausted(lbl, cur_model)]
        if not active_keys:
            if next_model:
                msg = f"All keys ({', '.join(lbl for lbl, _ in key_pool)}) exhausted on {cur_model} -> failing over to {next_model}"
                print(f"[LLM FAILOVER] {msg}", flush=True)
                if status_cb:
                    status_cb(msg)
                continue
            msg = (
                f"{tier_u}_TIER ({cur_model}) is quota-exhausted on all {len(key_pool)} API key(s) "
                f"({', '.join(lbl for lbl, _ in key_pool)}). "
                "Refusing to silently downgrade to Flash-Lite — retry after quota reset or add a fresh key."
            )
            print(f"[TIER PAUSED] {msg}", flush=True)
            if status_cb:
                status_cb(msg)
            raise TierPausedError(msg)

        cur_key_idx = 0
        transient_retries = 0
        json_attempt = 1
        cur_max_tokens = int(max_output_tokens)
        cur_prompt = user_prompt
        model_exhausted = False

        while True:
            # Refresh active keys in case one was just marked exhausted
            active_keys = [(lbl, val) for lbl, val in key_pool if not _is_model_exhausted(lbl, cur_model)]
            if not active_keys:
                model_exhausted = True
                break
            cur_key_idx %= len(active_keys)
            cur_key_label, cur_api_key = active_keys[cur_key_idx]
            client = _get_client(cur_key_label, cur_api_key)

            finish_reason = ""
            raw_text = ""
            try:
                print(
                    f"[LLM CALL] {schema_cls.__name__} [{tier_u}:{cur_model}] using {cur_key_label} "
                    f"(json_attempt={json_attempt}/{attempts_per_model}, transient_retry={transient_retries}/{max_transient_retries})",
                    flush=True,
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
                finish_reason = _extract_finish_reason(resp)
                raw_text = getattr(resp, "text", None) or ""
                if _is_truncated_reason(finish_reason):
                    print(
                        f"[LLM TRUNCATED] {schema_cls.__name__} [{tier_u}:{cur_model}] "
                        f"via {cur_key_label} (attempt {json_attempt}/{attempts_per_model}) | "
                        f"chars={len(raw_text)} | finish_reason={finish_reason} | max_output_tokens={cur_max_tokens}",
                        flush=True,
                    )
                    if status_cb:
                        status_cb(
                            f"[{tier_u}] Output hit {finish_reason} on {cur_model} ({cur_key_label}, "
                            f"{len(raw_text):,} chars) — retrying with concise prompt & higher token cap..."
                        )
                if not raw_text:
                    raise RuntimeError(
                        f"Model {cur_model} returned an empty response (finish_reason={finish_reason or 'unknown'})."
                    )
            except Exception as exc:
                last_exc = exc
                is_429 = _is_quota_429_error(exc)
                if is_429:
                    _mark_model_exhausted(cur_key_label, cur_model)
                    remaining = [(lbl, val) for lbl, val in key_pool if not _is_model_exhausted(lbl, cur_model)]
                    if remaining:
                        next_lbl = remaining[0][0]
                        msg = f"{cur_key_label} exhausted (HTTP 429 / quota) on {cur_model} -> switching to {next_lbl}"
                        print(f"[LLM ROTATE] {msg}", flush=True)
                        if status_cb:
                            status_cb(msg)
                        cur_key_idx = 0
                        continue
                    model_exhausted = True
                    break

                is_transient, reason = _is_immediate_fallback_error(exc)
                reason_label = reason or type(exc).__name__
                if is_transient and transient_retries < max_transient_retries:
                    base_wait = TRANSIENT_BACKOFF_DELAYS_SEC[transient_retries]
                    wait_sec = base_wait + random.uniform(1.0, 5.0)
                    transient_retries += 1
                    if len(active_keys) > 1:
                        cur_key_idx = (cur_key_idx + 1) % len(active_keys)
                        next_lbl = active_keys[cur_key_idx][0]
                        msg = (
                            f"{cur_key_label} hit {reason_label} on {cur_model} "
                            f"(retry {transient_retries}/{max_transient_retries}) — "
                            f"waiting {wait_sec:.1f}s -> switching to {next_lbl}"
                        )
                    else:
                        msg = (
                            f"{cur_key_label} hit {reason_label} on {cur_model} "
                            f"(retry {transient_retries}/{max_transient_retries}) — "
                            f"waiting {wait_sec:.1f}s"
                        )
                    print(f"[LLM RETRY] {msg}", flush=True)
                    if status_cb:
                        status_cb(msg)
                    sleep_fn(wait_sec)
                    continue

                if next_model:
                    msg = (
                        f"[{tier_u}] {cur_model} failed ({reason_label}) after "
                        f"{transient_retries} transient retry(s) across {len(active_keys)} key(s) — "
                        f"failing over to {next_model}..."
                    )
                    print(f"[LLM FAILOVER] {msg}", flush=True)
                    if status_cb:
                        status_cb(msg)
                    break

                # No fallback left in this tier — NEVER downgrade HIGH/MEDIUM silently to LOW!
                if tier_u in ("HIGH", "MEDIUM"):
                    msg = (
                        f"{tier_u}_TIER ({cur_model}) returned {reason_label} across "
                        f"{len(active_keys)} key(s) ({', '.join(lbl for lbl, _ in active_keys)}). "
                        f"Refusing to silently downgrade to Flash-Lite so unit quality stays consistent. "
                        f"Retry shortly or add another API key."
                    )
                    print(f"[TIER PAUSED] {msg}", flush=True)
                    if status_cb:
                        status_cb(msg)
                    raise TierPausedError(msg) from exc
                raise

            # Parse strict JSON -> sanitizer fallback
            try:
                data = json.loads(_strip_json_fences(raw_text))
                return schema_cls.model_validate(data), cur_model
            except (json.JSONDecodeError, ValidationError):
                try:
                    data = json.loads(_sanitize_raw_json(raw_text))
                    return schema_cls.model_validate(data), cur_model
                except (json.JSONDecodeError, ValidationError) as sanitize_exc:
                    last_exc = sanitize_exc
                    _log_json_failure(
                        f"{schema_cls.__name__} [{tier_u}:{cur_model}:{cur_key_label}] finish_reason={finish_reason or 'unknown'}",
                        raw_text,
                        sanitize_exc,
                        json_attempt,
                        attempts_per_model,
                    )
                    if json_attempt < attempts_per_model:
                        is_trunc = _is_truncated_reason(finish_reason) or (
                            isinstance(sanitize_exc, json.JSONDecodeError)
                            and "unterminated" in str(sanitize_exc).lower()
                        )
                        if is_trunc:
                            cur_max_tokens = min(65536, cur_max_tokens * 2)
                        cur_prompt = (
                            user_prompt
                            + "\n\nCRITICAL RETRY INSTRUCTION: Keep every string concise and short "
                            "(max 8-12 words per description/reason field) and return complete, valid JSON only."
                        )
                        if status_cb:
                            status_cb(
                                f"[{tier_u}] Malformed/truncated JSON from {cur_model} ({cur_key_label}, "
                                f"{len(raw_text):,} chars, finish={finish_reason or 'unknown'}) — "
                                f"retrying ({json_attempt + 1}/{attempts_per_model}, max_output_tokens={cur_max_tokens})..."
                            )
                        json_attempt += 1
                        continue
                    if next_model:
                        msg = f"[{tier_u}] {cur_model} failed JSON parsing {attempts_per_model}x — failing over to {next_model}..."
                        print(f"[LLM FAILOVER] {msg}", flush=True)
                        if status_cb:
                            status_cb(msg)
                        break
                    raise last_exc

        if model_exhausted:
            if next_model:
                msg = (
                    f"All keys ({', '.join(lbl for lbl, _ in key_pool)}) exhausted on {cur_model} "
                    f"-> failing over to {next_model}"
                )
                print(f"[LLM FAILOVER] {msg}", flush=True)
                if status_cb:
                    status_cb(msg)
                continue
            msg = (
                f"{tier_u}_TIER exhausted across all models ({chain}) and all {len(key_pool)} API key(s) "
                f"({', '.join(lbl for lbl, _ in key_pool)}). "
                "Refusing to silently downgrade to Flash-Lite — retry after quota reset or add a fresh key."
            )
            print(f"[TIER PAUSED] {msg}", flush=True)
            if status_cb:
                status_cb(msg)
            raise TierPausedError(msg) from last_exc

    raise last_exc if last_exc else RuntimeError(f"All models in {tier_u}_TIER ({chain}) failed.")


def _is_quota_429_error(exc: Exception) -> bool:
    code, msg = _extract_error_info(exc)
    return code == 429 or any(
        tok in msg for tok in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")
    )


def _is_immediate_fallback_error(exc: Exception) -> tuple[bool, str]:
    """
    Detect HTTP 429, 503 / UNAVAILABLE / 'high demand', 504 / deadline / timeout,
    500/502 ServerError, and transient network/connection errors via status_code/code/status/str(exc).
    """
    code, msg = _extract_error_info(exc)
    if _is_quota_429_error(exc):
        return True, "HTTP 429 / quota"
    if code == 503 or any(tok in msg for tok in ("503", "unavailable", "high demand", "overloaded", "service unavailable")):
        return True, "HTTP 503 / UNAVAILABLE"
    if code == 504 or any(tok in msg for tok in ("504", "deadline", "timeout", "timed out")):
        return True, "HTTP 504 / timeout"
    if code in (500, 502) or any(tok in msg for tok in ("500", "502", "internal error", "bad gateway", "servererror")):
        return True, f"HTTP {code or '500'} / ServerError"
    if isinstance(exc, (ConnectionError, TimeoutError)) or any(
        tok in msg
        for tok in (
            "connection reset",
            "connection aborted",
            "connection refused",
            "broken pipe",
            "remote disconnected",
            "connecterror",
            "readerror",
            "eof occurred",
            "network is unreachable",
            "temporarily unavailable",
        )
    ):
        return True, f"transient connection error ({type(exc).__name__})"

    try:
        from google.genai import errors as genai_errors

        if isinstance(exc, genai_errors.ServerError):
            return True, f"GenAI ServerError ({code or '5xx'})"
        if isinstance(exc, genai_errors.APIError) and code in (429, 500, 502, 503, 504):
            return True, f"GenAI APIError ({code})"
    except Exception:
        pass

    return False, ""


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    msg = str(exc)
    for pat in (
        r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s",
        r"retrydelay['\"]?\s*[:=]\s*['\"]?([0-9]+(?:\.[0-9]+)?)\s*s",
        r"retry[-_\s]?after['\"]?\s*[:=]\s*['\"]?([0-9]+(?:\.[0-9]+)?)",
    ):
        m = re.search(pat, msg, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def _strip_json_fences(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _sanitize_raw_json(raw: str) -> str:
    s = _strip_json_fences(raw)
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s.strip()


def _parse_json_with_repair(raw: str, label: str = "") -> object:
    """Strict json.loads -> sanitizer -> optional json_repair fallback."""
    try:
        return json.loads(_strip_json_fences(raw))
    except json.JSONDecodeError:
        pass
    cleaned = _sanitize_raw_json(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            from json_repair import repair_json  # type: ignore

            repaired = json.loads(repair_json(cleaned, return_objects=False))
            print(f"[JSON REPAIRED] {label} ({len(raw):,} chars recovered via json_repair)", flush=True)
            return repaired
        except Exception:
            return json.loads(cleaned)


def _log_json_failure(label: str, raw_text: str, exc: Exception, attempt: int, max_attempts: int) -> None:
    length = len(raw_text or "")
    snippet = ""
    if raw_text:
        if isinstance(exc, json.JSONDecodeError) and exc.pos is not None:
            start = max(0, exc.pos - 120)
            end = min(length, exc.pos + 120)
            snippet = f"...{raw_text[start:end]!r}..."
        else:
            head = raw_text[:240]
            tail = raw_text[-160:] if length > 400 else ""
            snippet = f"{head!r}" + (f" ... {tail!r}" if tail else "")
    print(
        f"[LLM JSON ERROR] {label} (attempt {attempt}/{max_attempts}) | "
        f"chars={length} | {type(exc).__name__}: {exc}\n  snippet: {snippet}",
        flush=True,
    )


def call_with_exponential_backoff(
    fn: Callable[[], str],
    max_retries: int = 6,
    base_delay: float = 4.0,
    max_delay: float = 90.0,
    status_cb: StatusCallback = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            retryable, is_429 = _is_retryable_error(exc)
            if not retryable or attempt >= max_retries:
                raise
            hinted = _extract_retry_after_seconds(exc)
            wait_sec = min(max_delay, hinted + random.uniform(1.0, 3.0)) if hinted is not None else min(max_delay, base_delay * (2**attempt) + random.uniform(0.5, 2.5))
            label = "HTTP 429 rate limit" if is_429 else "transient API error"
            if status_cb:
                status_cb(f"Gemini {label} — retrying in {wait_sec:.0f}s (attempt {attempt + 1}/{max_retries})...")
            sleep_fn(wait_sec)
    raise last_exc if last_exc else RuntimeError("Gemini call failed unexpectedly.")


# ---------------------------------------------------------------------------
# Client & MODEL_PRIORITY Structured JSON Caller
# ---------------------------------------------------------------------------


def _build_client(api_key: str):
    key = (api_key or "").strip()
    if not key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to your .env file (copy .env.example → .env) "
            "or enter it in the sidebar."
        )
    from google import genai

    return genai.Client(api_key=key)


def _generate_structured_json(
    client,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema_cls,
    max_output_tokens: int = 8192,
    json_retries_per_model: int = 2,
    status_cb: StatusCallback = None,
):
    """
    Call Gemini following MODEL_PRIORITY fallback chain.
    NEVER passes temperature, top_p, or top_k (safe for gemini-3.5-flash-lite).
    Immediately falls back on HTTP 429, 503, 504/timeout, or 2 consecutive JSON/Pydantic errors.
    """
    from google.genai import types

    chain = build_model_chain(model)
    active_chain = [m for m in chain if not _is_model_exhausted("LEGACY", m)]
    if not active_chain:
        # All models were marked exhausted earlier; keep full chain to surface final error cleanly
        active_chain = list(chain)
    elif len(active_chain) < len(chain):
        skipped = [m for m in chain if _is_model_exhausted("LEGACY", m)]
        skip_msg = f"Skipping exhausted model(s) {skipped}; trying {active_chain[0]}..."
        print(f"[MODEL FALLBACK] {skip_msg}", flush=True)
        if status_cb:
            status_cb(skip_msg)

    last_exc: Optional[Exception] = None
    attempts_per_model = max(1, json_retries_per_model)

    for m_idx, cur_model in enumerate(active_chain):
        next_model = active_chain[m_idx + 1] if m_idx + 1 < len(active_chain) else None
        switch_model = False

        cur_max_tokens = int(max_output_tokens)
        cur_prompt = user_prompt

        for json_attempt in range(1, attempts_per_model + 1):
            finish_reason = ""
            try:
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
                finish_reason = _extract_finish_reason(resp)
                raw_text = getattr(resp, "text", None) or ""
                if _is_truncated_reason(finish_reason):
                    print(
                        f"[LLM TRUNCATED] {schema_cls.__name__} [LEGACY:{cur_model}] "
                        f"(attempt {json_attempt}/{attempts_per_model}) | chars={len(raw_text)} | "
                        f"finish_reason={finish_reason} | max_output_tokens={cur_max_tokens}",
                        flush=True,
                    )
                    if status_cb:
                        status_cb(
                            f"[LEGACY] Output hit {finish_reason} on {cur_model} "
                            f"({len(raw_text):,} chars) — retrying with concise prompt & higher token cap..."
                        )
                if not raw_text:
                    raise RuntimeError(f"Model {cur_model} returned an empty response (finish_reason={finish_reason or 'unknown'}).")
            except Exception as exc:
                last_exc = exc
                if _is_quota_429_error(exc):
                    _mark_model_exhausted("LEGACY", cur_model)
                should_switch, reason = _is_immediate_fallback_error(exc)
                if not should_switch:
                    retryable, _ = _is_retryable_error(exc)
                    if retryable:
                        should_switch = True
                        reason = type(exc).__name__
                if should_switch and next_model:
                    msg = f"{cur_model} failed ({reason}) — falling back to {next_model}..."
                    print(f"[MODEL FALLBACK] {msg}", flush=True)
                    if status_cb:
                        status_cb(msg)
                    switch_model = True
                    break
                if next_model:
                    # Unexpected non-fatal model error: still advance to next fallback model
                    msg = f"{cur_model} failed ({type(exc).__name__}: {str(exc)[:100]}) — falling back to {next_model}..."
                    print(f"[MODEL FALLBACK] {msg}", flush=True)
                    if status_cb:
                        status_cb(msg)
                    switch_model = True
                    break
                # Last model in active_chain failed -> break outer loop and raise last_exc
                switch_model = False
                break

            try:
                data = json.loads(_strip_json_fences(raw_text))
                return schema_cls.model_validate(data), cur_model
            except (json.JSONDecodeError, ValidationError):
                try:
                    data = json.loads(_sanitize_raw_json(raw_text))
                    return schema_cls.model_validate(data), cur_model
                except (json.JSONDecodeError, ValidationError) as sanitize_exc:
                    last_exc = sanitize_exc
                    _log_json_failure(f"{schema_cls.__name__} [{cur_model}]", raw_text, sanitize_exc, json_attempt, attempts_per_model)
                    if json_attempt < attempts_per_model:
                        if status_cb:
                            status_cb(
                                f"Malformed JSON from {cur_model} ({len(raw_text):,} chars) — "
                                f"retrying ({json_attempt + 1}/{attempts_per_model})..."
                            )
                        continue
                    if next_model:
                        msg = f"{cur_model} failed (JSON/Pydantic parsing {attempts_per_model}x) — falling back to {next_model}..."
                        print(f"[MODEL FALLBACK] {msg}", flush=True)
                        if status_cb:
                            status_cb(msg)
                        switch_model = True
                        break
                    switch_model = False
                    break

        if switch_model:
            continue

    raise last_exc if last_exc else RuntimeError(f"All models in chain {active_chain} failed.")


# ---------------------------------------------------------------------------
# Strict Isolation — Duplicate / Forbidden-Topic Check
# ---------------------------------------------------------------------------

_STOP_WORDS = {
    "the", "and", "for", "with", "from", "into", "that", "this", "what", "when", "where",
    "how", "why", "who", "are", "was", "were", "have", "has", "had", "not", "but", "all",
    "can", "will", "its", "use", "using", "used", "part", "unit", "video", "board", "beat",
    "episode", "exam", "walkthrough", "question", "summary", "review", "overview", "basics",
    "introduction", "intro", "methods", "types", "steps", "process", "structure", "structures",
    "protein", "proteins", "data", "analysis", "definition", "compare", "concept", "example",
    "trap", "cheat", "sheet", "key", "note", "final", "core", "simple", "major",
}


def _tokenize_distinctive(text: str) -> Set[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", (text or "").lower())
    return {w for w in words if w not in _STOP_WORDS and len(w) >= 4}


def build_forbidden_topics_text(current_ep: EpisodePlanItem, all_episodes: List[EpisodePlanItem]) -> str:
    lines = []
    for e in all_episodes:
        if e.ep_num == current_ep.ep_num:
            continue
        terms = f" | Key terms: {', '.join(e.key_terms[:10])}" if e.key_terms else ""
        lines.append(f"- EP {e.ep_num:02d} ({e.pdf_pages}): {e.title} — {e.scope_summary}{terms}")
    return "\n".join(lines) if lines else "(No other episodes listed.)"


def check_and_strip_forbidden_topics(
    script: EpisodeScript,
    current_ep: EpisodePlanItem,
    all_episodes: List[EpisodePlanItem],
) -> EpisodeScript:
    """
    Flag and strip clearly foreign boards/beats whose heading matches another episode's
    distinctive title keywords (while protecting current-episode terms & Cheat Sheet).
    """
    own_tokens = _tokenize_distinctive(
        f"{current_ep.title} {current_ep.scope_summary} {' '.join(current_ep.key_terms)}"
    )
    other_ep_tokens: List[Tuple[int, str, Set[str]]] = []
    for e in all_episodes:
        if e.ep_num == current_ep.ep_num:
            continue
        toks = _tokenize_distinctive(e.title) - own_tokens
        if toks:
            other_ep_tokens.append((e.ep_num, e.title, toks))

    if not other_ep_tokens:
        return script

    warnings: List[str] = list(script.isolation_warnings or [])
    kept_boards: List[BoardScreen] = []

    for board in script.boards:
        if board.is_cheat_sheet:
            kept_boards.append(board)
            continue

        b_toks = _tokenize_distinctive(f"{board.title} {board.section_tag}")
        foreign_match: Optional[Tuple[int, str, Set[str]]] = None
        for ep_n, ep_title, toks in other_ep_tokens:
            overlap = b_toks & toks
            # Strip board ONLY when >=2 distinctive foreign title tokens match and zero own tokens match
            if len(overlap) >= 2 and not (b_toks & own_tokens):
                foreign_match = (ep_n, ep_title, overlap)
                break

        if foreign_match and len(script.boards) > 3:
            ep_n, ep_title, overlap = foreign_match
            warn = (
                f"Stripped off-episode Board {board.board_num} '{board.title}' "
                f"(overlapped EP {ep_n:02d} '{ep_title}': {sorted(overlap)})"
            )
            print(f"[ISOLATION GUARD] {warn}", flush=True)
            warnings.append(warn)
            continue

        # Also check individual beat headings for blatant duplicate/foreign drift
        kept_beats: List[BoardBeat] = []
        for bt in board.beats:
            if bt.kind == "question" or bt.tag in ("2M", "4M", "12M"):
                bt_toks = _tokenize_distinctive(bt.text)
                hit = next(
                    (
                        (ep_n, ep_title, bt_toks & toks)
                        for ep_n, ep_title, toks in other_ep_tokens
                        if len(bt_toks & toks) >= 2 and not (bt_toks & own_tokens)
                    ),
                    None,
                )
                if hit and len(board.beats) > 2:
                    ep_n, ep_title, overlap = hit
                    warn = (
                        f"Stripped foreign exam beat '{bt.text}' on Board {board.board_num} "
                        f"(belongs to EP {ep_n:02d} '{ep_title}': {sorted(overlap)})"
                    )
                    print(f"[ISOLATION GUARD] {warn}", flush=True)
                    warnings.append(warn)
                    continue
            kept_beats.append(bt)

        if kept_beats:
            board.beats = kept_beats
            kept_boards.append(board)

    script.boards = kept_boards
    script.isolation_warnings = warnings
    return script


# ---------------------------------------------------------------------------
# Sanitizers
# ---------------------------------------------------------------------------


def _sanitize_plan(plan: SyllabusPlan) -> SyllabusPlan:
    plan.unit_title = fix_math_spelling(plan.unit_title.strip())
    # Clamp cleanly to natural 5–7 range without artificial padding to 10
    episodes = list(plan.episodes[:MAX_EPISODES])
    for idx, ep in enumerate(episodes, start=1):
        ep.ep_num = idx
        ep.title = fix_math_spelling(ep.title.strip())
        ep.scope_summary = fix_math_spelling(ep.scope_summary.strip())
        ep.key_terms = [fix_math_spelling(t.strip()) for t in ep.key_terms if t.strip()]
    plan.episodes = episodes
    return plan


_PAUSE_CUE_RE = re.compile(
    r"(pause\s+and\s+think|pause\s+for\s+a\s+(?:moment|second|few)|take\s+a\s+second\s+to\s+think|try\s+predicting|before\s+we\s+reveal)",
    re.IGNORECASE,
)


_LEAKED_SCHEMA_RE = re.compile(
    r"(?:\bis_cheat_sheet\b|\bcheat_sheet_title\b|\bcheat_sheet\b\s*:|"
    r"\bdiagram\s*:\s*null\b|\bboard\s+null\b|\bdiagram_stage\b|"
    r"\bpause_after_sec\b|\bsection_tag\b|\bsub_points\b|\bboard_num\b|"
    r"\bbeat_num\b|\bepisode_label\b|\btotal_episodes\b|\bcore_definition\b|"
    r"\btop_exam_trap\b|\bmini_flow\b)",
    re.IGNORECASE,
)


def detect_leaked_schema_text(text: str, allow_chalk_braces: bool = False) -> Optional[str]:
    """Return matched leaked JSON/schema artifact if found, else None."""
    s = (text or "").strip()
    if not s:
        return None
    m = _LEAKED_SCHEMA_RE.search(s)
    if m:
        return m.group(0)
    check_s = re.sub(r"\{\{[a-zA-Z0-9_]+\}\}|\{\{|\}\}", "", s) if allow_chalk_braces else s
    if "{" in check_s or "}" in check_s:
        return "raw brace '{' or '}'"
    return None


def _ensure_cheat_sheet_board(script: EpisodeScript) -> None:
    """Ensure every episode ends with a real screenshot-ready 1-Page Cheat Sheet board (never Common Misconceptions!)."""
    if script.boards:
        last = script.boards[-1]
        is_real_cs = bool(last.is_cheat_sheet or last.cheat_sheet) and "misconception" not in (last.title or "").lower()
        if is_real_cs:
            last.is_cheat_sheet = True
            if last.cheat_sheet is None:
                last.cheat_sheet = CheatSheetData(
                    core_definition=script.title,
                    core_formula="",
                    mini_flow=[b.title[:22] for b in script.boards[:-1][:4]],
                    top_exam_trap="Review key distinctions highlighted in red.",
                )
            return

    # Auto-derive a concise Cheat Sheet strictly from the episode's own existing boards
    core_def = script.title
    core_formula = ""
    top_trap = "Double-check syllabus definitions, labels, and key contrasts."
    for b in script.boards:
        for bt in b.beats:
            if not core_formula and bt.equation:
                core_formula = bt.equation
            if bt.kind == "trap" and bt.text and top_trap.startswith("Double-check"):
                top_trap = re.sub(r"(\*\*|\[\[|\]\]|\{\{|\}\}|!!)", "", bt.text).strip()
            if bt.kind == "result" and bt.text and core_def == script.title:
                core_def = re.sub(r"(\*\*|\[\[|\]\]|\{\{|\}\}|!!)", "", bt.text).strip()
    flow = [b.section_tag.title()[:20] or b.title[:20] for b in script.boards[:4]]
    script.boards.append(
        BoardScreen(
            board_num=len(script.boards) + 1,
            section_tag="CHEAT SHEET",
            title=f"{script.title} — Quick Recap",
            is_cheat_sheet=True,
            cheat_sheet=CheatSheetData(
                core_definition=core_def,
                core_formula=core_formula,
                mini_flow=flow,
                top_exam_trap=top_trap,
            ),
            beats=[
                BoardBeat(
                    beat_num=1,
                    kind="result",
                    tag="SHEET",
                    text="Screenshot this cheat sheet for fast revision.",
                    accent="green",
                    narration=(
                        f"Take a quick screenshot of this one-page cheat sheet for Video {script.ep_num} "
                        f"of {script.total_episodes} before moving on."
                    ),
                )
            ],
        )
    )


_BASE_PAIR_OR_BIDIR_RE = re.compile(r"(?:↔|<->|<=>|⇌|(?:\b[ATCGU]\s*(?:<->|↔|=|-)\s*[ATCGU]\b))", re.IGNORECASE)
_POLARITY_ARROW_RE = re.compile(r"([35][′'])\s*(?:→|->)\s*([35][′'])")
_PIPELINE_SPLIT_RE = re.compile(r"(?<!<)\s*(?:-->|==>|\u2192|->)\s*(?!>)")


def split_flowchart_chain(raw_text: str) -> List[str]:
    """
    Safely split a genuine sequential pipeline string into flowchart node labels.
    - NEVER splits base-pairing / bidirectional strings like 'A ↔ T | C ↔ G' or 'A <-> T'.
    - NEVER splits polarity arrows inside '5' → 3'' or '3' -> 5''.
    - Preserves full node text cleanly (no arbitrary 28-char mid-word slice!).
    """
    cleaned = re.sub(r"(\*\*|\[\[|\]\]|\{\{|\}\}|!!)", "", (raw_text or "")).strip()
    if not cleaned:
        return []
    # Base pairing / bidirectional / pipe-paired expressions are NOT sequential flowcharts
    if _BASE_PAIR_OR_BIDIR_RE.search(cleaned) or ("|" in cleaned and ("<" in cleaned or "↔" in cleaned)):
        return []
    # Shield polarity arrows like 5' → 3' so we never break them into separate nodes
    protected = _POLARITY_ARROW_RE.sub(r"\1__POL_ARR__\2", cleaned)
    if not _PIPELINE_SPLIT_RE.search(protected):
        return []
    raw_parts = _PIPELINE_SPLIT_RE.split(protected)
    parts: List[str] = []
    for p in raw_parts:
        p = p.replace("__POL_ARR__", " → ").strip(" .:;()[]")
        if p and p not in ("<", ">", "|"):
            parts.append(p)
    return parts if 2 <= len(parts) <= 6 else []


def _split_overflow_comparison_boards(boards: List[BoardScreen], max_rows_per_board: int = 5) -> List[BoardScreen]:
    """Split oversized comparison T-charts onto clean continuation boards so rows never collide with KEY/EX."""
    out: List[BoardScreen] = []
    for board in boards:
        diag = board.diagram
        if (
            diag is not None
            and diag.diagram_type == "comparison"
            and len(diag.rows) > max_rows_per_board
            and len(board.beats) >= 1
        ):
            chunks = [diag.rows[i : i + max_rows_per_board] for i in range(0, len(diag.rows), max_rows_per_board)]
            for c_idx, row_chunk in enumerate(chunks):
                is_first = c_idx == 0
                cont_diag = diag.model_copy(update={"rows": row_chunk})
                if is_first:
                    b_copy = board.model_copy(update={"diagram": cont_diag, "beats": board.beats})
                else:
                    b_copy = BoardScreen(
                        board_num=board.board_num,
                        section_tag=board.section_tag,
                        title=f"{board.title} (cont.)",
                        diagram=cont_diag,
                        beats=[
                            BoardBeat(
                                beat_num=1,
                                kind="line",
                                tag="CONT",
                                text="Continued comparison rows.",
                                accent="cyan",
                                diagram_stage=len(row_chunk),
                                narration=f"Let us review the remaining {len(row_chunk)} comparison rows for {board.title}.",
                            )
                        ],
                    )
                out.append(b_copy)
        else:
            out.append(board)
    return out


def sanitize_episode_script(
    script: EpisodeScript,
    ep_num: int,
    total_episodes: Optional[int] = None,
) -> EpisodeScript:
    """Enforce dynamic VIDEO X OF N labeling, ASCII pills, flowchart reveals, Pause & Predict, and Cheat Sheet."""
    ep_num = int(ep_num)
    tot = int(total_episodes or script.total_episodes or MAX_EPISODES)
    tot = max(1, tot)
    script.ep_num = ep_num
    script.total_episodes = tot
    script.episode_label = f"VIDEO {ep_num} OF {tot}"
    script.title = fix_math_spelling(script.title.strip())
    script.subtitle = fix_math_spelling((script.subtitle or "").strip())

    # Replace stale "of 9" / "of 10" counts in narration when dynamic total != 10
    of_wrong = re.compile(r"\b(video|episode|ep)\s*(\d+)\s*of\s*(?:9|10)\b", re.IGNORECASE)
    for b_idx, board in enumerate(script.boards, start=1):
        board.board_num = b_idx
        board.section_tag = fix_math_spelling((board.section_tag or "").strip()).upper()
        board.title = fix_math_spelling((board.title or "").strip())
        if board.cheat_sheet:
            board.is_cheat_sheet = True
            board.cheat_sheet.core_definition = fix_math_spelling(board.cheat_sheet.core_definition.strip())
            board.cheat_sheet.top_exam_trap = fix_math_spelling(board.cheat_sheet.top_exam_trap.strip())
            board.cheat_sheet.mini_flow = [fix_math_spelling(s.strip()) for s in board.cheat_sheet.mini_flow if s.strip()][:5]

        if board.diagram:
            board.diagram.title = fix_math_spelling((board.diagram.title or "").strip())
            board.diagram.cutout_note = fix_math_spelling((board.diagram.cutout_note or "").strip())
            board.diagram.result_label = fix_math_spelling((board.diagram.result_label or "").strip())
            if board.diagram.diagram_type == "flowchart" and not board.diagram.nodes:
                parts: List[str] = []
                for candidate in [*(bt.equation for bt in board.beats), *(bt.text for bt in board.beats), board.title]:
                    parts = split_flowchart_chain(candidate)
                    if parts:
                        break
                if parts:
                    palette = ["amber", "cyan", "green", "cyan", "green", "amber"]
                    board.diagram.nodes = [DiagramNode(label=p, sublabel="", color=palette[i % len(palette)]) for i, p in enumerate(parts)]
                    board.diagram.edges = [DiagramEdge(from_idx=i, to_idx=i + 1, label="", color="amber") for i in range(len(parts) - 1)]
                if not board.diagram.nodes:
                    board.diagram = None

        for bt_idx, beat in enumerate(board.beats, start=1):
            beat.beat_num = bt_idx
            raw_tag = fix_math_spelling((beat.tag or "").strip()).upper()
            beat.tag = re.sub(r"[^A-Z0-9\s\-+/'&:.]", "", raw_tag).strip()
            beat.text = normalize_exam_tag_display(fix_math_spelling((beat.text or "").strip()))
            beat.sub_points = [normalize_exam_tag_display(fix_math_spelling(sp.strip())) for sp in (beat.sub_points or []) if sp and sp.strip()][:4]
            narr = normalize_exam_tag_display(fix_math_spelling((beat.narration or "").strip()))
            if tot != 10:
                narr = of_wrong.sub(rf"\1 {ep_num} of {tot}", narr)
            else:
                narr = re.sub(r"\b(video|episode|ep)\s*(\d+)\s*of\s*9\b", rf"\1 {ep_num} of {tot}", narr, flags=re.IGNORECASE)
            beat.narration = narr

            # Ensure Pause & Predict audio silence triggers cleanly when narration cues a pause
            if _PAUSE_CUE_RE.search(beat.narration) and beat.pause_after_sec < PAUSE_AND_PREDICT_SEC:
                beat.pause_after_sec = PAUSE_AND_PREDICT_SEC

            eq = (beat.equation or "").strip()
            eq = re.sub(r"\\(?:color|textcolor)\{[^{}]*\}\{([^{}]*)\}", r"\1", eq).strip("$").strip()
            beat.equation = eq

        # Guarantee progressive flowchart reveals ALL nodes visibly by the final beat of its board
        if board.diagram and board.diagram.diagram_type == "flowchart" and board.diagram.nodes and board.beats:
            n_nodes = len(board.diagram.nodes)
            n_beats = len(board.beats)
            prev_stage = 0
            for idx, bt in enumerate(board.beats):
                target = n_nodes if idx == n_beats - 1 else max(
                    bt.diagram_stage,
                    prev_stage,
                    max(1, min(n_nodes, int(((idx + 1) * n_nodes + n_beats - 1) // n_beats))),
                )
                bt.diagram_stage = min(n_nodes, max(1, target))
                prev_stage = bt.diagram_stage

    script.boards = _split_overflow_comparison_boards(script.boards, max_rows_per_board=5)
    _ensure_cheat_sheet_board(script)
    # Re-index board_num cleanly after any stripping, continuation splits, or appended cheat sheet
    for b_idx, board in enumerate(script.boards, start=1):
        board.board_num = b_idx
    return script


# ---------------------------------------------------------------------------
# Public Planner & Scripter APIs
# ---------------------------------------------------------------------------


def plan_unit_episodes(
    pdf_text: str,
    semester: str,
    subject_code: str,
    unit_tag: str,
    api_key: str,
    model: str,
    status_cb: StatusCallback = None,
) -> SyllabusPlan:
    """Split the uploaded Unit PDF dynamically into 5–7 natural lecture-sized episodes."""
    if status_cb:
        status_cb(f"Planning {MIN_EPISODES}–{MAX_EPISODES} natural episodes from Unit PDF...")
    client = _build_client(api_key)
    user_prompt = (
        f"CONTEXT:\n"
        f"- Semester: {semester}\n"
        f"- Subject Code: {subject_code}\n"
        f"- Unit: {unit_tag}\n\n"
        f"TASK:\n"
        f"Split the following Unit PDF naturally into **{MIN_EPISODES} to {MAX_EPISODES} non-overlapping lecture episodes** "
        f"based on topic density (merge thin sub-topics instead of padding to 10). "
        f"Assign exact sequential `pdf_pages` (e.g., 'Pages 1-14', 'Pages 15-26'). "
        f"Every topic must come 100% from the PDF text below.\n\n"
        f"=== UPLOADED UNIT PDF TEXT (SOLE SOURCE OF TRUTH) ===\n"
        f"{pdf_text}\n"
        f"=== END OF PDF TEXT ==="
    )
    plan, used_model = _generate_structured_json(
        client=client,
        model=model,
        system_prompt=PLAN_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema_cls=SyllabusPlan,
        status_cb=status_cb,
    )
    plan.used_model = used_model
    if status_cb:
        status_cb(f"Planned {len(plan.episodes)} episodes via {used_model}.")
    return _sanitize_plan(plan)


# Backward-compatible alias
plan_ten_episodes = plan_unit_episodes


def generate_episode_script(
    pdf_text: str,
    semester: str,
    subject_code: str,
    unit_tag: str,
    episode: EpisodePlanItem,
    all_episodes: List[EpisodePlanItem],
    api_key: str,
    model: str,
    unit_title: str = "",
    key_label: str = "Key 1",
    use_strict_tier: bool = False,
    gap_topics: Optional[List[str]] = None,
    sliced_text_override: Optional[str] = None,
    pyq_context_text: str = "",
    status_cb: StatusCallback = None,
) -> EpisodeScript:
    """
    Generate a strictly isolated, high-retention progressive blackboard script.
    - When use_strict_tier=True: uses HIGH_TIER locked strictly to `model` (NEVER downgrades to Flash-Lite),
      and routes auto-trimming to LOW_TIER (gemini-3.5-flash-lite -> gemini-3.1-flash-lite).
    - Passes ONLY the assigned IN_SYLLABUS page slice + FORBIDDEN_TOPICS.
    - Synthesizes any SYLLABUS_GAP topics accurately when provided.
    """
    total_episodes = max(1, len(all_episodes))
    if sliced_text_override is not None:
        sliced_text = sliced_text_override
        page_note = f"Gatekept IN_SYLLABUS slice ({episode.pdf_pages})"
    else:
        sliced_text, matched_pages = slice_pdf_pages(pdf_text, episode.pdf_pages)
        page_note = (
            f"Isolated PDF pages {matched_pages[0]}–{matched_pages[-1]} ({len(matched_pages)} pages)"
            if matched_pages
            else f"Page range '{episode.pdf_pages or 'full'}'"
        )

    if status_cb:
        status_cb(
            f"Scripting EP {episode.ep_num:02d}/{total_episodes} ({page_note}) via {model}..."
        )
    client = None if use_strict_tier else _build_client(api_key)

    forbidden_block = build_forbidden_topics_text(episode, all_episodes)
    context_line = (
        f"This episode belongs to {unit_title or unit_tag} ({semester}, {subject_code}). "
        f"It covers ONLY '{episode.title}' ({episode.pdf_pages}): {episode.scope_summary}"
    )
    gap_block = ""
    if gap_topics:
        gap_block = (
            "\nSYLLABUS_GAP TOPICS (missing from base PDF — synthesize accurate university-level content "
            "matching official syllabus wording ONLY for these topics):\n"
            + "\n".join(f"  - {g}" for g in gap_topics)
            + "\n"
        )

    pyq_block = ""
    if pyq_context_text:
        pyq_block = f"\n{pyq_context_text.strip()}\n"

    user_prompt = (
        f"2-SENTENCE CONTEXT:\n{context_line}\n\n"
        f"TARGET EPISODE: VIDEO {episode.ep_num} OF {total_episodes}\n"
        f"KEY TERMS (this episode ONLY): {', '.join(episode.key_terms)}\n"
        f"{gap_block}{pyq_block}\n"
        f"FORBIDDEN_TOPICS (DO NOT teach, summarize, repeat, or write exam questions for ANY of these):\n"
        f"{forbidden_block}\n\n"
        f"REQUIREMENTS:\n"
        f"1. Follow rhythm: Hook / Visual Intuition -> Core Concept & Diagram -> Simple Example -> Exam Trap -> Exam Walkthrough (2M/4M/12M SRM pattern with 2-3 `sub_points`) -> Final 1-Page Cheat Sheet (`is_cheat_sheet: true`).\n"
        f"2. Cap every on-screen `beat.text` to <=10–12 words. Put conversational explanations ('you/we') strictly in `narration`.\n"
        f"3. Include at least ONE Pause & Predict beat (`pause_after_sec: 2.0`, narrator says 'pause and think' before revealing the trap/2M/4M answer).\n"
        f"4. Word count: **>= {MIN_WORDS_GUARD} words** (floor ~5.5–6 min for compact topics) and **{TARGET_WORDS_MIN}–{TARGET_WORDS_MAX} words** for rich topics. Never exceed {MAX_WORDS_GUARD}.\n"
        f"5. Use ONLY the assigned page slice below" + (" plus listed SYLLABUS_GAP topics.\n\n" if gap_topics else " (zero outside topics).\n\n") +
        f"=== ASSIGNED PDF PAGE SLICE ({episode.pdf_pages}) ===\n"
        f"{sliced_text or '(No base PDF pages — rely strictly on listed SYLLABUS_GAP topics.)'}\n"
        f"=== END OF ASSIGNED PAGE SLICE ==="
    )

    if use_strict_tier:
        script, primary_model = call_tier_structured_json(
            api_key=api_key, tier="HIGH", locked_high_model=model, key_label=key_label,
            system_prompt=EPISODE_SYSTEM_PROMPT, user_prompt=user_prompt,
            schema_cls=EpisodeScript, status_cb=status_cb,
        )
    else:
        script, primary_model = _generate_structured_json(
            client=client, model=model, system_prompt=EPISODE_SYSTEM_PROMPT,
            user_prompt=user_prompt, schema_cls=EpisodeScript, status_cb=status_cb,
        )
    models_used: List[str] = [primary_model]
    script.used_model = primary_model
    script.models_used = list(models_used)
    script = check_and_strip_forbidden_topics(script, episode, all_episodes)
    script = sanitize_episode_script(script, ep_num=episode.ep_num, total_episodes=total_episodes)

    # Flexible Word-Count Floor Guard (expand ONLY if < 750 words or < 12 beats)
    expansion_round = 0
    while (
        (script.total_words < MIN_WORDS_GUARD or script.total_beats < MIN_BEATS_PER_EPISODE)
        and expansion_round < 2
    ):
        expansion_round += 1
        needed_words = max(160, MIN_WORDS_GUARD - script.total_words + 120)
        if status_cb:
            status_cb(
                f"Floor guard ({script.total_words} words < {MIN_WORDS_GUARD} or {script.total_beats} beats < {MIN_BEATS_PER_EPISODE}) — "
                f"deepening assigned pages only (pass {expansion_round}/2)..."
            )
        existing_summary = "\n".join(
            f"  Board {b.board_num}: {b.title} | questions: {[bt.text for bt in b.beats if bt.kind == 'question']}"
            for b in script.boards
        )
        expand_prompt = (
            f"2-SENTENCE CONTEXT:\n{context_line}\n{gap_block}\n"
            f"CURRENT DRAFT: {script.total_words} words, {script.total_beats} beats.\n"
            f"ALREADY COVERED (do NOT repeat any existing board or exam question!):\n{existing_summary}\n\n"
            f"FORBIDDEN_TOPICS (DO NOT touch ANY of these):\n{forbidden_block}\n\n"
            f"TASK:\n"
            f"Add 1 to 2 new progressive boards adding ~{needed_words} new spoken words using ONLY deeper worked examples, "
            f"visual diagrams, or exam traps from the assigned page slice below.\n\n"
            f"=== ASSIGNED PDF PAGE SLICE ({episode.pdf_pages}) ===\n"
            f"{sliced_text or '(Synthesize strictly from listed SYLLABUS_GAP topics.)'}\n"
            f"=== END OF ASSIGNED PAGE SLICE ==="
        )
        if use_strict_tier:
            patch, exp_model = call_tier_structured_json(
                api_key=api_key, tier="HIGH", locked_high_model=model, key_label=key_label,
                system_prompt=EXPAND_SYSTEM_PROMPT, user_prompt=expand_prompt,
                schema_cls=ExpansionPatch, status_cb=status_cb,
            )
        else:
            patch, exp_model = _generate_structured_json(
                client=client, model=model, system_prompt=EXPAND_SYSTEM_PROMPT,
                user_prompt=expand_prompt, schema_cls=ExpansionPatch, status_cb=status_cb,
            )
        if exp_model not in models_used:
            models_used.append(exp_model)
        if patch.extra_boards:
            if script.boards and script.boards[-1].is_cheat_sheet:
                cheat = script.boards.pop()
                script.boards.extend(patch.extra_boards)
                script.boards.append(cheat)
            else:
                script.boards.extend(patch.extra_boards)
            script = check_and_strip_forbidden_topics(script, episode, all_episodes)
            script = sanitize_episode_script(script, ep_num=episode.ep_num, total_episodes=total_episodes)

    # Upper Word-Count Guard — routes auto-trimming to LOW_TIER in strict tier mode
    if script.total_words > MAX_WORDS_GUARD:
        target_ratio = (TARGET_WORDS_MIN + TARGET_WORDS_MAX) / 2.0 / script.total_words
        if status_cb:
            status_cb(
                f"Upper word guard ({script.total_words} words > {MAX_WORDS_GUARD}) — "
                f"trimming filler via LOW_TIER toward {TARGET_WORDS_MIN}–{TARGET_WORDS_MAX} words..."
            )
        lines_payload = [
            f"[Board {b.board_num}, Beat {bt.beat_num}] (now {len((bt.narration or '').split())}w -> target ~{max(18, int(round(len((bt.narration or '').split()) * target_ratio)))}w): {bt.narration}"
            for b in script.boards
            for bt in b.beats
        ]
        tighten_prompt = (
            f"EPISODE: VIDEO {episode.ep_num} OF {total_episodes} — {episode.title}\n"
            f"CURRENT TOTAL: {script.total_words} words -> TARGET: {TARGET_WORDS_MIN}-{TARGET_WORDS_MAX} words.\n"
            f"Trim redundant filler ONLY — keep all facts, Pause & Predict cues, traps, and 2M/4M/12M checkpoints.\n\n"
            + "\n".join(lines_payload)
        )
        try:
            if use_strict_tier:
                t_patch, tight_model = call_tier_structured_json(
                    api_key=api_key, tier="LOW", key_label=key_label,
                    system_prompt=TIGHTEN_SYSTEM_PROMPT, user_prompt=tighten_prompt,
                    schema_cls=TightenPatch, status_cb=status_cb,
                )
            else:
                t_patch, tight_model = _generate_structured_json(
                    client=client, model=model, system_prompt=TIGHTEN_SYSTEM_PROMPT,
                    user_prompt=tighten_prompt, schema_cls=TightenPatch, status_cb=status_cb,
                )
            if tight_model not in models_used:
                models_used.append(tight_model)
            by_key = {(it.board_num, it.beat_num): it.narration.strip() for it in t_patch.items if it.narration.strip()}
            for b in script.boards:
                for bt in b.beats:
                    if (b.board_num, bt.beat_num) in by_key:
                        bt.narration = by_key[(b.board_num, bt.beat_num)]
            script = sanitize_episode_script(script, ep_num=episode.ep_num, total_episodes=total_episodes)
        except Exception as exc:
            if status_cb:
                status_cb(f"Tighten pass skipped cleanly ({exc}); keeping validated script.")

    script.used_model = primary_model
    script.models_used = list(models_used)
    if status_cb:
        status_cb(
            f"Script locked via {primary_model}: {len(script.boards)} boards, "
            f"{script.total_beats} beats, {script.total_words} words."
        )
    return script
