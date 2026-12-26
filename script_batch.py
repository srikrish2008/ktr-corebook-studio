"""Standalone Groq script-generation batch runner (split from zero-LLM rendering).

Features:
  - Reads ground truth first: queue/<unit>/syllabus.txt and queue/<unit>/invariants.json
    (falls back cleanly to generic mode if absent), plus queue/<unit>/pyq_bank.json.
    NEVER truncates syllabus.txt sessions or invariants.json formulas.
  - Compliant single-account Groq router across per-model pools:
      ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
    with in-memory daily exhaustion tracking (no 65s sleep loops on dead daily pools)
    and conservative token guard ensuring est_input_tokens + max_tokens <= 7500.
  - Optional cross-model conceptual audit via OPENROUTER_API_KEY (skips cleanly if unset).
  - Hard retry budget: max 2 transient retries/model/call; max 2 QA rewrites (3 attempts/ep).
  - Saves verbatim UnitSpine (unit_spine.json), EpisodeScript (_scripts/EPXX_script.json),
    and qa_report.json so `kaggle_batch.py --render-only` consumes them with zero glue.

CLI:
  python script_batch.py --unit SEM2-eee_U1 [--queue-dir queue] [--out-dir output]
      [--only-eps 1,2] [--force] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import ValidationError

try:
    from json_repair import repair_json as _repair_json  # type: ignore
except ImportError:  # pragma: no cover
    _repair_json = None

from engine.config import (
    APP_ROOT,
    MAX_EPISODES,
    MIN_EPISODES,
    normalize_unit,
    sanitize_code,
    sanitize_semester,
)
from engine.llm_planner import EpisodeScript
from engine.pdf_extractor import extract_pdf_bytes, slice_pdf_pages
from engine.qa_gate import _keyword_matches, audit_episode, audit_unit
from engine.syllabus_gate import (
    SPINE_SYSTEM_PROMPT,
    UnitSpine,
    _SpineLLMOutput,
    _populate_forbidden_and_sanitize,
    validate_unit_spine,
)


def _autoload_dotenv(env_path: Optional[Path] = None) -> None:
    """Auto-load .env at startup (python-dotenv with tiny built-in fallback; never overrides existing env)."""
    target = env_path or (APP_ROOT / ".env")
    if not target.is_file():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=target, override=False)
        return
    except ImportError:
        pass
    for raw_line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_autoload_dotenv()


def _missing_spine_sessions(spine: UnitSpine, invariants: Optional[Dict[str, Any]]) -> List[str]:
    """Return formatted list of invariants.json sessions not covered by any episode in unit_spine.json."""
    if not invariants or not isinstance(invariants.get("sessions"), list):
        return []
    combined = " \n ".join(
        " ".join([
            ep.title or "",
            ep.scope_summary or "",
            " ".join(ep.key_terms or []),
            " ".join(ep.gap_topics or []),
        ])
        for ep in (spine.episodes or [])
    ).lower()
    missing: List[str] = []
    for sess in invariants["sessions"]:
        if not isinstance(sess, dict):
            continue
        sid = str(sess.get("id") or "").strip()
        stitle = str(sess.get("title") or "").strip()
        kws = [str(k) for k in (sess.get("keywords") or []) if str(k).strip()]
        if kws and not any(_keyword_matches(kw, combined) for kw in kws):
            missing.append(f"{sid}: {stitle} (keywords: {', '.join(kws[:5])})")
    return missing

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"

GROQ_MODEL_PRIORITY: List[str] = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]

MAX_TOTAL_TOKENS = 7500
MIN_COMPLETION_TOKENS = 600
DEFAULT_REQUESTED_MAX_TOKENS = 3800
MAX_TRANSIENT_RETRIES_PER_MODEL = 2
MAX_QA_REWRITES = 2  # 3 total generation attempts max per episode


def _log(msg: str) -> None:
    print(f"[SCRIPT] {msg}", flush=True)


def estimate_tokens(text: str) -> int:
    """Conservative token estimator (~3.4 chars/token + small message overhead)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / 3.4)) + 24


def compute_safe_max_tokens(
    system_prompt: str,
    user_prompt: str,
    requested_max_tokens: int = DEFAULT_REQUESTED_MAX_TOKENS,
    token_budget: int = MAX_TOTAL_TOKENS,
) -> Tuple[int, int]:
    """Return (est_input_tokens, safe_max_tokens) guaranteeing est_in + safe_max <= token_budget."""
    est_in = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
    available = token_budget - est_in
    safe_max = max(0, min(int(requested_max_tokens), available))
    return est_in, safe_max


def _parse_json_salvage(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from LLM output, using json_repair if available."""
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    txt = txt.strip()
    # Try direct json.loads first
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Slice outermost {...}
    start = txt.find("{")
    end = txt.rfind("}")
    frag = txt[start : end + 1] if (start != -1 and end > start) else txt
    try:
        obj = json.loads(frag)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    if _repair_json is not None:
        repaired = _repair_json(frag, return_objects=True)
        if isinstance(repaired, dict):
            return repaired
        if isinstance(repaired, str):
            obj = json.loads(repaired)
            if isinstance(obj, dict):
                return obj
    raise json.JSONDecodeError("Could not parse valid JSON object from response", txt[:120], 0)


def _extract_failed_generation(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("failed_generation"), str):
            return err["failed_generation"].strip()
        if isinstance(body.get("failed_generation"), str):
            return body["failed_generation"].strip()
    msg = str(exc)
    if "failed_generation" in msg:
        m = re.search(r'["\']failed_generation["\']\s*:\s*["\']((?:\\.|[^"\'\\])*)["\']', msg, flags=re.DOTALL)
        if m:
            try:
                return bytes(m.group(1), "utf-8").decode("unicode_escape").strip()
            except Exception:
                return m.group(1).strip()
    return ""


def _is_daily_exhausted(exc: Exception) -> bool:
    low = str(exc).lower()
    return any(
        tok in low
        for tok in ("tpd", "rpd", "tokens per day", "requests per day", "per day", "daily", "quota exceeded")
    )


def _is_rate_limit(exc: Exception) -> bool:
    low = str(exc).lower()
    name_low = type(exc).__name__.lower()
    return "ratelimit" in name_low or "429" in low or "rate_limit" in low or "rate limit" in low or "tpm" in low


def _is_json_400(exc: Exception) -> bool:
    low = str(exc).lower()
    name_low = type(exc).__name__.lower()
    is_400 = getattr(exc, "status_code", None) == 400 or "400" in low or "badrequest" in name_low
    return is_400 and (
        "failed to validate json" in low
        or "failed to generate json" in low
        or "json_validate_failed" in low
    )


def _format_validation_err(ve: ValidationError) -> str:
    lines: List[str] = []
    for err in ve.errors()[:8]:
        loc = ".".join(str(p) for p in err.get("loc", ()))
        lines.append(f"- {loc}: {err.get('msg', '')}")
    return "\n".join(lines) or str(ve)[:400]


def _coerce_spine_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    eps = []
    for idx, ep in enumerate(data.get("episodes") or [], start=1):
        if not isinstance(ep, dict):
            continue
        in_p = []
        for p in (ep.get("in_syllabus_pages") or []):
            try:
                pv = int(p)
                if pv >= 1:
                    in_p.append(pv)
            except (TypeError, ValueError):
                pass
        src = str(ep.get("source") or "pdf").strip().lower()
        if src not in ("pdf", "ai_synthesized", "mixed"):
            src = "pdf"
        eps.append({
            "ep_num": int(ep.get("ep_num") or idx),
            "title": str(ep.get("title") or f"Episode {idx}").strip(),
            "pdf_pages": str(ep.get("pdf_pages") or "").strip(),
            "in_syllabus_pages": in_p,
            "scope_summary": str(ep.get("scope_summary") or "").strip(),
            "key_terms": [str(t).strip() for t in (ep.get("key_terms") or []) if str(t).strip()],
            "gap_topics": [str(t).strip() for t in (ep.get("gap_topics") or []) if str(t).strip()],
            "source": src,
            "forbidden_topics": [],
        })
    return {
        "unit_title": str(data.get("unit_title") or "Unit").strip(),
        "episodes": eps,
        "syllabus_gaps": data.get("syllabus_gaps") or [],
        "page_classifications": data.get("page_classifications") or [],
    }


def _coerce_episode_dict(data: Dict[str, Any], ep_num: int, total_eps: int) -> Dict[str, Any]:
    out = dict(data)
    out["ep_num"] = ep_num
    out["total_episodes"] = total_eps
    out["episode_label"] = f"VIDEO {ep_num} OF {total_eps}"
    out.setdefault("title", f"Episode {ep_num}")
    out.setdefault("subtitle", "")
    boards = []
    for bi, b in enumerate(out.get("boards") or [], start=1):
        if not isinstance(b, dict):
            continue
        bc = dict(b)
        bc["board_num"] = int(bc.get("board_num") or bi)
        bc.setdefault("title", f"Board {bi}")
        beats = []
        for bti, bt in enumerate(bc.get("beats") or [], start=1):
            if not isinstance(bt, dict):
                continue
            btc = dict(bt)
            btc["beat_num"] = int(btc.get("beat_num") or bti)
            btc.setdefault("kind", "line")
            btc.setdefault("tag", "")
            btc.setdefault("text", "")
            btc.setdefault("equation", "")
            btc.setdefault("accent", "white")
            btc.setdefault("narration", "")
            beats.append(btc)
        bc["beats"] = beats
        boards.append(bc)
    out["boards"] = boards
    return out


# ---------------------------------------------------------------------------
# Single-Account Multi-Model Groq Router
# ---------------------------------------------------------------------------

@dataclass
class SingleKeyGroqRouter:
    api_key: str
    models: List[str] = field(default_factory=lambda: list(GROQ_MODEL_PRIORITY))
    token_budget: int = MAX_TOTAL_TOKENS
    min_interval_sec: float = 2.0
    max_transient_retries: int = MAX_TRANSIENT_RETRIES_PER_MODEL
    sleep_fn: Callable[[float], None] = time.sleep
    time_fn: Callable[[], float] = time.monotonic
    exhausted_models: Set[str] = field(default_factory=set)
    model_cooldowns: Dict[str, float] = field(default_factory=dict)
    _last_call_at: Dict[str, float] = field(default_factory=dict)

    def call_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        requested_max_tokens: int = DEFAULT_REQUESTED_MAX_TOKENS,
        validator: Optional[Callable[[Dict[str, Any]], Any]] = None,
        label: str = "LLM",
    ) -> Tuple[Any, str]:
        """Call Groq models in priority order using a single GROQ_API_KEY."""
        from openai import OpenAI  # type: ignore

        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is missing. Set it in your environment before running script_batch.py.")

        eligible = [m for m in self.models if m not in self.exhausted_models]
        if not eligible:
            raise RuntimeError(
                f"All Groq models in pool are exhausted for the day: {self.models}"
            )

        last_exc: Optional[Exception] = None
        with OpenAI(api_key=self.api_key, base_url=GROQ_BASE_URL) as client:
            for model in eligible:
                if model in self.exhausted_models:
                    continue
                now = self.time_fn()
                cd_until = self.model_cooldowns.get(model, 0.0)
                if cd_until > now:
                    wait_cd = min(10.0, cd_until - now)
                    _log(f"[COOLDOWN] {model} cooling down ({wait_cd:.1f}s remaining) — trying next model.")
                    continue

                is_gpt_oss = "gpt-oss" in model.lower()
                use_reasoning_effort = is_gpt_oss
                response_format_mode = "json_object"
                cur_user = user_prompt
                transient_fails = 0

                # Hard cap per model: 1 initial + max_transient_retries attempts
                for attempt in range(1, self.max_transient_retries + 2):
                    est_in, safe_max = compute_safe_max_tokens(
                        system_prompt, cur_user, requested_max_tokens, self.token_budget
                    )
                    available_tok = self.token_budget - est_in
                    if available_tok < MIN_COMPLETION_TOKENS or safe_max <= 0:
                        raise RuntimeError(
                            f"Token guard blocked call ({label}): est_input_tokens={est_in} leaves only "
                            f"{available_tok} completion tokens inside {self.token_budget} total budget."
                        )

                    # Gentle per-model pacing
                    prev_t = self._last_call_at.get(model, 0.0)
                    gap = self.time_fn() - prev_t
                    if prev_t > 0 and gap < self.min_interval_sec:
                        self.sleep_fn(self.min_interval_sec - gap)

                    _log(
                        f"[GROQ] {label} -> {model} (attempt {attempt}/{self.max_transient_retries + 1}, "
                        f"fmt={response_format_mode}, in~{est_in}, max_tok={safe_max}, sum={est_in + safe_max})"
                    )
                    req_kwargs: Dict[str, Any] = {
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": cur_user},
                        ],
                    }
                    if is_gpt_oss:
                        req_kwargs["max_completion_tokens"] = safe_max
                        if use_reasoning_effort:
                            req_kwargs["reasoning_effort"] = "low"
                    else:
                        req_kwargs["max_tokens"] = safe_max
                    if response_format_mode == "json_object":
                        req_kwargs["response_format"] = {"type": "json_object"}

                    raw_text = ""
                    try:
                        self._last_call_at[model] = self.time_fn()
                        resp = client.chat.completions.create(**req_kwargs)
                        choice0 = resp.choices[0]
                        raw_text = (choice0.message.content or "").strip()
                        if not raw_text:
                            fin = getattr(choice0, "finish_reason", "unknown")
                            raise RuntimeError(f"Empty content from {model} (finish_reason={fin})")
                    except Exception as exc:
                        last_exc = exc
                        err_low = str(exc).lower()

                        if _is_daily_exhausted(exc):
                            self.exhausted_models.add(model)
                            _log(f"[DAILY CAP] {model} exhausted for today — skipping immediately to next model.")
                            break

                        if use_reasoning_effort and "reasoning_effort" in err_low:
                            use_reasoning_effort = False
                            _log(f"[GROQ] {model}: reasoning_effort unsupported — retrying without it.")
                            continue

                        if _is_json_400(exc):
                            fg = _extract_failed_generation(exc)
                            if fg:
                                try:
                                    parsed = _parse_json_salvage(fg)
                                    out_val = validator(parsed) if validator else parsed
                                    _log(f"[GROQ 400 RECOVERED] Salvaged failed_generation from {model}.")
                                    return out_val, model
                                except Exception as salv_exc:
                                    _log(
                                        f"[GROQ 400] {model} failed_generation unusable "
                                        f"({fg[:160]!r}): {salv_exc}"
                                    )
                            if response_format_mode == "json_object":
                                response_format_mode = "none"
                                _log(f"[GROQ 400] {model}: stepping down response_format json_object -> none.")
                            transient_fails += 1
                            if transient_fails <= self.max_transient_retries:
                                continue
                            break

                        if "empty content" in err_low:
                            if response_format_mode == "none":
                                response_format_mode = "json_object"
                                _log(f"[EMPTY CONTENT] {model}: switching none -> json_object.")
                            transient_fails += 1
                            if transient_fails <= self.max_transient_retries:
                                continue
                            break

                        if _is_rate_limit(exc):
                            self.model_cooldowns[model] = self.time_fn() + 30.0
                            _log(f"[RATE LIMIT] {model} hit transient 429 — rotating immediately to next model.")
                            break

                        transient_fails += 1
                        if transient_fails <= self.max_transient_retries:
                            wait_s = 2.0 * transient_fails
                            _log(f"[TRANSIENT] {model} error ({type(exc).__name__}): {str(exc)[:140]} — retry in {wait_s:.0f}s")
                            self.sleep_fn(wait_s)
                            continue
                        _log(f"[MODEL SKIP] {model} exceeded {self.max_transient_retries} transient retries — rotating.")
                        break

                    try:
                        parsed = _parse_json_salvage(raw_text)
                        out_val = validator(parsed) if validator else parsed
                        return out_val, model
                    except (json.JSONDecodeError, ValidationError, ValueError) as parse_exc:
                        last_exc = parse_exc
                        detail = _format_validation_err(parse_exc) if isinstance(parse_exc, ValidationError) else str(parse_exc)[:300]
                        _log(f"[PARSE/VALID ERROR] {model} attempt {attempt}: {detail}")
                        transient_fails += 1
                        if transient_fails <= self.max_transient_retries:
                            cur_user = (
                                f"{user_prompt}\n\n"
                                f"FIX ONLY THESE JSON/SCHEMA ERRORS AND RETURN ONE VALID JSON OBJECT:\n{detail}"
                            )
                            continue
                        break

        raise last_exc if last_exc else RuntimeError(f"All eligible Groq models failed for {label}.")


# ---------------------------------------------------------------------------
# Optional OpenRouter Cross-Model Audit
# ---------------------------------------------------------------------------

def run_openrouter_audit(
    ep_dict: Dict[str, Any],
    invariants: Optional[Dict[str, Any]],
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Run one compact conceptual audit via OpenRouter if OPENROUTER_API_KEY is configured."""
    key = (api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")).strip()
    if not key:
        _log("[AUDIT] OPENROUTER_API_KEY not set — skipping optional cross-model audit.")
        return None
    chosen_model = (model or os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)).strip() or DEFAULT_OPENROUTER_MODEL
    from openai import OpenAI  # type: ignore

    inv_hint = json.dumps(
        {
            "course_code": (invariants or {}).get("course_code"),
            "regulation": (invariants or {}).get("regulation"),
            "canonical_formulas": (invariants or {}).get("canonical_formulas", {}),
        },
        ensure_ascii=False,
    )
    sys_p = (
        "You are a strict university subject auditor. Return ONLY JSON: "
        '{"ok": true/false, "issues": ["short concrete conceptual error"]}.'
    )
    usr_p = (
        f"Check this episode for formula swaps, wrong course code/regulation, or factual errors.\n"
        f"INVARIANTS: {inv_hint[:2500]}\n"
        f"EPISODE: {json.dumps(ep_dict, ensure_ascii=False)[:4000]}"
    )
    try:
        with OpenAI(api_key=key, base_url=OPENROUTER_BASE_URL) as client:
            resp = client.chat.completions.create(
                model=chosen_model,
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                max_tokens=400,
                response_format={"type": "json_object"},
            )
        raw = (resp.choices[0].message.content or "").strip()
        parsed = _parse_json_salvage(raw)
        _log(f"[AUDIT] OpenRouter ({chosen_model}) ok={parsed.get('ok')} issues={len(parsed.get('issues') or [])}")
        return parsed
    except Exception as exc:
        _log(f"[AUDIT WARN] OpenRouter audit skipped due to error: {exc}")
        return None


# ---------------------------------------------------------------------------
# Ground-Truth Loading & Non-Truncating Prompt Builders
# ---------------------------------------------------------------------------

def _parse_unit_meta(unit_id: str) -> Tuple[str, str, str]:
    m = re.match(r"^([A-Za-z0-9]+)-([A-Za-z0-9]+)_([Uu]\d+)$", unit_id.strip())
    if m:
        return sanitize_semester(m.group(1)), sanitize_code(m.group(2)), normalize_unit(m.group(3))[1]
    return "SEM2", sanitize_code(unit_id), "U1"


def load_unit_ground_truth(unit_id: str, queue_root: Path) -> Dict[str, Any]:
    """Load syllabus.txt, invariants.json, pyq_bank.json, mastery_notes.pdf, unit_ppt.pdf."""
    unit_dir = queue_root / unit_id
    if not unit_dir.is_dir():
        raise FileNotFoundError(f"Queue unit directory not found: {unit_dir}")

    # syllabus.txt (preferred) — NEVER truncated
    syllabus_text = ""
    syllabus_path: Optional[Path] = None
    for name in ("syllabus.txt", "syllabus.json"):
        p = unit_dir / name
        if p.exists():
            syllabus_text = p.read_text(encoding="utf-8", errors="replace").strip()
            if syllabus_text:
                syllabus_path = p
                break
    if not syllabus_text and (unit_dir / "syllabus.pdf").exists():
        try:
            syllabus_text = extract_pdf_bytes((unit_dir / "syllabus.pdf").read_bytes(), "syllabus.pdf").full_text.strip()
            if syllabus_text:
                syllabus_path = unit_dir / "syllabus.pdf"
        except Exception as exc:
            _log(f"[WARN] Could not extract syllabus.pdf ({exc}) — continuing without it.")

    # invariants.json — NEVER truncated
    inv_path = unit_dir / "invariants.json"
    invariants: Optional[Dict[str, Any]] = None
    if inv_path.exists():
        invariants = json.loads(inv_path.read_text(encoding="utf-8"))

    # pyq_bank.json
    pyq_path = unit_dir / "pyq_bank.json"
    pyq_bank: Optional[Dict[str, Any]] = None
    if pyq_path.exists():
        pyq_bank = json.loads(pyq_path.read_text(encoding="utf-8"))

    # Source PDFs
    ppt_path = unit_dir / "unit_ppt.pdf"
    if not ppt_path.exists():
        ppt_path = unit_dir / "material.pdf"
    ppt_text = ""
    ppt_pages = 0
    if ppt_path.exists():
        extracted = extract_pdf_bytes(ppt_path.read_bytes(), ppt_path.name)
        ppt_text = extracted.full_text
        ppt_pages = extracted.page_count

    mn_path = unit_dir / "mastery_notes.pdf"
    mastery_text = ""
    if mn_path.exists():
        extracted_mn = extract_pdf_bytes(mn_path.read_bytes(), mn_path.name)
        mastery_text = extracted_mn.full_text

    return {
        "unit_id": unit_id,
        "unit_dir": unit_dir,
        "mode": "strict" if invariants is not None else "generic",
        "syllabus_path": syllabus_path,
        "syllabus_text": syllabus_text,
        "invariants_path": inv_path if invariants is not None else None,
        "invariants": invariants,
        "pyq_path": pyq_path if pyq_bank is not None else None,
        "pyq_bank": pyq_bank,
        "ppt_path": ppt_path if ppt_path.exists() else None,
        "ppt_text": ppt_text,
        "ppt_pages": ppt_pages,
        "mastery_path": mn_path if mn_path.exists() else None,
        "mastery_text": mastery_text,
    }


def _compact_invariants_block(invariants: Optional[Dict[str, Any]]) -> str:
    """Serialize invariants.json canonically WITHOUT dropping any session or formula."""
    if not invariants:
        return ""
    payload = {
        "course_code": invariants.get("course_code"),
        "regulation": invariants.get("regulation"),
        "unit_title": invariants.get("unit_title"),
        "sessions": [
            {"id": s.get("id"), "title": s.get("title")}
            for s in (invariants.get("sessions") or [])
        ],
        "canonical_formulas": invariants.get("canonical_formulas") or {},
        "banned_tokens": invariants.get("banned_tokens") or [],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _compact_ppt_outline(ppt_text: str, budget_chars: int) -> str:
    """Sample page snippets evenly across the entire PPT within budget_chars."""
    if not ppt_text or budget_chars <= 100:
        return ""
    page_re = re.compile(r"--- PDF PAGE (\d+) ---")
    parts = page_re.split(ppt_text)
    pages: List[Tuple[int, str]] = []
    if len(parts) >= 3:
        i = 1
        while i + 1 < len(parts):
            pnum = int(parts[i])
            body = re.sub(r"\s+", " ", parts[i + 1]).strip()
            body = re.sub(r"^\d{1,3}\s*", "", body).strip()
            if body:
                pages.append((pnum, body))
            i += 2
    if not pages:
        return re.sub(r"\s+", " ", ppt_text).strip()[:budget_chars]
    per_line = 52
    max_lines = max(4, budget_chars // (per_line + 10))
    if len(pages) > max_lines:
        step = (len(pages) - 1) / max(1, max_lines - 1)
        sampled = [pages[round(k * step)] for k in range(max_lines)]
    else:
        sampled = pages
    lines = [f"p{n}: {b[:per_line]}" for n, b in sampled]
    return "\n".join(lines)[:budget_chars]


def build_spine_prompts(gt: Dict[str, Any], token_budget: int = MAX_TOTAL_TOKENS) -> Tuple[str, str]:
    """Build spine prompts keeping syllabus.txt and invariants.json 100% UNTRUNCATED."""
    inv = gt.get("invariants")
    pyq = gt.get("pyq_bank") or {}
    code = (inv or {}).get("course_code") or pyq.get("course_code") or ""
    reg = (inv or {}).get("regulation") or pyq.get("regulation") or ""
    syl = gt.get("syllabus_text") or ""

    sys_prompt = (
        f"{SPINE_SYSTEM_PROMPT}\n"
        f"Return valid JSON ONLY (use single quotes inside text) matching:\n"
        '{"unit_title":"...","episodes":[{"ep_num":1,"title":"...","pdf_pages":"Pages 1-15",'
        '"in_syllabus_pages":[1,2],"scope_summary":"<=16 words","key_terms":["t1"],"gap_topics":[],"source":"pdf"}],'
        '"syllabus_gaps":[],"page_classifications":[]}'
    )

    fixed_parts = [
        f"UNIT: {gt['unit_id']} | COURSE_CODE: {code} | REGULATION: {reg} | PPT_PAGES: {gt['ppt_pages']}",
    ]
    if syl:
        fixed_parts.append(f"=== VERBATIM OFFICIAL SYLLABUS (DO NOT DROP ANY SESSION) ===\n{syl}")
    inv_block = _compact_invariants_block(inv)
    if inv_block:
        fixed_parts.append(f"=== CANONICAL INVARIANTS (UNTRUNCATED) ===\n{inv_block}")

    fixed_text = "\n\n".join(fixed_parts)
    # Reserve room for completion (>= 1800 tok) so ONLY the PPT excerpt adapts
    max_input_tok = token_budget - 1800
    rem_tok = max(0, max_input_tok - estimate_tokens(sys_prompt) - estimate_tokens(fixed_text))
    excerpt_chars = max(0, int(rem_tok * 3.0))

    digest = _compact_ppt_outline(gt.get("ppt_text") or "", excerpt_chars)
    user_prompt = fixed_text + (f"\n\n=== UNIT PPT SAMPLED OUTLINE ===\n{digest}" if digest else "")
    return sys_prompt, user_prompt


def build_episode_prompts(
    gt: Dict[str, Any],
    ep_num: int,
    total_episodes: int,
    ep_title: str,
    scope_summary: str,
    key_terms: Sequence[str],
    pdf_pages: str = "",
    forbidden_topics: Sequence[str] = (),
    qa_errors: Sequence[str] = (),
    token_budget: int = MAX_TOTAL_TOKENS,
) -> Tuple[str, str]:
    """Build EpisodeScript prompts keeping syllabus.txt and invariants.json 100% UNTRUNCATED."""
    inv = gt.get("invariants")
    pyq = gt.get("pyq_bank") or {}
    code = (inv or {}).get("course_code") or pyq.get("course_code") or ""
    reg = (inv or {}).get("regulation") or pyq.get("regulation") or ""
    syl = gt.get("syllabus_text") or ""

    sys_prompt = (
        "You are a crisp university chalkboard lecture scripter for KTR COREBOOK.\n"
        "STRICT RULES:\n"
        f"- Output episode_label EXACTLY as 'VIDEO {ep_num} OF {total_episodes}'.\n"
        f"- Use course_code='{code}' and regulation='{reg}' (never invent other regulation codes).\n"
        "- Follow EVERY formula in CANONICAL INVARIANTS verbatim. Never swap half-wave/full-wave or Star/Delta.\n"
        "- Never repeat sentences back-to-back. Never leave placeholders (TODO, TBD, {{...}}).\n"
        "- Never put literal double quotes inside string values; use single quotes.\n"
        "- Return ONLY one valid JSON object matching:\n"
        '{"ep_num":1,"total_episodes":6,"episode_label":"VIDEO 1 OF 6","title":"...","subtitle":"...",'
        f'"course_code":"{code}","regulation":"{reg}",'
        '"calculations":[{"expr":"4*12","expected":48}],'
        '"boards":[{"board_num":1,"section_tag":"CORE","title":"...","diagram":null,'
        '"is_cheat_sheet":false,"cheat_sheet":null,'
        '"beats":[{"beat_num":1,"kind":"line|formula|result|trap|question","tag":"KEY|TRAP|2M|4M|12M",'
        '"text":"<=12 words","sub_points":[],"equation":"","accent":"cyan","diagram_stage":0,'
        '"pause_after_sec":0.0,"narration":"clear spoken explanation"}]}]}'
    )

    fixed_parts = [
        f"EPISODE {ep_num} OF {total_episodes}: {ep_title}",
        f"SCOPE: {scope_summary} | KEY TERMS: {', '.join(key_terms)}",
    ]
    if forbidden_topics:
        fixed_parts.append("FORBIDDEN OTHER-EPISODE TOPICS: " + "; ".join(forbidden_topics[:8]))
    if syl:
        fixed_parts.append(f"=== VERBATIM OFFICIAL SYLLABUS (UNTRUNCATED) ===\n{syl}")
    inv_block = _compact_invariants_block(inv)
    if inv_block:
        fixed_parts.append(f"=== CANONICAL INVARIANTS (UNTRUNCATED) ===\n{inv_block}")
    if qa_errors:
        fixed_parts.append(
            "=== CRITICAL QA FIXES REQUIRED (fix ONLY what failed) ===\n"
            + "\n".join(f"- {e}" for e in qa_errors)
        )

    fixed_text = "\n\n".join(fixed_parts)
    # Reserve >= 2600 tokens for the episode script completion
    max_input_tok = token_budget - 2600
    rem_tok = max(0, max_input_tok - estimate_tokens(sys_prompt) - estimate_tokens(fixed_text))
    excerpt_chars = max(0, int(rem_tok * 3.0))

    slice_txt = ""
    if pdf_pages and gt.get("ppt_text"):
        sliced, matched = slice_pdf_pages(gt["ppt_text"], pdf_pages)
        if matched:
            slice_txt = sliced
    if not slice_txt:
        slice_txt = gt.get("mastery_text") or gt.get("ppt_text") or ""
    slice_clean = re.sub(r"\s+", " ", slice_txt).strip()[:excerpt_chars]

    user_prompt = fixed_text + (f"\n\n=== SOURCE EXCERPT ===\n{slice_clean}" if slice_clean else "")
    return sys_prompt, user_prompt


def _parse_only_eps(raw_args: Sequence[str]) -> Optional[Set[int]]:
    if not raw_args:
        return None
    nums: Set[int] = set()
    for item in raw_args:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                nums.add(int(tok))
    return nums or None


# ---------------------------------------------------------------------------
# Main Batch Orchestrator
# ---------------------------------------------------------------------------

def run_script_batch(
    unit_id: str,
    *,
    queue_root: Optional[Path | str] = None,
    out_dir: Optional[Path | str] = None,
    only_eps: Optional[Set[int]] = None,
    force: bool = False,
    dry_run: bool = False,
    router: Optional[SingleKeyGroqRouter] = None,
    openrouter_api_key: Optional[str] = None,
    openrouter_model: Optional[str] = None,
) -> Dict[str, Any]:
    q_root = Path(queue_root).resolve() if queue_root else (APP_ROOT / "queue")
    out_path = Path(out_dir).resolve() if out_dir else (APP_ROOT / "output" / unit_id)
    scripts_dir = out_path / "_scripts"
    spine_path = out_path / "unit_spine.json"
    qa_report_path = out_path / "qa_report.json"

    gt = load_unit_ground_truth(unit_id, q_root)
    semester, subject_code, unit_tag = _parse_unit_meta(unit_id)
    invariants = gt["invariants"]
    pyq_bank = gt["pyq_bank"]

    _log(
        f"Loaded {unit_id} | mode={gt['mode']} | syllabus={'YES' if gt['syllabus_text'] else 'NO'} "
        f"({len(gt['syllabus_text'])} chars) | invariants={'YES' if invariants else 'NO'} "
        f"| pyq_bank={'YES' if pyq_bank else 'NO'}"
    )

    if dry_run:
        sp_sys, sp_usr = build_spine_prompts(gt)
        sp_in, sp_max = compute_safe_max_tokens(sp_sys, sp_usr, DEFAULT_REQUESTED_MAX_TOKENS)
        ep_sys, ep_usr = build_episode_prompts(
            gt,
            ep_num=1,
            total_episodes=6,
            ep_title="Sample Episode 1",
            scope_summary="Dry-run token budget verification",
            key_terms=["KCL", "KVL"],
        )
        ep_in, ep_max = compute_safe_max_tokens(ep_sys, ep_usr, DEFAULT_REQUESTED_MAX_TOKENS)

        syl_in_sp = (not gt["syllabus_text"]) or (gt["syllabus_text"] in sp_usr)
        syl_in_ep = (not gt["syllabus_text"]) or (gt["syllabus_text"] in ep_usr)
        inv_block = _compact_invariants_block(invariants)
        inv_in_sp = (not inv_block) or (inv_block in sp_usr)
        inv_in_ep = (not inv_block) or (inv_block in ep_usr)

        report = {
            "dry_run": True,
            "unit": unit_id,
            "mode": gt["mode"],
            "spine_tokens": {"est_in": sp_in, "max_tokens": sp_max, "total": sp_in + sp_max},
            "episode_tokens": {"est_in": ep_in, "max_tokens": ep_max, "total": ep_in + ep_max},
            "syllabus_untruncated_in_spine": syl_in_sp,
            "syllabus_untruncated_in_episode": syl_in_ep,
            "invariants_untruncated_in_spine": inv_in_sp,
            "invariants_untruncated_in_episode": inv_in_ep,
            "status": "PASS" if (
                sp_in + sp_max <= MAX_TOTAL_TOKENS
                and ep_in + ep_max <= MAX_TOTAL_TOKENS
                and syl_in_sp and syl_in_ep and inv_in_sp and inv_in_ep
            ) else "FAIL",
        }
        _log(
            f"[DRY-RUN] spine: in~{sp_in} + max={sp_max} = {sp_in + sp_max}/{MAX_TOTAL_TOKENS} "
            f"| ep: in~{ep_in} + max={ep_max} = {ep_in + ep_max}/{MAX_TOTAL_TOKENS} "
            f"| syllabus_ok={syl_in_sp and syl_in_ep} | invariants_ok={inv_in_sp and inv_in_ep} "
            f"| status={report['status']}"
        )
        return report

    out_path.mkdir(parents=True, exist_ok=True)
    scripts_dir.mkdir(parents=True, exist_ok=True)

    active_router = router or SingleKeyGroqRouter(api_key=os.getenv("GROQ_API_KEY", "").strip())

    # 1. Load or build unit_spine.json
    spine: Optional[UnitSpine] = None
    if not force and spine_path.exists():
        loaded = UnitSpine.load(spine_path)
        try:
            validate_unit_spine(loaded, min_episodes=3)
            missing_sess = _missing_spine_sessions(loaded, invariants)
            if missing_sess:
                _log(
                    f"[WARN] Existing spine missing explicit keyword(s) for session(s): {missing_sess} "
                    "(keeping resumed spine; use --force to rebuild)."
                )
            spine = loaded
            _log(f"[RESUME] Loaded existing {spine_path} ({spine.total_episodes} episodes).")
        except RuntimeError as exc:
            _log(f"[WARN] Existing spine invalid ({exc}) — rebuilding.")

    if spine is None:
        sp_sys, sp_usr = build_spine_prompts(gt)

        def _val_spine(raw_dict: Dict[str, Any]) -> Tuple[_SpineLLMOutput, UnitSpine]:
            parsed = _SpineLLMOutput.model_validate(_coerce_spine_dict(raw_dict))
            built = _populate_forbidden_and_sanitize(
                raw=parsed,
                semester=semester,
                subject_code=subject_code,
                unit_tag=unit_tag,
                locked_high_model="groq-pool",
                used_model="groq-pool",
                official_syllabus_text=gt["syllabus_text"] or "mastery_notes + unit_ppt",
                base_material_name=gt["ppt_path"].name if gt["ppt_path"] else "",
                strict_syllabus_filter=bool(gt["syllabus_text"]),
            )
            validate_unit_spine(built, min_episodes=3)
            missing_sess = _missing_spine_sessions(built, invariants)
            if missing_sess:
                raise ValueError(
                    "unit_spine.json is missing required syllabus session(s): "
                    + "; ".join(missing_sess)
                    + ". Add/expand episodes so EVERY session is explicitly covered in title, scope_summary, or key_terms."
                )
            return parsed, built

        (_, spine), used_m = active_router.call_json(
            system_prompt=sp_sys,
            user_prompt=sp_usr,
            requested_max_tokens=1800,
            validator=_val_spine,
            label=f"{unit_id}/spine",
        )
        spine.used_model = used_m
        spine.locked_high_model = used_m
        spine.save(spine_path)
        _log(f"[SAVED] {spine_path} ({spine.total_episodes} episodes via {used_m})")

    total_eps = spine.total_episodes
    or_key = (openrouter_api_key if openrouter_api_key is not None else os.getenv("OPENROUTER_API_KEY", "")).strip()
    if not or_key:
        _log("[AUDIT] OPENROUTER_API_KEY not set — cross-model audits will be skipped.")

    # 2. Generate / checkpoint each episode with max 2 QA rewrites (3 total attempts)
    ep_statuses: List[Tuple[str, str, int, str]] = []
    for s_ep in spine.episodes:
        ep_name = f"EP{s_ep.ep_num:02d}"
        ep_file = scripts_dir / f"{ep_name}_script.json"
        targeted = (only_eps is not None and s_ep.ep_num in only_eps)
        if only_eps is not None and not targeted:
            ep_statuses.append((ep_name, "SKIPPED_FILTER", 0, ""))
            continue

        if not force and not targeted and ep_file.exists():
            try:
                existing_data = json.loads(ep_file.read_text(encoding="utf-8"))
                ex_audit = audit_episode(existing_data, invariants=invariants, pyq_bank=pyq_bank, fallback_ep_num=s_ep.ep_num)
                if ex_audit["status"] == "PASS":
                    _log(f"[RESUME] {ep_name} already exists and passes qa_gate — skipping.")
                    ep_statuses.append((ep_name, "RESUMED_PASS", 0, existing_data.get("used_model", "")))
                    continue
            except Exception:
                pass

        qa_errs: List[str] = []
        saved_ok = False
        used_model = ""
        attempts_used = 0
        for qa_try in range(1, MAX_QA_REWRITES + 2):
            attempts_used = qa_try
            ep_sys, ep_usr = build_episode_prompts(
                gt,
                ep_num=s_ep.ep_num,
                total_episodes=total_eps,
                ep_title=s_ep.title,
                scope_summary=s_ep.scope_summary,
                key_terms=s_ep.key_terms,
                pdf_pages=s_ep.pdf_pages,
                forbidden_topics=s_ep.forbidden_topics,
                qa_errors=qa_errs,
            )

            def _val_ep(raw_dict: Dict[str, Any], _en: int = s_ep.ep_num) -> Tuple[EpisodeScript, Dict[str, Any]]:
                coerced = _coerce_episode_dict(raw_dict, _en, total_eps)
                model_obj = EpisodeScript.model_validate(coerced)
                # Preserve optional calculations / metadata keys for qa_gate + audit
                merged = model_obj.model_dump()
                for opt_k in ("course_code", "regulation", "calculations"):
                    if opt_k in raw_dict:
                        merged[opt_k] = raw_dict[opt_k]
                return model_obj, merged

            (_, ep_dict), used_model = active_router.call_json(
                system_prompt=ep_sys,
                user_prompt=ep_usr,
                requested_max_tokens=2600,
                validator=_val_ep,
                label=f"{unit_id}/{ep_name} (qa {qa_try}/{MAX_QA_REWRITES + 1})",
            )
            ep_dict["used_model"] = used_model
            ep_dict["models_used"] = [used_model]

            ep_audit = audit_episode(ep_dict, invariants=invariants, pyq_bank=pyq_bank, fallback_ep_num=s_ep.ep_num)
            if ep_audit["status"] == "PASS":
                if or_key:
                    or_res = run_openrouter_audit(ep_dict, invariants, api_key=or_key, model=openrouter_model)
                    if or_res and or_res.get("ok") is False and (or_res.get("issues") or []):
                        qa_errs = [f"[openrouter_audit] {x}" for x in or_res["issues"][:5]]
                        _log(f"[AUDIT FAIL] {ep_name} attempt {qa_try}: {qa_errs}")
                        if qa_try <= MAX_QA_REWRITES:
                            continue
                ep_file.write_text(json.dumps(ep_dict, indent=2, ensure_ascii=False), encoding="utf-8")
                _log(f"[SAVED] {ep_file} (PASS via {used_model}, attempt {qa_try})")
                ep_statuses.append((ep_name, "PASS", qa_try, used_model))
                saved_ok = True
                break

            qa_errs = [f"[{e['check']}] {e['field']}: {e['message']}" for e in ep_audit["errors"]]
            _log(f"[QA FAIL] {ep_name} attempt {qa_try}/{MAX_QA_REWRITES + 1}: {qa_errs[:4]}")

        if not saved_ok:
            ep_file.write_text(json.dumps(ep_dict, indent=2, ensure_ascii=False), encoding="utf-8")
            ep_statuses.append((ep_name, "FAIL", attempts_used, used_model))

    # 3. Full unit QA lock
    unit_report = audit_unit(
        unit=unit_id,
        scripts_dir=scripts_dir,
        queue_root=q_root,
        spine_path=spine_path,
        out_path=qa_report_path,
    )
    _log(f"----------- SCRIPT BATCH SUMMARY [{unit_id}] -----------")
    for en, st, att, um in ep_statuses:
        _log(f"  {en}: {st:14s} | attempts={att} | model={um or '-'}")
    _log(
        f"  UNIT QA: {unit_report['status']} | episodes={unit_report['episode_count']}/{unit_report['expected_count']} "
        f"| errors={len(unit_report['errors'])} | report={qa_report_path}"
    )
    _log("--------------------------------------------------------")
    return unit_report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KTR COREBOOK standalone Groq script generator")
    p.add_argument("--unit", required=True, help="Unit folder ID inside queue/ (e.g. SEM2-eee_U1)")
    p.add_argument("--queue-dir", default="queue", help="Path to queue/ directory")
    p.add_argument("--out-dir", default=None, help="Output unit directory (default: output/<unit>)")
    p.add_argument("--only-eps", nargs="*", default=[], help="Episode numbers to regenerate (e.g. 1,2 or 1 2)")
    p.add_argument("--force", action="store_true", help="Ignore cached spine and passing episode scripts")
    p.add_argument("--dry-run", action="store_true", help="Build prompts and verify token budgets with zero network calls")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    only_eps = _parse_only_eps(args.only_eps)
    report = run_script_batch(
        unit_id=args.unit,
        queue_root=args.queue_dir,
        out_dir=args.out_dir,
        only_eps=only_eps,
        force=args.force,
        dry_run=args.dry_run,
    )
    return 0 if report.get("status") == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
