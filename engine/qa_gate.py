"""Deterministic, 0-LLM Python/SymPy QA Gate for KTR COREBOOK units & episodes.

Supports two modes:
  - strict:  when queue/<unit>/invariants.json exists (full formula, confusion,
             banned-token, metadata, and S1..SN session coverage checks).
  - generic: when invariants.json is absent (universal metadata, safe math,
             TTS/glitch lint, and contiguous episode checks + warning).

CLI:
  python -m engine.qa_gate --unit SEM2-eee_U1 --scripts-dir <path>
      [--spine <path>] [--out <qa_report.json>]
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import sympy as _sympy  # type: ignore
except ImportError:  # pragma: no cover - optional fallback for pure-stdlib math
    _sympy = None

from .config import APP_ROOT, MAX_EPISODES, MIN_EPISODES

# ---------------------------------------------------------------------------
# Safe AST math evaluator (NO eval())
# ---------------------------------------------------------------------------

_SAFE_BINOPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_SAFE_UNARYOPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _parallel(a: float, b: float) -> float:
    return (a * b) / (a + b)


_SAFE_FUNCS: Dict[str, Callable[..., float]] = {
    "sqrt": (lambda x: float(_sympy.sqrt(x))) if _sympy is not None else math.sqrt,
    "abs": abs,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "radians": math.radians,
    "degrees": math.degrees,
    "round": round,
    "parallel": _parallel,
}

_SAFE_CONSTS: Dict[str, float] = {
    "pi": float(_sympy.pi.evalf()) if _sympy is not None else math.pi,
    "e": math.e,
}


def safe_eval_math(expr: str) -> float:
    """Safely evaluate a numeric arithmetic/math expression via AST (never eval())."""
    cleaned = _normalize_math_text(expr).replace("^", "**")
    if not cleaned or len(cleaned) > 300:
        raise ValueError(f"Empty or overly long math expression: {expr!r}")

    tree = ast.parse(cleaned, mode="eval")

    def _walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            name = node.id.lower()
            if name in _SAFE_CONSTS:
                return _SAFE_CONSTS[name]
            raise ValueError(f"Unsupported identifier {node.id!r} in math expression")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(node.op)](_walk(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _walk(node.left)
            right = _walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large in safe math evaluator")
            return float(_SAFE_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id.lower()
            if fname not in _SAFE_FUNCS or node.keywords:
                raise ValueError(f"Unsupported function {node.func.id!r} in math expression")
            args = [_walk(a) for a in node.args]
            return float(_SAFE_FUNCS[fname](*args))
        raise ValueError(f"Unsupported AST node {type(node).__name__} in math expression")

    val = _walk(tree)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite math result for expression: {expr!r}")
    return val


# ---------------------------------------------------------------------------
# Text normalization & structured field extraction
# ---------------------------------------------------------------------------

def _normalize_math_text(text: str) -> str:
    s = text or ""
    # Replace √3 / √(3) / √2 -> sqrt(3) / sqrt(2)
    s = re.sub(r"√\s*\(([^)]+)\)", r"sqrt(\1)", s)
    s = re.sub(r"√\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", s)
    s = s.replace("√", "sqrt")
    s = s.replace("π", "pi")
    s = s.replace("×", "*").replace("·", "*").replace("÷", "/")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("≈", "=").replace("~=", "=")
    return s.strip()


def _compact_cmp(text: str) -> str:
    """Lowercase and collapse whitespace around operators for reliable formula pattern matching."""
    s = _normalize_math_text(text).lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([=*/+\-(),])\s*", r"\1", s)
    return s


def _make_issue(check: str, episode: str, field: str, message: str, snippet: str = "") -> Dict[str, str]:
    clean_snip = re.sub(r"\s+", " ", (snippet or "")).strip()
    if len(clean_snip) > 140:
        clean_snip = clean_snip[:137] + "..."
    return {
        "check": check,
        "episode": episode,
        "field": field,
        "message": message,
        "snippet": clean_snip,
    }


def _extract_ep_id(ep: Dict[str, Any], fallback_num: Optional[int] = None) -> Tuple[str, Optional[int]]:
    raw_num = ep.get("ep_num", fallback_num)
    try:
        num = int(raw_num) if raw_num is not None else None
    except (TypeError, ValueError):
        num = fallback_num
    if num is not None and num > 0:
        return f"EP{num:02d}", num
    return str(ep.get("episode_id") or ep.get("episode") or "EP??"), None


def _iter_episode_fields(ep: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Return list of (field_path, text) pairs across an episode script dict."""
    fields: List[Tuple[str, str]] = []
    for key in ("episode_label", "title", "subtitle"):
        val = ep.get(key)
        if isinstance(val, str) and val.strip():
            fields.append((key, val))

    boards = ep.get("boards") or []
    for bi, b in enumerate(boards, start=1):
        if not isinstance(b, dict):
            continue
        bnum = b.get("board_num", bi)
        b_title = b.get("title")
        if isinstance(b_title, str) and b_title.strip():
            fields.append((f"boards[{bnum}].title", b_title))
        diag = b.get("diagram")
        if isinstance(diag, dict):
            dt = diag.get("title")
            if isinstance(dt, str) and dt.strip():
                fields.append((f"boards[{bnum}].diagram.title", dt))
            for ri, row in enumerate(diag.get("rows") or [], start=1):
                if isinstance(row, dict):
                    for side in ("left", "right"):
                        sv = row.get(side)
                        if isinstance(sv, str) and sv.strip():
                            fields.append((f"boards[{bnum}].diagram.rows[{ri}].{side}", sv))
            for ni, node in enumerate(diag.get("nodes") or [], start=1):
                if isinstance(node, dict):
                    nl = node.get("label")
                    if isinstance(nl, str) and nl.strip():
                        fields.append((f"boards[{bnum}].diagram.nodes[{ni}].label", nl))
        cs = b.get("cheat_sheet")
        if isinstance(cs, dict):
            for ck in ("core_definition", "core_formula", "top_exam_trap"):
                cv = cs.get(ck)
                if isinstance(cv, str) and cv.strip():
                    fields.append((f"boards[{bnum}].cheat_sheet.{ck}", cv))
            for fi, fv in enumerate(cs.get("mini_flow") or [], start=1):
                if isinstance(fv, str) and fv.strip():
                    fields.append((f"boards[{bnum}].cheat_sheet.mini_flow[{fi}]", fv))
        for bti, bt in enumerate(b.get("beats") or [], start=1):
            if not isinstance(bt, dict):
                continue
            btnum = bt.get("beat_num", bti)
            for k in ("text", "equation", "narration"):
                v = bt.get(k)
                if isinstance(v, str) and v.strip():
                    fields.append((f"boards[{bnum}].beats[{btnum}].{k}", v))
            for si, sp in enumerate(bt.get("sub_points") or [], start=1):
                if isinstance(sp, str) and sp.strip():
                    fields.append((f"boards[{bnum}].beats[{btnum}].sub_points[{si}]", sp))
    return fields


def _all_episode_text(ep: Dict[str, Any]) -> str:
    return "\n".join(txt for _, txt in _iter_episode_fields(ep))


def _load_json_if_exists(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# Check (a): Metadata & Banned Tokens
# ---------------------------------------------------------------------------

def _check_metadata_and_banned_tokens(
    ep: Dict[str, Any],
    ep_id: str,
    fields: Sequence[Tuple[str, str]],
    invariants: Optional[Dict[str, Any]],
    pyq_bank: Optional[Dict[str, Any]],
) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    expected_code = str(
        (invariants or {}).get("course_code") or (pyq_bank or {}).get("course_code") or ""
    ).strip()
    expected_reg = str(
        (invariants or {}).get("regulation") or (pyq_bank or {}).get("regulation") or ""
    ).strip()

    if invariants and pyq_bank:
        inv_code = str(invariants.get("course_code") or "").strip()
        pyq_code = str(pyq_bank.get("course_code") or "").strip()
        if inv_code and pyq_code and inv_code != pyq_code:
            issues.append(_make_issue(
                "metadata", ep_id, "pyq_bank.course_code",
                f"course_code mismatch between invariants.json ({inv_code}) and pyq_bank.json ({pyq_code})",
            ))
        inv_reg = str(invariants.get("regulation") or "").strip()
        pyq_reg = str(pyq_bank.get("regulation") or "").strip()
        if inv_reg and pyq_reg and inv_reg != pyq_reg:
            issues.append(_make_issue(
                "metadata", ep_id, "pyq_bank.regulation",
                f"regulation mismatch between invariants.json ({inv_reg}) and pyq_bank.json ({pyq_reg})",
            ))

    ep_code = str(ep.get("course_code") or "").strip()
    if expected_code and ep_code and ep_code != expected_code:
        issues.append(_make_issue(
            "metadata", ep_id, "course_code",
            f"Expected course_code '{expected_code}', found '{ep_code}'",
            ep_code,
        ))

    ep_reg = str(ep.get("regulation") or "").strip()
    if expected_reg and ep_reg and ep_reg != expected_reg:
        issues.append(_make_issue(
            "metadata", ep_id, "regulation",
            f"Expected regulation '{expected_reg}', found '{ep_reg}'",
            ep_reg,
        ))

    banned_tokens = (invariants or {}).get("banned_tokens") or []
    seen_tok: set[Tuple[str, str]] = set()
    for tok in banned_tokens:
        tok_s = str(tok).strip()
        if not tok_s:
            continue
        pat = re.compile(rf"\b{re.escape(tok_s)}\b", re.IGNORECASE)
        for fpath, text in fields:
            m = pat.search(text)
            if m and (fpath, tok_s.lower()) not in seen_tok:
                seen_tok.add((fpath, tok_s.lower()))
                issues.append(_make_issue(
                    "banned_token", ep_id, fpath,
                    f"Banned token '{tok_s}' found (expected regulation '{expected_reg or 'N/A'}')",
                    text,
                ))
        if ep_reg and pat.search(ep_reg) and ("regulation", tok_s.lower()) not in seen_tok:
            seen_tok.add(("regulation", tok_s.lower()))
            issues.append(_make_issue(
                "banned_token", ep_id, "regulation",
                f"Banned token '{tok_s}' found in episode regulation metadata",
                ep_reg,
            ))

    return issues


# ---------------------------------------------------------------------------
# Check (b): Banned Formula Confusions (strictly from invariants.json schema)
# ---------------------------------------------------------------------------

def _context_applies(context: str, text_low: str) -> Tuple[bool, bool]:
    """Return (applies, always_global) for an invariants.json banned_confusions context string."""
    ctx = (context or "").lower()
    if "rectifier efficiency" in ctx:
        return True, True
    if "half-wave" in ctx or "half wave" in ctx:
        has_hw = bool(re.search(r"\bhalf[\s\-]?wave\b", text_low))
        return has_hw, False
    if "star" in ctx:
        has_star = bool(re.search(r"\bstar\b|\(y\)|\by[\s\-]?connected\b|\bwye\b", text_low))
        return has_star, False
    if "delta" in ctx:
        has_delta = bool(re.search(r"\bdelta\b|Δ|\(Δ\)|\bmesh[\s\-]?connected\b", text_low))
        return has_delta, False
    # Generic fallback: require at least one distinctive context word (>=4 chars)
    words = [w for w in re.findall(r"[a-z]{4,}", ctx) if w not in {"with", "from", "that", "this"}]
    if not words:
        return True, True
    return any(re.search(rf"\b{re.escape(w)}\b", text_low) for w in words), False


def _pattern_present(pattern: str, text: str) -> bool:
    pat_raw = _normalize_math_text(pattern).strip()
    if not pat_raw:
        return False
    compact_text = _compact_cmp(text)
    compact_pat = _compact_cmp(pat_raw)
    if any(ch in pat_raw for ch in ("=", "*", "/", "%", "(", ")")):
        # Use compact comparison so whitespace/Unicode √ variations always match
        return compact_pat in compact_text
    # Numeric constants like "1.11", "1.414", "0.812", "0.482": use boundary match
    if re.fullmatch(r"\d+(?:\.\d+)?", pat_raw):
        return bool(re.search(rf"(?<!\d){re.escape(pat_raw)}(?!\d)", text))
    return pat_raw.lower() in text.lower()


def _isolate_paired_clauses(text: str, target_re: str, opposite_re: str) -> str:
    """When a field mentions both paired concepts (e.g., Star & Delta), keep only target clauses."""
    clauses = re.split(
        r"(?<=[.;!?])\s+|\b(?:whereas|unlike|while|compared to)\b",
        text,
        flags=re.IGNORECASE,
    )
    kept = [
        c for c in clauses
        if re.search(target_re, c, flags=re.IGNORECASE)
        and not re.search(opposite_re, c, flags=re.IGNORECASE)
    ]
    return " ".join(kept)


def _check_banned_confusions(
    ep_id: str,
    fields: Sequence[Tuple[str, str]],
    invariants: Optional[Dict[str, Any]],
) -> List[Dict[str, str]]:
    if not invariants:
        return []
    rules = invariants.get("banned_confusions") or []
    if not rules:
        return []

    _PAIRED_CONTEXTS = [
        ("half-wave", r"\bhalf[\s\-]?wave\b", r"\bfull[\s\-]?wave\b"),
        ("star", r"\bstar\b|\(y\)|\by[\s\-]?connected\b|\bwye\b", r"\bdelta\b|Δ|\bmesh[\s\-]?connected\b"),
        ("delta", r"\bdelta\b|Δ|\bmesh[\s\-]?connected\b", r"\bstar\b|\(y\)|\by[\s\-]?connected\b|\bwye\b"),
    ]

    issues: List[Dict[str, str]] = []
    board_context: Dict[str, str] = {}
    for fpath, text in fields:
        m = re.match(r"^(boards\[\d+\])", fpath)
        if m:
            board_context[m.group(1)] = board_context.get(m.group(1), "") + " " + text

    for rule in rules:
        if not isinstance(rule, dict):
            continue
        rule_id = str(rule.get("id") or "banned_confusion")
        context = str(rule.get("context") or "")
        ctx_low = context.lower()
        patterns = rule.get("banned_patterns") or []
        reason = str(rule.get("reason") or f"Banned pattern for context '{context}'")
        seen: set[Tuple[str, str]] = set()

        paired_spec = next((spec for spec in _PAIRED_CONTEXTS if spec[0] in ctx_low), None)

        for fpath, text in fields:
            t_low = text.lower()
            bm = re.match(r"^(boards\[\d+\])", fpath)
            ctx_blob = (board_context.get(bm.group(1), "") + " " + text).lower() if bm else t_low
            applies_field, always_global = _context_applies(context, t_low)
            applies_board, _ = _context_applies(context, ctx_blob)

            # On mixed boards (e.g., "Star & Delta" or "Half-wave & Full-wave"), require field-level match
            if not always_global and paired_spec is not None:
                _, target_re, opp_re = paired_spec
                board_has_opp = bool(re.search(opp_re, ctx_blob, flags=re.IGNORECASE))
                if board_has_opp and not applies_field:
                    continue

            if not (always_global or applies_field or applies_board):
                continue

            candidate_text = text
            if paired_spec is not None:
                _, target_re, opp_re = paired_spec
                if re.search(target_re, text, flags=re.IGNORECASE) and re.search(opp_re, text, flags=re.IGNORECASE):
                    candidate_text = _isolate_paired_clauses(text, target_re, opp_re)

            for pat in patterns:
                pat_s = str(pat)
                if not pat_s.strip():
                    continue
                # Always catch invalid constants like 48.2% / 0.482 globally even inside comparison text
                check_txt = text if pat_s.strip() in ("48.2%", "0.482") else candidate_text
                if _pattern_present(pat_s, check_txt):
                    dedup_key = (fpath, _compact_cmp(pat_s))
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    issues.append(_make_issue(
                        f"banned_confusion:{rule_id}",
                        ep_id,
                        fpath,
                        f"Matched banned pattern '{pat_s}' in '{context}' context — {reason}",
                        text,
                    ))
    return issues


# ---------------------------------------------------------------------------
# Check (c): Deterministic Math Verification (Safe AST + SymPy)
# ---------------------------------------------------------------------------

def _is_close(actual: float, expected: float, rel_tol: float = 0.015, abs_tol: float = 0.05) -> bool:
    diff = abs(actual - expected)
    if abs(expected) < 0.1:
        return diff <= abs_tol
    return diff <= max(abs_tol, rel_tol * abs(expected))


def _check_structured_calculations(ep: Dict[str, Any], ep_id: str) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    calcs: List[Tuple[str, Dict[str, Any]]] = []
    for ci, item in enumerate(ep.get("calculations") or [], start=1):
        if isinstance(item, dict):
            calcs.append((f"calculations[{ci}]", item))
    for bi, b in enumerate(ep.get("boards") or [], start=1):
        if isinstance(b, dict):
            bnum = b.get("board_num", bi)
            for ci, item in enumerate(b.get("calculations") or [], start=1):
                if isinstance(item, dict):
                    calcs.append((f"boards[{bnum}].calculations[{ci}]", item))

    for fpath, item in calcs:
        expr = item.get("python_expr") or item.get("expr")
        expected_raw = item.get("expected", item.get("result"))
        if expr is None or expected_raw is None:
            continue
        try:
            expected = float(expected_raw)
        except (TypeError, ValueError):
            issues.append(_make_issue(
                "math_check", ep_id, fpath,
                f"Non-numeric expected value {expected_raw!r} for expr {expr!r}",
                str(item),
            ))
            continue
        try:
            actual = safe_eval_math(str(expr))
        except Exception as exc:
            issues.append(_make_issue(
                "math_check", ep_id, fpath,
                f"Failed to safely evaluate expr {expr!r}: {exc}",
                str(item),
            ))
            continue
        if not _is_close(actual, expected, rel_tol=0.015, abs_tol=0.05):
            issues.append(_make_issue(
                "math_check", ep_id, fpath,
                f"Calculation mismatch for '{expr}': expected {expected:g}, computed {actual:.4g}",
                str(item),
            ))
    return issues


_UNIT_OPT = r"(?:\s*(?:ohms?|ohm|Ω|kΩ|mΩ|volts?|V|amps?|A|watts?|W|Hz|deg|°|))?"
_MUL_EQ_RE = re.compile(
    rf"(?<![\w.])(\d+(?:\.\d+)?){_UNIT_OPT}\s*\*\s*(\d+(?:\.\d+)?){_UNIT_OPT}\s*=\s*(\d+(?:\.\d+)?){_UNIT_OPT}(?![\w.])",
    re.IGNORECASE,
)
_PARALLEL_EQ_RE = re.compile(
    rf"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:ohms?|ohm|Ω)?\s*\|\|\s*(\d+(?:\.\d+)?)\s*(?:ohms?|ohm|Ω)?\s*=\s*(\d+(?:\.\d+)?)\s*(?:ohms?|ohm|Ω)?(?![\w.])",
    re.IGNORECASE,
)
_SOURCE_TRANS_IR_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:A|amps?|amperes?)\b[^.;]{0,40}\bparallel\b[^.;]{0,30}"
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:Ω|ohms?|ohm)\b[^.;]{0,45}"
    r"(?:=|gives?|yields?|becomes?|equals?|is|produces?|equivalent\s+to)\s*(?:a\s+)?(?:voltage\s+(?:source\s+)?(?:of\s+)?)?"
    r"(\d+(?:\.\d+)?)\s*(?:V|volts?)\b",
    re.IGNORECASE,
)
_SOURCE_TRANS_RI_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:Ω|ohms?|ohm)\b[^.;]{0,25}\bparallel\b[^.;]{0,30}"
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:A|amps?|amperes?)\b[^.;]{0,45}"
    r"(?:=|gives?|yields?|becomes?|equals?|is|produces?|equivalent\s+to)\s*(?:a\s+)?(?:voltage\s+(?:source\s+)?(?:of\s+)?)?"
    r"(\d+(?:\.\d+)?)\s*(?:V|volts?)\b",
    re.IGNORECASE,
)
_SQRT3_DIV_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:V|A|W|Ω)?\s*/\s*sqrt\s*\(\s*3\s*\)\s*=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_SQRT3_MUL_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:V|A|W|Ω)?\s*\*\s*sqrt\s*\(\s*3\s*\)\s*=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_SQRT3_MUL_REV_RE = re.compile(
    r"sqrt\s*\(\s*3\s*\)\s*\*\s*(\d+(?:\.\d+)?)\s*(?:V|A|W|Ω)?\s*=\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_VM_RE = re.compile(
    r"(?:\bV_?m\s*=\s*(\d+(?:\.\d+)?)|(?<![\w.])(\d+(?:\.\d+)?)\s*V\s+peak\b|\bpeak(?:\s+voltage)?\s+(?:of|=)\s*(\d+(?:\.\d+)?)\s*V?\b)",
    re.IGNORECASE,
)
_VAVG_RE = re.compile(r"\bV_?avg\s*=\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_VRMS_RE = re.compile(r"\bV_?rms\s*=\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


def _check_inline_math(ep_id: str, fields: Sequence[Tuple[str, str]]) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    # Keep track of board-level Vm & rectifier context safely
    board_text: Dict[str, str] = {}
    for fpath, text in fields:
        m = re.match(r"^(boards\[\d+\])", fpath)
        if m:
            board_text[m.group(1)] = board_text.get(m.group(1), "") + " " + text

    for fpath, raw_text in fields:
        text = _normalize_math_text(raw_text)

        # 1. Explicit multiplication: a * b = c
        for m in _MUL_EQ_RE.finditer(text):
            a, b, c = float(m.group(1)), float(m.group(2)), float(m.group(3))
            expected = a * b
            if not _is_close(expected, c, rel_tol=0.02, abs_tol=0.05):
                issues.append(_make_issue(
                    "math_check", ep_id, fpath,
                    f"Arithmetic mismatch: {a:g} * {b:g} = {expected:g}, not {c:g}",
                    m.group(0),
                ))

        # 2. Source transformation prose: "4 A in parallel with 12 Ω yields 8 V"
        for m in _SOURCE_TRANS_IR_RE.finditer(text):
            curr, res, stated_v = float(m.group(1)), float(m.group(2)), float(m.group(3))
            expected_v = curr * res
            if not _is_close(expected_v, stated_v, rel_tol=0.02, abs_tol=0.05):
                issues.append(_make_issue(
                    "math_check", ep_id, fpath,
                    f"Source transformation mismatch: {curr:g} A || {res:g} Ω -> Vs = {expected_v:g} V, not {stated_v:g} V",
                    m.group(0),
                ))
        for m in _SOURCE_TRANS_RI_RE.finditer(text):
            res, curr, stated_v = float(m.group(1)), float(m.group(2)), float(m.group(3))
            expected_v = curr * res
            if not _is_close(expected_v, stated_v, rel_tol=0.02, abs_tol=0.05):
                issues.append(_make_issue(
                    "math_check", ep_id, fpath,
                    f"Source transformation mismatch: {curr:g} A || {res:g} Ω -> Vs = {expected_v:g} V, not {stated_v:g} V",
                    m.group(0),
                ))

        # 3. Parallel resistors: R1 || R2 = Req
        for m in _PARALLEL_EQ_RE.finditer(text):
            r1, r2, stated = float(m.group(1)), float(m.group(2)), float(m.group(3))
            if r1 + r2 == 0:
                continue
            expected = (r1 * r2) / (r1 + r2)
            if not _is_close(expected, stated, rel_tol=0.02, abs_tol=0.05):
                issues.append(_make_issue(
                    "math_check", ep_id, fpath,
                    f"Parallel resistance mismatch: {r1:g} || {r2:g} = {expected:.4g} Ω, not {stated:g} Ω",
                    m.group(0),
                ))

        # 4. sqrt(3) arithmetic: X / sqrt(3) = Y and X * sqrt(3) = Y
        rt3 = math.sqrt(3.0)
        for m in _SQRT3_DIV_RE.finditer(text):
            x, stated = float(m.group(1)), float(m.group(2))
            expected = x / rt3
            if not _is_close(expected, stated, rel_tol=0.02, abs_tol=0.05):
                issues.append(_make_issue(
                    "math_check", ep_id, fpath,
                    f"sqrt(3) division mismatch: {x:g} / sqrt(3) = {expected:.4g}, not {stated:g}",
                    m.group(0),
                ))
        for pat in (_SQRT3_MUL_RE, _SQRT3_MUL_REV_RE):
            for m in pat.finditer(text):
                x, stated = float(m.group(1)), float(m.group(2))
                expected = x * rt3
                if not _is_close(expected, stated, rel_tol=0.02, abs_tol=0.05):
                    issues.append(_make_issue(
                        "math_check", ep_id, fpath,
                        f"sqrt(3) multiplication mismatch: {x:g} * sqrt(3) = {expected:.4g}, not {stated:g}",
                        m.group(0),
                    ))

        # 5. Rectifier Vavg / Vrms consistency when Vm is stated nearby
        bm = re.match(r"^(boards\[\d+\])", fpath)
        ctx_text = _normalize_math_text(board_text.get(bm.group(1), text) if bm else text)
        vm_match = _VM_RE.search(text) or _VM_RE.search(ctx_text)
        if vm_match:
            vm_str = next((g for g in vm_match.groups() if g), None)
            if vm_str:
                vm = float(vm_str)
                ctx_low = ctx_text.lower()
                is_hw = bool(re.search(r"\bhalf[\s\-]?wave\b", ctx_low))
                is_fw = bool(re.search(r"\bfull[\s\-]?wave\b", ctx_low))
                # Only assert if the rectifier type is unambiguous in this field/board
                if is_hw and not is_fw:
                    for am in _VAVG_RE.finditer(text):
                        stated = float(am.group(1))
                        expected = vm / math.pi
                        if not _is_close(expected, stated, rel_tol=0.02, abs_tol=0.05):
                            issues.append(_make_issue(
                                "math_check", ep_id, fpath,
                                f"Half-wave Vavg mismatch for Vm={vm:g}: expected Vm/pi={expected:.4g}, got {stated:g}",
                                raw_text,
                            ))
                    for rm in _VRMS_RE.finditer(text):
                        stated = float(rm.group(1))
                        expected = vm / 2.0
                        if not _is_close(expected, stated, rel_tol=0.02, abs_tol=0.05):
                            issues.append(_make_issue(
                                "math_check", ep_id, fpath,
                                f"Half-wave Vrms mismatch for Vm={vm:g}: expected Vm/2={expected:.4g}, got {stated:g}",
                                raw_text,
                            ))
                elif is_fw and not is_hw:
                    for am in _VAVG_RE.finditer(text):
                        stated = float(am.group(1))
                        expected = 2.0 * vm / math.pi
                        if not _is_close(expected, stated, rel_tol=0.02, abs_tol=0.05):
                            issues.append(_make_issue(
                                "math_check", ep_id, fpath,
                                f"Full-wave Vavg mismatch for Vm={vm:g}: expected 2*Vm/pi={expected:.4g}, got {stated:g}",
                                raw_text,
                            ))
                    for rm in _VRMS_RE.finditer(text):
                        stated = float(rm.group(1))
                        expected = vm / math.sqrt(2.0)
                        if not _is_close(expected, stated, rel_tol=0.02, abs_tol=0.05):
                            issues.append(_make_issue(
                                "math_check", ep_id, fpath,
                                f"Full-wave Vrms mismatch for Vm={vm:g}: expected Vm/sqrt(2)={expected:.4g}, got {stated:g}",
                                raw_text,
                            ))

    return issues


# ---------------------------------------------------------------------------
# Check (d): TTS / Script Glitch Linter
# ---------------------------------------------------------------------------

_PLACEHOLDER_WORD_RE = re.compile(r"\b(TODO|TBD|FIXME|INSERT_HERE|PLACEHOLDER)\b")
_CURLY_PLACEHOLDER_RE = re.compile(r"\{\{[^{}]{1,60}\}\}")


def _norm_sentence(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", s.lower()).strip()


def _check_tts_and_glitches(ep: Dict[str, Any], ep_id: str, fields: Sequence[Tuple[str, str]]) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []

    # 1. Placeholders
    for fpath, text in fields:
        mw = _PLACEHOLDER_WORD_RE.search(text)
        if mw:
            issues.append(_make_issue(
                "tts_linter", ep_id, fpath,
                f"Unreplaced placeholder token '{mw.group(0)}' found",
                text,
            ))
        mc = _CURLY_PLACEHOLDER_RE.search(text)
        if mc:
            issues.append(_make_issue(
                "tts_linter", ep_id, fpath,
                f"Unreplaced template placeholder '{mc.group(0)}' found",
                text,
            ))

    # 2. Repeated consecutive or near-adjacent sentences inside narration / text
    for fpath, text in fields:
        if not (fpath.endswith(".narration") or fpath.endswith(".text")):
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        normed = [_norm_sentence(s) for s in sents]
        for i in range(len(normed)):
            if len(normed[i]) < 12 or len(normed[i].split()) < 3:
                continue
            for j in (i + 1, i + 2):
                if j < len(normed) and normed[j] == normed[i]:
                    issues.append(_make_issue(
                        "tts_linter", ep_id, fpath,
                        f"Repeated sentence detected (positions {i+1} and {j+1}): '{sents[i]}'",
                        text,
                    ))
                    break

    # 3. Empty boards/beats and repeated adjacent beat narrations
    boards = ep.get("boards") or []
    prev_narr_norm = ""
    prev_narr_path = ""
    for bi, b in enumerate(boards, start=1):
        if not isinstance(b, dict):
            continue
        bnum = b.get("board_num", bi)
        beats = b.get("beats") or []
        if not beats and not b.get("cheat_sheet") and not b.get("diagram"):
            issues.append(_make_issue(
                "tts_linter", ep_id, f"boards[{bnum}]",
                "Empty board: no beats, diagram, or cheat sheet content",
                str(b.get("title") or ""),
            ))
            continue
        for bti, bt in enumerate(beats, start=1):
            if not isinstance(bt, dict):
                continue
            btnum = bt.get("beat_num", bti)
            narr = str(bt.get("narration") or "").strip()
            if not narr:
                issues.append(_make_issue(
                    "tts_linter", ep_id, f"boards[{bnum}].beats[{btnum}].narration",
                    "Empty beat narration",
                    str(bt.get("text") or ""),
                ))
            else:
                nn = _norm_sentence(narr)
                if nn and len(nn) >= 12 and len(nn.split()) >= 3 and nn == prev_narr_norm:
                    issues.append(_make_issue(
                        "tts_linter", ep_id, f"boards[{bnum}].beats[{btnum}].narration",
                        f"Consecutive beat repeats identical narration from {prev_narr_path}",
                        narr,
                    ))
                prev_narr_norm = nn
                prev_narr_path = f"boards[{bnum}].beats[{btnum}].narration"

            has_visual = bool(
                str(bt.get("text") or "").strip()
                or str(bt.get("equation") or "").strip()
                or any(str(s).strip() for s in (bt.get("sub_points") or []))
                or b.get("diagram")
                or b.get("cheat_sheet")
            )
            if not has_visual:
                issues.append(_make_issue(
                    "tts_linter", ep_id, f"boards[{bnum}].beats[{btnum}]",
                    "Empty slide beat body (no text, equation, sub_points, diagram, or cheat_sheet)",
                    narr,
                ))

    return issues


# ---------------------------------------------------------------------------
# Public API: audit_episode() & audit_unit()
# ---------------------------------------------------------------------------

# Paid-subscription depth & duration floors (calibrated for Kokoro bm_george 1.15x ~138 wpm)
MIN_EPISODE_WORDS = 1100
MIN_EPISODE_BOARDS = 6
MIN_EPISODE_BEATS = 20
MIN_UNIT_TOTAL_WORDS = 5500
EST_WPM = 138.0


def _measure_episode_depth(ep: Dict[str, Any]) -> Tuple[int, int, int]:
    """Return (word_count, board_count, beat_count) from spoken narrations and boards."""
    boards = [b for b in (ep.get("boards") or []) if isinstance(b, dict)]
    board_count = len(boards)
    beat_count = 0
    word_count = 0
    for b in boards:
        for bt in (b.get("beats") or []):
            if not isinstance(bt, dict):
                continue
            beat_count += 1
            narr = str(bt.get("narration") or "").strip()
            if narr:
                word_count += len(narr.split())
    return word_count, board_count, beat_count


def _check_episode_length(
    ep_id: str,
    word_count: int,
    board_count: int,
    beat_count: int,
    *,
    min_words: int = MIN_EPISODE_WORDS,
    min_boards: int = MIN_EPISODE_BOARDS,
    min_beats: int = MIN_EPISODE_BEATS,
) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    if word_count < min_words:
        issues.append(_make_issue(
            "episode_length", ep_id, "narration_words",
            f"Spoken word count {word_count} below minimum {min_words} (~{word_count / EST_WPM:.1f} min vs >=8.0 min).",
        ))
    if board_count < min_boards:
        issues.append(_make_issue(
            "episode_length", ep_id, "boards",
            f"Board count {board_count} below minimum {min_boards}.",
        ))
    if beat_count < min_beats:
        issues.append(_make_issue(
            "episode_length", ep_id, "beats",
            f"Beat count {beat_count} below minimum {min_beats}.",
        ))
    return issues


def audit_episode(
    episode: Dict[str, Any],
    *,
    invariants: Optional[Dict[str, Any]] = None,
    pyq_bank: Optional[Dict[str, Any]] = None,
    fallback_ep_num: Optional[int] = None,
    strict_length: bool = True,
    min_words: int = MIN_EPISODE_WORDS,
    min_boards: int = MIN_EPISODE_BOARDS,
    min_beats: int = MIN_EPISODE_BEATS,
) -> Dict[str, Any]:
    """Run all per-episode deterministic QA checks on a single EpisodeScript dict."""
    ep_id, ep_num = _extract_ep_id(episode, fallback_num=fallback_ep_num)
    fields = _iter_episode_fields(episode)
    word_count, board_count, beat_count = _measure_episode_depth(episode)

    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []

    if invariants is None:
        warnings.append(_make_issue(
            "mode", ep_id, "invariants.json",
            "Running in generic mode (no invariants.json supplied).",
        ))

    errors.extend(_check_metadata_and_banned_tokens(episode, ep_id, fields, invariants, pyq_bank))
    errors.extend(_check_banned_confusions(ep_id, fields, invariants))
    errors.extend(_check_structured_calculations(episode, ep_id))
    errors.extend(_check_inline_math(ep_id, fields))
    errors.extend(_check_tts_and_glitches(episode, ep_id, fields))
    if strict_length:
        errors.extend(_check_episode_length(
            ep_id, word_count, board_count, beat_count,
            min_words=min_words, min_boards=min_boards, min_beats=min_beats,
        ))

    return {
        "episode": ep_id,
        "ep_num": ep_num,
        "status": "PASS" if not errors else "FAIL",
        "word_count": word_count,
        "board_count": board_count,
        "beat_count": beat_count,
        "est_duration_min": round(word_count / EST_WPM, 2),
        "errors": errors,
        "warnings": warnings,
    }


_SELF_REF_OF_RE = re.compile(
    r"\b(?:video|episode|ep|part)\s+(\d+)\s+of\s+(\d+)\b",
    re.IGNORECASE,
)


def _load_episode_files(scripts_dir: Path) -> List[Tuple[Path, Dict[str, Any], Optional[int]]]:
    loaded: List[Tuple[Path, Dict[str, Any], Optional[int]]] = []
    for p in sorted(scripts_dir.glob("*.json")):
        if not re.match(r"^EP\d+", p.name, flags=re.IGNORECASE):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        m = re.match(r"^EP(\d+)", p.name, flags=re.IGNORECASE)
        fname_num = int(m.group(1)) if m else None
        ep_num = data.get("ep_num")
        try:
            num = int(ep_num) if ep_num is not None else fname_num
        except (TypeError, ValueError):
            num = fname_num
        loaded.append((p, data, num))
    loaded.sort(key=lambda t: (t[2] if t[2] is not None else 9999, t[0].name))
    return loaded


def _norm_ws_hyphen(text: str) -> str:
    """Normalize hyphens/dashes and consecutive whitespace to single spaces for keyword matching."""
    return re.sub(r"[\-\u2010-\u2015\s]+", " ", (text or "").strip().lower()).strip()


def _keyword_matches(keyword: str, text_low: str) -> bool:
    kw = keyword.strip().lower()
    if not kw:
        return False
    kw_norm = _compact_cmp(kw)
    kw_space = _norm_ws_hyphen(kw)
    txt_space = _norm_ws_hyphen(text_low)
    if any(ch in kw for ch in ("=", "*", "/", "-", " ")):
        if kw in text_low or kw_norm in _compact_cmp(text_low) or kw_space in txt_space:
            return True
    if re.search(rf"\b{re.escape(kw_space)}\b", txt_space):
        return True
    return bool(re.search(rf"\b{re.escape(kw)}\b", text_low))


def audit_unit(
    unit: str,
    scripts_dir: Path | str,
    *,
    queue_root: Optional[Path | str] = None,
    spine_path: Optional[Path | str] = None,
    invariants_path: Optional[Path | str] = None,
    pyq_bank_path: Optional[Path | str] = None,
    out_path: Optional[Path | str] = None,
    strict_length: bool = True,
    min_words: int = MIN_EPISODE_WORDS,
    min_boards: int = MIN_EPISODE_BOARDS,
    min_beats: int = MIN_EPISODE_BEATS,
    min_unit_words: int = MIN_UNIT_TOTAL_WORDS,
) -> Dict[str, Any]:
    """Run deterministic unit-level QA audit across EP01..EPN scripts."""
    scripts_p = Path(scripts_dir)
    q_root = Path(queue_root) if queue_root else (APP_ROOT / "queue")
    unit_dir = q_root / unit

    inv_p = Path(invariants_path) if invariants_path else (unit_dir / "invariants.json")
    pyq_p = Path(pyq_bank_path) if pyq_bank_path else (unit_dir / "pyq_bank.json")
    invariants = _load_json_if_exists(inv_p)
    pyq_bank = _load_json_if_exists(pyq_p)
    spine = _load_json_if_exists(Path(spine_path)) if spine_path else None

    mode = "strict" if invariants is not None else "generic"
    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []

    if mode == "generic":
        warnings.append(_make_issue(
            "mode", unit, str(inv_p),
            f"Running in generic mode: invariants.json not found at {inv_p}.",
        ))

    if not scripts_p.is_dir():
        errors.append(_make_issue(
            "episode_sequence", unit, str(scripts_p),
            f"Scripts directory not found: {scripts_p}",
        ))
        loaded_eps: List[Tuple[Path, Dict[str, Any], Optional[int]]] = []
    else:
        loaded_eps = _load_episode_files(scripts_p)

    ep_count = len(loaded_eps)
    expected_count: Optional[int] = None
    if spine and isinstance(spine.get("episodes"), list):
        expected_count = len(spine["episodes"])

    # Check episode count bounds
    if ep_count == 0:
        errors.append(_make_issue(
            "episode_sequence", unit, str(scripts_p),
            "No EP*.json episode script files found.",
        ))
    elif not (MIN_EPISODES <= ep_count <= MAX_EPISODES):
        errors.append(_make_issue(
            "episode_sequence", unit, "episode_count",
            f"Episode count {ep_count} outside allowed range {MIN_EPISODES}..{MAX_EPISODES}.",
        ))

    if expected_count is not None and ep_count != expected_count:
        errors.append(_make_issue(
            "episode_sequence", unit, "spine",
            f"Found {ep_count} script file(s) but unit_spine.json expects {expected_count}.",
        ))

    # Contiguous EP01..EPN check
    ep_nums = [num for _, _, num in loaded_eps if num is not None]
    expected_seq = list(range(1, ep_count + 1))
    if ep_count > 0 and ep_nums != expected_seq:
        errors.append(_make_issue(
            "episode_sequence", unit, "episode_numbers",
            f"Episodes are not strictly contiguous EP01..EP{ep_count:02d}: got {ep_nums}",
        ))

    # Per-episode audits + self-reference check + text corpus for syllabus coverage
    ep_breakdowns: List[Dict[str, Any]] = []
    ep_texts: Dict[str, str] = {}
    ref_total = expected_count if expected_count is not None else ep_count

    for p, data, num in loaded_eps:
        ep_res = audit_episode(
            data,
            invariants=invariants,
            pyq_bank=pyq_bank,
            fallback_ep_num=num,
            strict_length=strict_length,
            min_words=min_words,
            min_boards=min_boards,
            min_beats=min_beats,
        )
        ep_id = ep_res["episode"]
        ep_texts[ep_id] = _all_episode_text(data).lower()

        # Check total_episodes metadata field mismatch
        raw_tot = data.get("total_episodes")
        if raw_tot is not None and ref_total > 0:
            try:
                if int(raw_tot) != ref_total:
                    err = _make_issue(
                        "episode_sequence", ep_id, "total_episodes",
                        f"total_episodes={raw_tot} does not match unit episode count {ref_total}.",
                        str(data.get("episode_label") or ""),
                    )
                    ep_res["errors"].append(err)
                    ep_res["status"] = "FAIL"
            except (TypeError, ValueError):
                pass

        # Check self-reference phrases ("VIDEO X OF 6", "episode 2 of 6", etc.)
        for fpath, text in _iter_episode_fields(data):
            for m in _SELF_REF_OF_RE.finditer(text):
                stated_n = int(m.group(2))
                if ref_total > 0 and stated_n != ref_total:
                    err = _make_issue(
                        "episode_sequence", ep_id, fpath,
                        f"Self-reference says '{m.group(0)}' but unit has {ref_total} episode(s).",
                        text,
                    )
                    ep_res["errors"].append(err)
                    ep_res["status"] = "FAIL"

        errors.extend(ep_res["errors"])
        ep_breakdowns.append(ep_res)

    # Syllabus session coverage check (strict mode)
    session_coverage: Dict[str, Dict[str, Any]] = {}
    if invariants and isinstance(invariants.get("sessions"), list):
        for sess in invariants["sessions"]:
            if not isinstance(sess, dict):
                continue
            sid = str(sess.get("id") or "").strip()
            stitle = str(sess.get("title") or "").strip()
            kws = [str(k) for k in (sess.get("keywords") or []) if str(k).strip()]
            covered_by: List[str] = []
            matched_kws: set[str] = set()
            for ep_id, txt_low in ep_texts.items():
                ep_hits = [kw for kw in kws if _keyword_matches(kw, txt_low)]
                if ep_hits:
                    covered_by.append(ep_id)
                    matched_kws.update(ep_hits)
            session_coverage[sid] = {
                "title": stitle,
                "covered_by": covered_by,
                "matched_keywords": sorted(matched_kws),
            }
            if not covered_by:
                errors.append(_make_issue(
                    "syllabus_coverage", unit, f"sessions.{sid}",
                    f"Missing syllabus session {sid}: '{stitle}' — no episode matched keywords {kws}",
                ))

    total_words = sum(int(ep.get("word_count", 0)) for ep in ep_breakdowns)
    if strict_length and ep_count > 0 and total_words < min_unit_words:
        errors.append(_make_issue(
            "episode_length", unit, "unit_total_words",
            f"Unit total spoken words {total_words} below minimum {min_unit_words} (~{total_words / EST_WPM:.1f} min vs >=40.0 min).",
        ))

    report: Dict[str, Any] = {
        "unit": unit,
        "mode": mode,
        "status": "PASS" if not errors else "FAIL",
        "episode_count": ep_count,
        "expected_count": ref_total,
        "total_words": total_words,
        "est_duration_min": round(total_words / EST_WPM, 2),
        "session_coverage": session_coverage,
        "errors": errors,
        "warnings": warnings,
        "episodes": ep_breakdowns,
    }

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="KTR COREBOOK deterministic 0-LLM QA Gate")
    parser.add_argument("--unit", required=True, help="Unit folder ID inside queue/ (e.g. SEM2-eee_U1)")
    parser.add_argument("--scripts-dir", required=True, help="Directory containing EP*_script.json files")
    parser.add_argument("--spine", default=None, help="Optional path to unit_spine.json")
    parser.add_argument("--out", default=None, help="Optional path to write qa_report.json")
    parser.add_argument("--queue-root", default=None, help="Optional override for queue/ directory")
    parser.add_argument("--no-length-check", action="store_true", help="Disable >=8 min/ep and >=40 min/unit word/board/beat floors")
    args = parser.parse_args(argv)

    report = audit_unit(
        unit=args.unit,
        scripts_dir=args.scripts_dir,
        queue_root=args.queue_root,
        spine_path=args.spine,
        out_path=args.out,
        strict_length=not args.no_length_check,
    )
    print(
        f"[QA GATE] {report['unit']} | mode={report['mode']} | status={report['status']} | "
        f"episodes={report['episode_count']}/{report['expected_count']} | "
        f"words={report['total_words']} (~{report['est_duration_min']:.1f} min) | "
        f"errors={len(report['errors'])} | warnings={len(report['warnings'])}"
    )
    for err in report["errors"]:
        print(f"  [ERROR] [{err['check']}] {err['episode']} ({err['field']}): {err['message']}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
