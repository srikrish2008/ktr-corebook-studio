"""Configuration, 2-key account switcher, 3-tier model router, R2 config, and path helpers."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = APP_ROOT / ".env"

# Load .env without overriding already-set environment variables
load_dotenv(dotenv_path=ENV_PATH, override=False)

BRAND_DISPLAY = "KTR COR\u039eBOOK"
WATERMARK_TEXT = "ktrcorebook"

# ---------------------------------------------------------------------------
# 3-Tier Role-Based Model Routing (Unit-Locked High Model)
# ---------------------------------------------------------------------------

HIGH_TIER_CHOICES = ["gemini-helium", "gemini-4-hydrogen"]
MEDIUM_TIER_MODELS = ["gemini-3.8-flash"]
LOW_TIER_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

# Legacy convenience list kept for compatibility
MODEL_PRIORITY = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", HIGH_TIER_CHOICES[0]).strip() or HIGH_TIER_CHOICES[0]
DEFAULT_OUTPUT_DIR = "./output"

# 2-Account API Key options
ACCOUNT_KEY_OPTIONS = [
    "Key 1 (Account A)",
    "Key 2 (Account B)",
]


def _clean_key(val: Optional[str]) -> str:
    k = (val or "").strip()
    if not k or k.lower().startswith("your_") or "api_key_here" in k.lower():
        return ""
    return k


def get_api_keys_map() -> Dict[str, str]:
    """Return mapping of UI account labels -> loaded API keys (with GEMINI_API_KEY fallback)."""
    legacy = _clean_key(os.getenv("GEMINI_API_KEY"))
    k1 = _clean_key(os.getenv("GEMINI_API_KEY_1")) or legacy
    k2 = _clean_key(os.getenv("GEMINI_API_KEY_2"))
    if not k2 and legacy and legacy != k1:
        k2 = legacy
    return {
        "Key 1 (Account A)": k1,
        "Key 2 (Account B)": k2,
    }


def _short_key_label(label: str) -> str:
    m = re.search(r"Key\s*(\d+)", label or "", flags=re.IGNORECASE)
    return f"Key {m.group(1)}" if m else ((label or "Key 1").strip() or "Key 1")


def get_available_api_keys(
    preferred_key: str = "",
    preferred_label: str = "Key 1",
) -> List[Tuple[str, str]]:
    """
    Return deduplicated list of (short_label, api_key) pairs starting with the preferred key.
    Checks GEMINI_API_KEY_1 / GEMINI_API_KEY (as Key 1) and GEMINI_API_KEY_2 (as Key 2).
    """
    ordered: List[Tuple[str, str]] = []
    seen_keys: set[str] = set()

    pref_clean = _clean_key(preferred_key)
    pref_lbl = _short_key_label(preferred_label)
    if pref_clean:
        ordered.append((pref_lbl, pref_clean))
        seen_keys.add(pref_clean)

    keys_map = get_api_keys_map()
    for full_label, val in keys_map.items():
        if val and val not in seen_keys:
            short_lbl = _short_key_label(full_label)
            # Avoid duplicate label collisions if a custom preferred key used the same label
            if any(lbl == short_lbl for lbl, _ in ordered):
                idx = 1
                while any(lbl == f"Key {idx}" for lbl, _ in ordered):
                    idx += 1
                short_lbl = f"Key {idx}"
            ordered.append((short_lbl, val))
            seen_keys.add(val)

    return ordered


def resolve_api_key(account_label: str = "Key 1 (Account A)") -> str:
    """Resolve selected account label to its configured GEMINI_API_KEY."""
    keys = get_api_keys_map()
    if account_label in keys and keys[account_label]:
        return keys[account_label]
    # Fallback to whichever key exists if user picked an empty slot
    return keys.get("Key 1 (Account A)") or keys.get("Key 2 (Account B)") or ""


def get_env_api_key() -> str:
    """Legacy helper returning default active key."""
    return resolve_api_key("Key 1 (Account A)")


def get_env_model() -> str:
    """Return configured default high-tier model from .env."""
    m = (os.getenv("GEMINI_MODEL") or HIGH_TIER_CHOICES[0]).strip()
    return m if m in HIGH_TIER_CHOICES else HIGH_TIER_CHOICES[0]


def get_tier_model_chain(tier: str, locked_high_model: Optional[str] = None) -> List[str]:
    """
    Strict role-based model routing:
    - HIGH   : chosen unit model first, then peer HIGH_TIER model ONLY after all keys fail
               (NEVER silently downgrades to Flash-Lite / MEDIUM / LOW!)
    - MEDIUM : gemini-3.8-flash
    - LOW    : gemini-3.5-flash-lite -> gemini-3.1-flash-lite
    """
    t = (tier or "HIGH").strip().upper()
    if t == "HIGH":
        chosen = (locked_high_model or get_env_model()).strip()
        if chosen not in HIGH_TIER_CHOICES:
            chosen = HIGH_TIER_CHOICES[0]
        return [chosen] + [m for m in HIGH_TIER_CHOICES if m != chosen]
    if t == "MEDIUM":
        return list(MEDIUM_TIER_MODELS)
    if t == "LOW":
        return list(LOW_TIER_MODELS)
    raise ValueError(f"Unknown routing tier: {tier!r}")


def build_model_chain(preferred_model: Optional[str] = None) -> List[str]:
    """Legacy fallback chain helper kept for compatibility."""
    chain: List[str] = []
    pref = (preferred_model or "").strip()
    if pref:
        chain.append(pref)
    for m in MODEL_PRIORITY:
        if m not in chain:
            chain.append(m)
    return chain


# ---------------------------------------------------------------------------
# Voice, Video & Pacing Constants
# ---------------------------------------------------------------------------

VOICE_OPTIONS = {
    "en-IN-PrabhatNeural (Male — Indian English)": "en-IN-PrabhatNeural",
    "en-IN-NeerjaNeural (Female — Indian English)": "en-IN-NeerjaNeural",
}
DEFAULT_VOICE = "en-IN-PrabhatNeural"
DEFAULT_RATE_PCT = 15  # +15% crisp note-taking pace

UNIT_OPTIONS = ["U1", "U2", "U3", "U4", "U5"]

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 5
AUDIO_BITRATE_KBPS = 64
AUDIO_SAMPLE_RATE = 24000
AUDIO_CHANNELS = 1
TARGET_SIZE_MB = 7.5
MAX_SIZE_MB = 8.0
SLIDE_TAIL_PAUSE_SEC = 0.42
PULSE_HALF_PERIOD_SEC = 1.80

MIN_EPISODES = 5
MAX_EPISODES = 9

PAUSE_AND_PREDICT_SEC = 2.0
CHEAT_SHEET_HOLD_SEC = 10.0

MIN_BEATS_PER_EPISODE = 20
MAX_BEATS_PER_EPISODE = 28
MIN_WORDS_GUARD = 1100
TARGET_WORDS_MIN = 1150
TARGET_WORDS_MAX = 1350
MAX_WORDS_GUARD = 1450


# ---------------------------------------------------------------------------
# Cloudflare R2 Configuration (Optional)
# ---------------------------------------------------------------------------

def get_r2_config() -> Dict[str, str]:
    """Return Cloudflare R2 credentials from env/.env."""
    return {
        "endpoint_url": (os.getenv("R2_ENDPOINT_URL") or "").strip(),
        "access_key_id": (os.getenv("R2_ACCESS_KEY_ID") or "").strip(),
        "secret_access_key": (os.getenv("R2_SECRET_ACCESS_KEY") or "").strip(),
        "bucket_name": (os.getenv("R2_BUCKET_NAME") or "").strip(),
        "public_base_url": (os.getenv("R2_PUBLIC_BASE_URL") or "").strip().rstrip("/"),
    }


def is_r2_configured() -> bool:
    cfg = get_r2_config()
    return all(cfg[k] for k in ("endpoint_url", "access_key_id", "secret_access_key", "bucket_name"))


# ---------------------------------------------------------------------------
# FFmpeg Verification & Path Helpers
# ---------------------------------------------------------------------------

def check_ffmpeg() -> Tuple[bool, Optional[str], Optional[str], str]:
    """Verify both ffmpeg and ffprobe exist on PATH."""
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if ffmpeg_path and ffprobe_path:
        return True, ffmpeg_path, ffprobe_path, f"FFmpeg ready: {ffmpeg_path}"

    missing = [n for n, p in (("ffmpeg", ffmpeg_path), ("ffprobe", ffprobe_path)) if not p]
    msg = (
        f"Missing on PATH: {', '.join(missing)}.\n"
        "Install FFmpeg on Windows with:\n"
        "  winget install --id Gyan.FFmpeg -e\n"
        "Or download a full build from https://www.gyan.dev/ffmpeg/builds/, add bin\\ to PATH, and restart."
    )
    return False, ffmpeg_path, ffprobe_path, msg


def normalize_unit(unit_value: str | int) -> Tuple[int, str]:
    s = str(unit_value).strip().upper()
    m = re.search(r"(\d+)", s)
    if not m:
        raise ValueError(f"Invalid unit number: {unit_value!r}")
    num = int(m.group(1))
    if not (1 <= num <= 20):
        raise ValueError(f"Unit number out of range: {num}")
    return num, f"U{num}"


def sanitize_code(code: str, fallback: str = "SUBJECT") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", (code or "").strip()).strip("-_")
    return cleaned or fallback


def sanitize_semester(semester: str, fallback: str = "SEM") -> str:
    """Convert 'R2027 Sem 2' or 'R2027-Sem2' -> 'R2027-Sem2' for clean R2-ready folder paths."""
    s = (semester or "").strip()
    if not s:
        return fallback
    s = re.sub(r"[-\s]*Sem\s*(\d+)", r"-Sem\1", s, flags=re.IGNORECASE)
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-_")
    return s or fallback


def get_bundle_root(
    base_dir: str | Path,
    semester: str,
    subject_code: str,
    unit_value: str | int,
) -> Path:
    """Return output/{SEM}/{SUBJ}/{UNIT}/ directory path (Cloudflare R2 ready)."""
    sem = sanitize_semester(semester)
    subj = sanitize_code(subject_code)
    _, unit_tag = normalize_unit(unit_value)
    return Path(base_dir) / sem / subj / unit_tag


def get_bundle_dirs(
    base_dir: str | Path,
    semester: str,
    subject_code: str,
    unit_value: str | int,
) -> Dict[str, Path]:
    """Return structured subfolders for a 9-asset unit bundle."""
    root = get_bundle_root(base_dir, semester, subject_code, unit_value)
    return {
        "root": root,
        "videos": root / "videos",
        "scripts": root / "_scripts",
        "pro": root / "pro",
        "plus": root / "plus",
        "spine": root / "unit_spine.json",
        "manifest": root / "manifest.json",
    }


def get_unit_output_dir(base_dir: str | Path, subject_code: str, unit_value: str | int) -> Path:
    """Legacy helper returning output/<subjectCode>/U<unit>."""
    code = sanitize_code(subject_code)
    _, unit_tag = normalize_unit(unit_value)
    return Path(base_dir) / code / unit_tag


def get_episode_output_path(
    base_dir: str | Path,
    subject_code: str,
    unit_value: str | int,
    ep_num: int,
    semester: Optional[str] = None,
    bundle_mode: bool = False,
) -> Path:
    """Return MP4 path (bundle mode: output/{SEM}/{SUBJ}/{UNIT}/videos/EP01.mp4)."""
    if bundle_mode and semester:
        dirs = get_bundle_dirs(base_dir, semester, subject_code, unit_value)
        return dirs["videos"] / f"EP{int(ep_num):02d}.mp4"
    code = sanitize_code(subject_code)
    _, unit_tag = normalize_unit(unit_value)
    return Path(base_dir) / code / unit_tag / f"{code}_{unit_tag}_EP{int(ep_num):02d}.mp4"


def compute_target_video_kbps(
    duration_sec: float,
    target_mb: float = TARGET_SIZE_MB,
    audio_kbps: int = AUDIO_BITRATE_KBPS,
) -> int:
    safe_duration = max(float(duration_sec), 1.0)
    return max(25, int((target_mb * 8192 / safe_duration) - audio_kbps))


def format_rate_str(rate_pct: int) -> str:
    return f"{int(rate_pct):+d}%"


# ---------------------------------------------------------------------------
# Spelling & TTS Pronunciation Guards
# ---------------------------------------------------------------------------

_SPELLING_FIXES = [
    (re.compile(r"\bSchwartz's\s+theorem\b", re.IGNORECASE), "Schwarz's theorem"),
    (re.compile(r"\bShwarz's\s+theorem\b", re.IGNORECASE), "Schwarz's theorem"),
    (re.compile(r"\bSchwartz'?s\b", re.IGNORECASE), "Schwarz's"),
    (re.compile(r"\bSchwarz\s+theorem\b", re.IGNORECASE), "Schwarz's theorem"),
    (re.compile(r"\bClairut'?s\b", re.IGNORECASE), "Clairaut's"),
    (re.compile(r"\bClairot'?s\b", re.IGNORECASE), "Clairaut's"),
    (re.compile(r"\bLeibinitz\b", re.IGNORECASE), "Leibniz"),
    (re.compile(r"\bLiebniz\b", re.IGNORECASE), "Leibniz"),
    (re.compile(r"\bMaclauren\b", re.IGNORECASE), "Maclaurin"),
    (re.compile(r"\bMcLaurin\b", re.IGNORECASE), "Maclaurin"),
    (re.compile(r"\bLagrangean\b", re.IGNORECASE), "Lagrangian"),
    (re.compile(r"\bEulerean\b", re.IGNORECASE), "Eulerian"),
    (re.compile(r"\bJacobien\b", re.IGNORECASE), "Jacobian"),
    (re.compile(r"\bHessien\b", re.IGNORECASE), "Hessian"),
    (re.compile(r"\bLaplacien\b", re.IGNORECASE), "Laplacian"),
]


def fix_math_spelling(text: str) -> str:
    if not text:
        return ""
    out = text
    for pattern, replacement in _SPELLING_FIXES:
        out = pattern.sub(replacement, out)
    return out


_TTS_LATEX_REPLACEMENTS = [
    (r"\\partial", " partial "),
    (r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r" \1 over \2 "),
    (r"\\sqrt\{([^{}]+)\}", r" square root of \1 "),
    (r"\\int", " integral "),
    (r"\\sum", " sum "),
    (r"\\infty", " infinity "),
    (r"\\approx", " approximately equals "),
    (r"\\neq|\\ne\b", " not equal to "),
    (r"\\leq|\\le\b", " less than or equal to "),
    (r"\\geq|\\ge\b", " greater than or equal to "),
    (r"\\times", " times "),
    (r"\\cdot", " dot "),
    (r"\\pm", " plus or minus "),
    (r"\\to|\\rightarrow", " tends to "),
    (r"\\Rightarrow|\\implies", " implies "),
    (r"\\alpha", " alpha "),
    (r"\\beta", " beta "),
    (r"\\gamma", " gamma "),
    (r"\\delta", " delta "),
    (r"\\epsilon|\\varepsilon", " epsilon "),
    (r"\\theta", " theta "),
    (r"\\lambda", " lambda "),
    (r"\\mu", " mu "),
    (r"\\pi", " pi "),
    (r"\\sigma", " sigma "),
    (r"\\phi|\\varphi", " phi "),
    (r"\\omega", " omega "),
    (r"\\nabla", " del "),
]


_ROMAN_SPOKEN = {
    "I": "one",
    "II": "two",
    "III": "three",
    "IV": "four",
    "V": "five",
    "VI": "six",
    "VII": "seven",
    "VIII": "eight",
    "IX": "nine",
    "X": "ten",
}

_ROMAN_BIO_TERM_RE = re.compile(
    r"\b(Meiosis|Mitosis|Phase|Prophase|Metaphase|Anaphase|Telophase|"
    r"Stage|Type|Class|Complex|Factor|Polymerase|Pol|Domain|Unit|"
    r"Generation|Filial|Law|Group|Part|Step|Tier|Photosystem|Filtration)\s+"
    r"(VIII|VII|VI|IV|IX|III|II|I|V|X)\b",
    re.IGNORECASE,
)

_ROMAN_PAIR_RE = re.compile(
    r"\b(Meiosis|Mitosis|Phase|Prophase|Metaphase|Anaphase|Telophase|"
    r"Photosystem|Complex|Type|Stage)\s+(I|II|III|IV)\s*(and|&|/|,)\s*(II|III|IV|V)\b",
    re.IGNORECASE,
)

_TTS_PHONETIC_OVERRIDES = [
    (re.compile(r"\bcentromeres\b", re.IGNORECASE), "sentro-meers"),
    (re.compile(r"\bcentromere\b", re.IGNORECASE), "sentro-meer"),
    (re.compile(r"\bSchleiden\b", re.IGNORECASE), "Shly-den"),
    (re.compile(r"\bSchwann\b", re.IGNORECASE), "Shvahn"),
    (re.compile(r"\bVirchow\b", re.IGNORECASE), "Veer-koh"),
    (re.compile(r"\bNicolson\b", re.IGNORECASE), "Nickolson"),
    (re.compile(r"\bJanssen\b", re.IGNORECASE), "Yansen"),
    (re.compile(r"\bkinetochores\b", re.IGNORECASE), "ky-neto-cores"),
    (re.compile(r"\bkinetochore\b", re.IGNORECASE), "ky-neto-core"),
    (re.compile(r"\bcytokinesis\b", re.IGNORECASE), "syto-kynesis"),
    (re.compile(r"\bnucleolus\b", re.IGNORECASE), "noo-klee-oh-lus"),
    (re.compile(r"\bchromatids\b", re.IGNORECASE), "kro-ma-tids"),
    (re.compile(r"\bchromatid\b", re.IGNORECASE), "kro-ma-tid"),
    (re.compile(r"\bkaryotype\b", re.IGNORECASE), "karry-oh-type"),
    (re.compile(r"\beukaryotic\b", re.IGNORECASE), "yoo-karry-otic"),
    (re.compile(r"\bprokaryotic\b", re.IGNORECASE), "pro-karry-otic"),
]


def normalize_exam_tag_display(text: str) -> str:
    """Clean cramped tags like '2026 CA1 (A A | 12M)' -> '2026 CA1 · Slot A Set A | 12M' & normalize '&' spacing."""
    if not text:
        return ""
    out = text
    # Fix cramped ampersands like 'Schleiden&Schwann' -> 'Schleiden & Schwann'
    out = re.sub(r"([A-Za-z0-9])&([A-Za-z0-9])", r"\1 & \2", out)
    # Fix '2026 CA1 (A A | 12M)' -> '2026 CA1 - Slot A Set A | 12M'
    out = re.sub(
        r"\b(\d{4}\s+(?:CA|CT)\s*\d)\s*\(\s*([A-D])\s+([A-D])\s*(?:\|\s*(\d+M))?\s*\)",
        lambda m: f"{m.group(1)} - Slot {m.group(2)} Set {m.group(3)}" + (f" | {m.group(4)}" if m.group(4) else ""),
        out,
        flags=re.IGNORECASE,
    )
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def _replace_roman_pair(m: re.Match) -> str:
    term, r1, sep, r2 = m.group(1), m.group(2).upper(), m.group(3), m.group(4).upper()
    conn = " and " if sep == "/" else f" {sep} "
    return f"{term} {_ROMAN_SPOKEN[r1]}{conn}{_ROMAN_SPOKEN[r2]}"


def _replace_roman_term(m: re.Match) -> str:
    term, rom = m.group(1), m.group(2).upper()
    return f"{term} {_ROMAN_SPOKEN[rom]}"


def fix_tts_pronunciation(text: str) -> str:
    if not text:
        return ""
    out = fix_math_spelling(normalize_exam_tag_display(text))
    out = re.sub(r"COR\u039eBOOK|COREBOOK", "Corebook", out, flags=re.IGNORECASE)
    out = re.sub(r"\bKTR\b", "K T R", out, flags=re.IGNORECASE)
    out = re.sub(r"\bktrcorebook\b", "K T R Corebook", out, flags=re.IGNORECASE)
    out = re.sub(r"\b([35])[′']", r"\1 prime", out)
    # Clean exam tags for natural spoken TTS ('2026 CA1 (A B)' -> '2026 C A one, Slot A, Set B')
    out = re.sub(
        r"\b(CA|CT)\s*(\d)\s*,?\s*(?:-\s*)?(?:Slot\s+([A-D])\s+Set\s+([A-D])|\(\s*([A-D])\s+([A-D])\s*\)|([A-D])\s+([A-D]))\b",
        lambda m: (
            f"{'C A' if m.group(1).upper() == 'CA' else 'C T'} "
            f"{_ROMAN_SPOKEN.get(m.group(2), {'1': 'one', '2': 'two', '3': 'three'}.get(m.group(2), m.group(2)))}, "
            f"Slot {m.group(3) or m.group(5) or m.group(7)}, "
            f"Set {m.group(4) or m.group(6) or m.group(8)}"
        ),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"\bCA\s*1\b", "C A one", out, flags=re.IGNORECASE)
    out = re.sub(r"\bCA\s*2\b", "C A two", out, flags=re.IGNORECASE)
    out = re.sub(r"\bCT\s*1\b", "C T one", out, flags=re.IGNORECASE)
    out = re.sub(r"\bCT\s*2\b", "C T two", out, flags=re.IGNORECASE)
    out = re.sub(r"\s*&\s*", " and ", out)
    out = out.replace("$$", " ").replace("$", " ")
    for pat, repl in _TTS_LATEX_REPLACEMENTS:
        out = re.sub(pat, repl, out)
    # Spoken Roman numerals after biology/science terms (e.g. Meiosis II -> Meiosis two)
    out = _ROMAN_PAIR_RE.sub(_replace_roman_pair, out)
    out = _ROMAN_BIO_TERM_RE.sub(_replace_roman_term, out)
    # Phonetic overrides for commonly mispronounced terms (audio only)
    for pat, repl in _TTS_PHONETIC_OVERRIDES:
        out = pat.sub(repl, out)
    # Scientific notation & Unicode superscripts -> natural spoken English
    _sup_trans = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
    out = re.sub(
        r"×\s*10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)",
        lambda m: f" times 10 to the {m.group(1).translate(_sup_trans).replace('-', 'minus ')}",
        out,
    )
    out = re.sub(
        r"\b10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)",
        lambda m: f"10 to the {m.group(1).translate(_sup_trans).replace('-', 'minus ')}",
        out,
    )
    out = re.sub(r"×\s*10\^\s*-\s*(\d+)", r" times 10 to the minus \1", out)
    out = re.sub(r"×\s*10\^\s*(\d+)", r" times 10 to the \1", out)
    out = re.sub(r"×\s*10\^", " times 10 to the ", out)
    out = re.sub(r"\b10\^\s*-\s*(\d+)", r"10 to the minus \1", out)
    out = re.sub(r"\b10\^\s*(\d+)", r"10 to the \1", out)
    out = out.replace("×", " times ")
    # Negative differential/variable prefix (e.g. '-d' -> 'minus d', without breaking hyphenated words)
    out = re.sub(r"(?<![A-Za-z0-9])[-−]d(?![a-z]{2})", "minus d", out)
    # Greek & subscript symbols (specific compounds BEFORE bare 'ε')
    out = out.replace("εᵣ", " epsilon r ").replace("\u03b5\u1d63", " epsilon r ")
    out = out.replace("ε_r", " epsilon r ").replace("ε₀", " epsilon zero ")
    out = out.replace("ε_0", " epsilon zero ").replace("ε", " epsilon ")
    out = out.replace("ρ", " rho ").replace("∇", " del ")
    out = out.replace("∂", " partial ").replace("∫", " integral ").replace("∑", " sum ")
    out = re.sub(r"\bdl\b", "d l", out)
    out = out.replace("≠", " not equal to ").replace("≤", " less than or equal to ")
    out = out.replace("≥", " greater than or equal to ").replace("∞", " infinity ")
    out = out.replace("→", " leads to ").replace("⇒", " implies ").replace("±", " plus or minus ")
    out = out.replace("↔", " pairs with ").replace("↳", " ")
    out = out.replace("`", "").replace("**", "").replace("[[", "").replace("]]", "")
    out = out.replace("{{", "").replace("}}", "").replace("!!", "")
    out = re.sub(r"\\([a-zA-Z]+)", r" \1 ", out)
    return re.sub(r"\s+", " ", out).strip()
