"""Khan Academy / Dr. E. Suresh matte blackboard progressive renderer (1280x720).

Design principles:
- ZERO PPT boxes or stacked card borders. Pure matte dark chalkboard (#0B1117).
- EXACTLY 3 subtle low-opacity 'ktrcorebook' background watermarks:
  (1) top-left corner, (2) soft center diagonal, (3) bottom-right corner.
- On-screen branding 'KTR CORΞBOOK', exact 'VIDEO X OF 10' badge, slim 'EP X / 10' footer bar.
- Semantic chalk colors: Cyan (active), Amber (secondary/highlight/question),
  Green (final result/takeaway/retained), Red (exam trap/removed intron).
- Progressive note-taking reveal: each beat adds ONE line, formula, arrow, trap,
  or vector diagram step, keeping prior notes softly dimmed and pulsing the active line.
- Real vector diagrams: sequence_bar (with splicing cut-out loop arrows & joined result bar),
  flowchart, comparison T-chart, number_line, graph, and matrix.
"""

from __future__ import annotations

import io
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import VIDEO_HEIGHT, VIDEO_WIDTH, WATERMARK_TEXT, fix_math_spelling
from .llm_planner import (
    BoardBeat,
    BoardScreen,
    DiagramBlock,
    DiagramEdge,
    DiagramNode,
    DiagramSegment,
)

# Crisp textbook STIX math typography
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"

# ---------------------------------------------------------------------------
# Matte Blackboard Palette (Zero Clutter)
# ---------------------------------------------------------------------------

BG_BASE = (11, 17, 23)              # #0B1117 matte slate blackboard
BG_CENTER = (18, 27, 38)            # gentle chalk center glow
TOPBAR_BG = (9, 14, 20, 238)
HAIRLINE = (32, 46, 64, 255)

CHALK_WHITE = (236, 242, 248, 255)
CHALK_DIM = (186, 198, 212, 215)    # softer chalk for completed prior beats
CHALK_MUTED = (138, 155, 176, 255)

COLOR_CYAN = (34, 211, 238, 255)    # #22D3EE — active concept / variable
COLOR_AMBER = (251, 191, 36, 255)   # #FBBF24 — secondary / highlight / exam Q
COLOR_GREEN = (74, 222, 128, 255)   # #4ADE80 — final result / retained exon
COLOR_RED = (248, 113, 113, 255)    # #F87171 — exam trap / removed intron

COLOR_MAP: Dict[str, Tuple[int, int, int, int]] = {
    "white": CHALK_WHITE,
    "cyan": COLOR_CYAN,
    "amber": COLOR_AMBER,
    "green": COLOR_GREEN,
    "red": COLOR_RED,
}
HEX_MAP: Dict[str, str] = {
    "white": "#ECF2F8",
    "cyan": "#22D3EE",
    "amber": "#FBBF24",
    "green": "#4ADE80",
    "red": "#F87171",
}

WATERMARK_CORNER_RGBA = (226, 232, 240, 28)  # subtle ~11% opacity
WATERMARK_CENTER_RGBA = (226, 232, 240, 18)  # subtle ~7% opacity

_BASE_CANVAS_CACHE: Optional[Image.Image] = None


# ---------------------------------------------------------------------------
# Helpers — Font & Color
# ---------------------------------------------------------------------------

def _dim_rgba(col: Tuple[int, int, int, int], factor: float = 0.72) -> Tuple[int, int, int, int]:
    return (
        int(col[0] * factor + BG_BASE[0] * (1.0 - factor)),
        int(col[1] * factor + BG_BASE[1] * (1.0 - factor)),
        int(col[2] * factor + BG_BASE[2] * (1.0 - factor)),
        col[3],
    )


def _tint_fill(col: Tuple[int, int, int, int], alpha: int = 38) -> Tuple[int, int, int, int]:
    return (col[0], col[1], col[2], alpha)


def _find_font(candidates: Sequence[str]) -> Optional[str]:
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    mpl_fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name in candidates:
        for d in (win_fonts, mpl_fonts):
            p = d / name
            if p.exists():
                return str(p)
    return None


def _load_font(size: int, kind: str = "regular") -> ImageFont.FreeTypeFont:
    if kind == "bold":
        cands = ("segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf")
    elif kind == "semibold":
        cands = ("seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf")
    elif kind == "italic":
        cands = ("segoeuii.ttf", "DejaVuSans-Oblique.ttf", "ariali.ttf")
    elif kind == "mono":
        cands = ("consola.ttf", "DejaVuSansMono.ttf", "lucon.ttf")
    elif kind == "mono_bold":
        cands = ("consolab.ttf", "DejaVuSansMono-Bold.ttf", "consola.ttf")
    elif kind == "chalk":
        # Clean handwritten-feel font only for tiny chalk labels/accents if available
        cands = ("seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf")
    elif kind == "math":
        cands = ("DejaVuSans.ttf", "seguisym.ttf", "segoeui.ttf", "arial.ttf")
    else:
        cands = ("segoeui.ttf", "DejaVuSans.ttf", "arial.ttf")
    path = _find_font(cands)
    if path:
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Matte Blackboard Canvas + EXACTLY 3 Watermarks
# ---------------------------------------------------------------------------

def _build_base_canvas() -> Image.Image:
    """Create matte #0B1117 blackboard with subtle chalk texture & EXACTLY 3 'ktrcorebook' watermarks."""
    global _BASE_CANVAS_CACHE
    if _BASE_CANVAS_CACHE is not None:
        return _BASE_CANVAS_CACHE.copy()

    w, h = VIDEO_WIDTH, VIDEO_HEIGHT
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / (w * 0.65)
    ny = (yy - h * 0.44) / (h * 0.70)
    dist = np.clip(np.sqrt(nx * nx + ny * ny), 0.0, 1.0)
    t = (1.0 - dist) ** 1.6

    # Silky noiseless matte blackboard gradient (zero random pixel grain so x264 spends 100% bits on crisp text!)
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    for c in range(3):
        base_ch = BG_BASE[c] + (BG_CENTER[c] - BG_BASE[c]) * t
        arr[:, :, c] = np.clip(base_ch, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255

    base = Image.fromarray(arr, mode="RGBA")

    # ------------------------------------------------------------------
    # EXACTLY 3 subtle low-opacity 'ktrcorebook' background watermarks
    # ------------------------------------------------------------------
    wm_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    wm_draw = ImageDraw.Draw(wm_layer)
    wm_corner_font = _load_font(17, kind="mono_bold")
    wm_center_font = _load_font(82, kind="mono_bold")

    # Watermark 1/3: Top-left corner
    wm_draw.text((22, 63), WATERMARK_TEXT, font=wm_corner_font, fill=WATERMARK_CORNER_RGBA)

    # Watermark 2/3: Soft center diagonal
    bbox = wm_center_font.getbbox(WATERMARK_TEXT)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 40
    center_stamp = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    ImageDraw.Draw(center_stamp).text(
        (pad - bbox[0], pad - bbox[1]),
        WATERMARK_TEXT,
        font=wm_center_font,
        fill=WATERMARK_CENTER_RGBA,
    )
    rotated = center_stamp.rotate(24, resample=Image.BICUBIC, expand=True)
    wm_layer.alpha_composite(rotated, ((w - rotated.size[0]) // 2, (h - rotated.size[1]) // 2))

    # Watermark 3/3: Bottom-right corner
    br_bbox = wm_corner_font.getbbox(WATERMARK_TEXT)
    br_w, br_h = br_bbox[2] - br_bbox[0], br_bbox[3] - br_bbox[1]
    wm_draw.text(
        (w - br_w - 22, h - br_h - 46),
        WATERMARK_TEXT,
        font=wm_corner_font,
        fill=WATERMARK_CORNER_RGBA,
    )

    _BASE_CANVAS_CACHE = Image.alpha_composite(base, wm_layer)
    return _BASE_CANVAS_CACHE.copy()


# ---------------------------------------------------------------------------
# Header & Bottom EP X / 10 Progress Bar
# ---------------------------------------------------------------------------

def _draw_header(
    draw: ImageDraw.ImageDraw,
    ep_num: int,
    semester: str,
    subject_code: str,
    unit_tag: str,
    total_episodes: int = 7,
) -> None:
    w = VIDEO_WIDTH
    draw.rectangle([0, 0, w, 56], fill=TOPBAR_BG)
    draw.line([(0, 56), (w, 56)], fill=HAIRLINE, width=1)

    brand_font = _load_font(20, kind="bold")
    meta_font = _load_font(15, kind="regular")
    x = 34
    for txt, col in (("KTR COR", CHALK_WHITE), ("\u039e", COLOR_CYAN), ("BOOK", CHALK_WHITE)):
        draw.text((x, 15), txt, font=brand_font, fill=col)
        x += brand_font.getlength(txt)
    x += 18
    draw.line([(x, 16), (x, 40)], fill=(52, 68, 88, 255), width=2)
    x += 18
    meta = " · ".join(p for p in (semester.strip(), subject_code.strip(), unit_tag.strip()) if p)
    draw.text((x, 19), meta, font=meta_font, fill=CHALK_MUTED)

    tot = max(1, int(total_episodes))
    badge_text = f"VIDEO {int(ep_num)} OF {tot}"
    badge_font = _load_font(15, kind="bold")
    bw = badge_font.getlength(badge_text)
    bx2 = w - 34
    bx1 = int(bx2 - bw - 32)
    draw.rounded_rectangle(
        [bx1, 12, bx2, 44],
        radius=16,
        fill=(14, 34, 48, 235),
        outline=COLOR_CYAN,
        width=2,
    )
    draw.text((bx1 + 16, 18), badge_text, font=badge_font, fill=CHALK_WHITE)


def _draw_footer(
    draw: ImageDraw.ImageDraw,
    ep_num: int,
    board_idx: int,
    total_boards: int,
    global_beat_idx: int,
    total_beats: int,
    total_episodes: int = 7,
) -> None:
    w, h = VIDEO_WIDTH, VIDEO_HEIGHT
    bar_h = 6
    bar_y = h - bar_h
    meta_font = _load_font(14, kind="mono")
    ep_font = _load_font(14, kind="mono_bold")

    tot = max(1, int(total_episodes))
    left = f"Board {board_idx}/{total_boards}  ·  Beat {global_beat_idx}/{total_beats}"
    draw.text((34, bar_y - 25), left, font=meta_font, fill=CHALK_MUTED)

    ep_label = f"EP {int(ep_num)} / {tot}"
    ew = ep_font.getlength(ep_label)
    draw.text((w - ew - 34, bar_y - 25), ep_label, font=ep_font, fill=COLOR_CYAN)

    draw.rectangle([0, bar_y, w, h], fill=(22, 32, 46, 255))
    beat_frac = max(0.0, min(1.0, global_beat_idx / max(total_beats, 1)))
    overall_frac = max(0.0, min(1.0, ((int(ep_num) - 1) + beat_frac) / float(tot)))
    fill_w = max(8, int(w * overall_frac))
    draw.rectangle([0, bar_y, fill_w, h], fill=COLOR_CYAN)
    for k in range(1, tot):
        tx = int(w * k / float(tot))
        draw.line([(tx, bar_y), (tx, h)], fill=(11, 17, 23, 180), width=2)


# ---------------------------------------------------------------------------
# Chalk Inline Markup Parser & Wrapping
# ---------------------------------------------------------------------------

def _parse_chalk_segments(
    text: str,
    default_col: Tuple[int, int, int, int],
    dim_factor: float = 1.0,
) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    """Parse **cyan**, [[amber]], {{green}}, !!red!! inline chalk markers."""
    txt = fix_math_spelling(text or "")
    token_re = re.compile(r"(\*\*[^*]+\*\*|\[\[[^\]]+\]\]|\{\{[^}]+\}\}|!![^!]+!!)")
    out: List[Tuple[str, Tuple[int, int, int, int]]] = []
    for part in token_re.split(txt):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            c, s = COLOR_CYAN, part[2:-2]
        elif part.startswith("[[") and part.endswith("]]") and len(part) > 4:
            c, s = COLOR_AMBER, part[2:-2]
        elif part.startswith("{{") and part.endswith("}}") and len(part) > 4:
            c, s = COLOR_GREEN, part[2:-2]
        elif part.startswith("!!") and part.endswith("!!") and len(part) > 4:
            c, s = COLOR_RED, part[2:-2]
        else:
            c, s = default_col, part
        if dim_factor < 1.0:
            c = _dim_rgba(c, dim_factor)
        out.append((s, c))
    return out


def _wrap_segments(
    segments: List[Tuple[str, Tuple[int, int, int, int]]],
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> List[List[Tuple[str, Tuple[int, int, int, int]]]]:
    atoms: List[Tuple[str, Tuple[int, int, int, int]]] = []
    for txt, col in segments:
        for tok in re.split(r"(\s+)", txt):
            if tok:
                atoms.append((tok, col))

    lines: List[List[Tuple[str, Tuple[int, int, int, int]]]] = []
    cur: List[Tuple[str, Tuple[int, int, int, int]]] = []
    cur_w = 0.0
    for tok, col in atoms:
        if tok.isspace():
            if not cur:
                continue
            sp_w = font.getlength(" ")
            if cur_w + sp_w <= max_width:
                cur.append((" ", col))
                cur_w += sp_w
            continue
        tw = font.getlength(tok)
        if cur and cur_w + tw > max_width:
            while cur and cur[-1][0].isspace():
                cur.pop()
            lines.append(cur)
            cur = [(tok, col)]
            cur_w = tw
        else:
            cur.append((tok, col))
            cur_w += tw
    if cur:
        while cur and cur[-1][0].isspace():
            cur.pop()
        if cur:
            lines.append(cur)
    return lines


def _wrap_plain(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    words = (text or "").split()
    if not words:
        return []
    lines: List[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        if font.getlength(cand) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


# ---------------------------------------------------------------------------
# STIX Equation Renderer (Matplotlib mathtext, tightly cropped, zero box!)
# ---------------------------------------------------------------------------

def _sanitize_eq_for_mathtext(eq: str) -> str:
    s = (eq or "").strip()
    s = re.sub(r"\\(?:color|textcolor)\{[^{}]*\}\{([^{}]*)\}", r"\1", s)
    s = s.replace("$$", "").replace("$", "")
    s = re.sub(r"\\implies\b", r"\\Rightarrow", s)
    s = re.sub(r"\\iff\b", r"\\Leftrightarrow", s)
    s = re.sub(r"\\dfrac\b", r"\\frac", s)
    s = re.sub(r"\\tfrac\b", r"\\frac", s)
    s = re.sub(r"\\text\{([^{}]*)\}", r"\\mathrm{\1}", s)
    s = re.sub(r"\\operatorname\{([^{}]*)\}", r"\\mathrm{\1}", s)
    s = re.sub(r"\\(quad|qquad)", r"\\ ", s)
    for k, v in {
        "∂": r"\partial ", "∫": r"\int ", "∑": r"\sum ", "√": r"\sqrt ",
        "∞": r"\infty ", "≠": r"\neq ", "≤": r"\leq ", "≥": r"\geq ",
        "≈": r"\approx ", "±": r"\pm ", "×": r"\times ", "·": r"\cdot ",
        "→": r"\rightarrow ", "⇒": r"\Rightarrow ", "⇔": r"\Leftrightarrow ",
        "↔": r"\leftrightarrow ", "α": r"\alpha ", "β": r"\beta ",
        "γ": r"\gamma ", "δ": r"\delta ", "θ": r"\theta ", "λ": r"\lambda ",
        "μ": r"\mu ", "π": r"\pi ", "σ": r"\sigma ", "φ": r"\phi ",
        "ω": r"\omega ", "²": r"^2", "³": r"^3", "′": r"'", "−": "-", "–": "-",
    }.items():
        s = s.replace(k, v)
    return s.strip()


def _render_equation_rgba(
    equation: str,
    color_hex: str,
    font_size: int,
    max_width: int,
    max_height: int,
) -> Optional[Image.Image]:
    eq = (equation or "").strip()
    if not eq:
        return None

    has_latex = bool(re.search(r"[\\^_{}]", eq))
    if not has_latex:
        font = _load_font(font_size + 5, kind="math")
        rgba = tuple(int(color_hex.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)) + (255,)
        tw = font.getlength(eq)
        while tw > max_width and font_size > 12:
            font_size -= 2
            font = _load_font(font_size + 5, kind="math")
            tw = font.getlength(eq)
        img = Image.new("RGBA", (max(20, int(tw) + 12), int((font_size + 6) * 1.45)), (0, 0, 0, 0))
        ImageDraw.Draw(img).text((4, 3), eq, font=font, fill=rgba)
        bb = img.getbbox()
        return img.crop(bb) if bb else img

    mt_expr = _sanitize_eq_for_mathtext(eq)
    try:
        fig = plt.figure(figsize=(14, 2.2), dpi=200)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.patch.set_alpha(0.0)
        ax.text(0.01, 0.5, f"${mt_expr}$", fontsize=font_size, color=color_hex, va="center", ha="left")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, transparent=True, pad_inches=0.04)
        plt.close(fig)
        buf.seek(0)
        eq_img = Image.open(buf).convert("RGBA")
        bb = eq_img.getbbox()
        if bb:
            eq_img = eq_img.crop((max(0, bb[0] - 4), max(0, bb[1] - 4), min(eq_img.size[0], bb[2] + 4), min(eq_img.size[1], bb[3] + 4)))
        rw, rh = eq_img.size
        scale = min(1.0, max_width / max(rw, 1), max_height / max(rh, 1))
        if scale < 1.0:
            eq_img = eq_img.resize((max(1, int(rw * scale)), max(1, int(rh * scale))), resample=Image.LANCZOS)
        return eq_img
    except Exception:
        plt.close("all")
        clean = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", eq)
        clean = clean.replace(r"\partial", "∂").replace(r"\implies", "⇒").replace(r"\Rightarrow", "⇒")
        clean = clean.replace(r"\rightarrow", "→").replace(r"\,", " ").replace(r"\left", "").replace(r"\right", "")
        clean = re.sub(r"\\([A-Za-z]+)", r"\1", clean)
        font = _load_font(font_size + 4, kind="math")
        rgba = tuple(int(color_hex.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)) + (255,)
        img = Image.new("RGBA", (max(40, int(font.getlength(clean)) + 16), font_size + 24), (0, 0, 0, 0))
        ImageDraw.Draw(img).text((4, 3), clean, font=font, fill=rgba)
        bb = img.getbbox()
        return img.crop(bb) if bb else img


# ---------------------------------------------------------------------------
# Chalk Arrow & Dashed-Line Drawing Primitives
# ---------------------------------------------------------------------------

def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: Tuple[int, int, int, int],
    width: int = 3,
    head_len: float = 11.0,
) -> None:
    draw.line([p1, p2], fill=color, width=width)
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    spread = math.radians(28)
    left = (p2[0] - head_len * math.cos(ang - spread), p2[1] - head_len * math.sin(ang - spread))
    right = (p2[0] - head_len * math.cos(ang + spread), p2[1] - head_len * math.sin(ang + spread))
    draw.polygon([p2, left, right], fill=color)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[float, float],
    p2: Tuple[float, int],
    color: Tuple[int, int, int, int],
    width: int = 2,
    dash: float = 7.0,
    gap: float = 5.0,
) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(p1[0] + ux * pos, p1[1] + uy * pos), (p1[0] + ux * end, p1[1] + uy * end)],
            fill=color,
            width=width,
        )
        pos += dash + gap


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[float, float, float, float],
    color: Tuple[int, int, int, int],
    width: int = 2,
) -> None:
    x1, y1, x2, y2 = rect
    _draw_dashed_line(draw, (x1, y1), (x2, y1), color, width)
    _draw_dashed_line(draw, (x2, y1), (x2, y2), color, width)
    _draw_dashed_line(draw, (x2, y2), (x1, y2), color, width)
    _draw_dashed_line(draw, (x1, y2), (x1, y1), color, width)


def _draw_chalk_underline(
    draw: ImageDraw.ImageDraw,
    x1: float,
    x2: float,
    y: float,
    color: Tuple[int, int, int, int],
    width: int = 3,
    soft: bool = False,
) -> None:
    c = _dim_rgba(color, 0.45) if soft else color
    draw.line([(x1, y), (x2, y)], fill=c, width=width)
    if not soft and (x2 - x1) > 40:
        # tiny subtle second chalk pass
        draw.line([(x1 + 6, y + 2), (x2 - 18, y + 2)], fill=(c[0], c[1], c[2], 70), width=1)


# ---------------------------------------------------------------------------
# Vector Diagram Renderers (Progressive Stage 1 -> 2 -> 3 -> 4+)
# ---------------------------------------------------------------------------

def _draw_sequence_bar(
    draw: ImageDraw.ImageDraw,
    diag: DiagramBlock,
    x: int,
    y: int,
    w: int,
    h: int,
    stage: int,
) -> None:
    """
    Horizontal labeled biological/CS bar with splicing cut-out loop arrows & joined result bar.
    Stage 1: core segments (Exons / Introns).
    Stage 2: reveals end modification segments (5' Cap / Poly-A tail).
    Stage 3: draws red dashed splicing cut-out loops popping below cutout segments.
    Stage 4+: draws downward arrow + compact joined mature bar below.
    """
    segs = list(diag.segments)
    if not segs:
        return
    lbl_font = _load_font(15, kind="bold")
    sub_font = _load_font(12, kind="mono")
    title_font = _load_font(15, kind="mono_bold")

    cur_y = y
    if diag.title:
        draw.text((x, cur_y), diag.title, font=title_font, fill=COLOR_CYAN)
        cur_y += 24

    bar_h = 46
    bar_y = cur_y + 6
    n = len(segs)
    gap = 6
    total_gap = gap * max(0, n - 1)
    # Give slightly wider slots to longer labels; generous margin for 5' / 3' polarity labels
    weights = [max(1.0, min(2.0, len(s.label) / 6.0)) for s in segs]
    total_wt = sum(weights)
    avail_w = w - total_gap - 88
    sx = x + 44

    # Polarity labels 5' -> 3' when pre-mRNA/DNA bar
    has_prime = any(("5" in s.label and ("'" in s.label or "′" in s.label)) or "cap" in s.label.lower() for s in segs)
    if has_prime:
        pfont = _load_font(15, kind="mono_bold")
        draw.text((x + 6, bar_y + 13), "5′", font=pfont, fill=COLOR_AMBER)
        draw.text((x + w - 30, bar_y + 13), "3′", font=pfont, fill=COLOR_AMBER)

    # Backbone chalk line across bar
    draw.line([(sx - 6, bar_y + bar_h / 2), (sx + avail_w + total_gap + 6, bar_y + bar_h / 2)], fill=(70, 90, 114, 180), width=3)

    seg_rects: List[Tuple[DiagramSegment, Tuple[float, float, float, float]]] = []
    cx = float(sx)
    for seg, wt in zip(segs, weights):
        sw = avail_w * (wt / total_wt)
        rect = (cx, bar_y, cx + sw, bar_y + bar_h)
        seg_rects.append((seg, rect))
        cx += sw + gap

        visible = (not seg.is_end_mod) or (stage >= 2)
        if not visible:
            # Show faint placeholder dash where end cap/tail will be added
            _draw_dashed_rect(draw, (rect[0] + 2, rect[1] + 4, rect[2] - 2, rect[3] - 4), (70, 86, 108, 120), width=1)
            continue

        base_col = COLOR_RED if seg.is_cutout else COLOR_MAP.get(seg.color, COLOR_CYAN)
        fill_col = _tint_fill(base_col, 48 if not seg.is_cutout else 32)
        if seg.is_cutout and stage >= 3:
            _draw_dashed_rect(draw, rect, COLOR_RED, width=2)
            draw.rectangle([rect[0] + 2, rect[1] + 2, rect[2] - 2, rect[3] - 2], fill=_tint_fill(COLOR_RED, 22))
        else:
            draw.rounded_rectangle(rect, radius=6, fill=fill_col, outline=base_col, width=2)

        tw = lbl_font.getlength(seg.label)
        fnt = lbl_font if tw <= sw - 8 else _load_font(12, kind="bold")
        tw = fnt.getlength(seg.label)
        draw.text((rect[0] + (sw - tw) / 2, rect[1] + (bar_h - 18) / 2), seg.label, font=fnt, fill=CHALK_WHITE if not (seg.is_cutout and stage >= 3) else COLOR_RED)

        if seg.sublabel:
            stw = sub_font.getlength(seg.sublabel)
            draw.text((rect[0] + (sw - stw) / 2, rect[3] + 4), seg.sublabel, font=sub_font, fill=_dim_rgba(base_col, 0.85))

    # Stage 3+: red dashed splicing cut-out loop arrows dropping below introns
    cut_y = bar_y + bar_h + 26
    cutouts = [(s, r) for s, r in seg_rects if s.is_cutout]
    if cutouts and stage >= 3:
        for s, r in cutouts:
            mx = (r[0] + r[2]) / 2
            _draw_dashed_line(draw, (mx, r[3] + 18), (mx, cut_y + 18), COLOR_RED, width=2)
            _draw_arrow(draw, (mx, cut_y + 12), (mx, cut_y + 24), COLOR_RED, width=2, head_len=8)
            # Subtle strike-through X on removed segment
            draw.line([(r[0] + 8, r[1] + 8), (r[2] - 8, r[3] - 8)], fill=(248, 113, 113, 130), width=2)
        note = diag.cutout_note or "Removed by spliceosome"
        ntw = sub_font.getlength(note)
        mid_cut = sum((r[0] + r[2]) / 2 for _, r in cutouts) / len(cutouts)
        nx = max(x + 10, min(x + w - ntw - 10, mid_cut - ntw / 2))
        draw.text((nx, cut_y + 26), note, font=sub_font, fill=COLOR_RED)

    # Stage 4+: downward green arrow + compact joined Mature bar
    if stage >= 4 and h >= 210:
        kept = [s for s in segs if not s.is_cutout]
        if kept:
            res_y = bar_y + bar_h + 88
            mid_x = x + w / 2
            _draw_arrow(draw, (mid_x, bar_y + bar_h + 44), (mid_x, res_y - 6), COLOR_GREEN, width=3, head_len=10)
            if diag.result_label:
                draw.text((x + 30, res_y - 22), diag.result_label, font=title_font, fill=COLOR_GREEN)
            kg = 5
            kw_total = sum(max(1.0, min(2.0, len(s.label) / 6.0)) for s in kept)
            joined_w = min(w - 140, max(360, len(kept) * 145))
            jx = x + (w - joined_w) / 2
            jh = 40
            for ks in kept:
                ksw = (joined_w - kg * (len(kept) - 1)) * (max(1.0, min(2.0, len(ks.label) / 6.0)) / kw_total)
                kc = COLOR_CYAN if ks.is_end_mod and "cap" in ks.label.lower() else COLOR_AMBER if ks.is_end_mod else COLOR_GREEN
                draw.rounded_rectangle([jx, res_y, jx + ksw, res_y + jh], radius=6, fill=_tint_fill(kc, 52), outline=kc, width=2)
                ktw = lbl_font.getlength(ks.label)
                kf = lbl_font if ktw <= ksw - 8 else _load_font(12, kind="bold")
                ktw = kf.getlength(ks.label)
                draw.text((jx + (ksw - ktw) / 2, res_y + (jh - 16) / 2), ks.label, font=kf, fill=CHALK_WHITE)
                jx += ksw + kg


def _draw_flowchart(
    draw: ImageDraw.ImageDraw,
    diag: DiagramBlock,
    x: int,
    y: int,
    w: int,
    h: int,
    stage: int,
) -> int:
    nodes = list(diag.nodes)
    if not nodes:
        return y
    title_font = _load_font(15, kind="mono_bold")
    cur_y = y
    if diag.title:
        draw.text((x, cur_y), diag.title, font=title_font, fill=COLOR_CYAN)
        cur_y += 26

    n = len(nodes)
    visible_n = n if stage >= n else max(1, min(n, stage + (1 if n >= 4 and stage >= 1 else 0)))
    lbl_font = _load_font(16, kind="bold")
    sub_font = _load_font(12, kind="mono")
    edge_font = _load_font(12, kind="mono_bold")

    if diag.direction == "vertical" or n > 5:
        avail_h = max(90, h - (cur_y - y) - 8)
        row_gap = max(10, min(16, int(avail_h * 0.055)))
        row_h = max(26, min(46, (avail_h - (n - 1) * row_gap) // n))
        # Clamp strictly inside [cur_y, y + h - 4] so nodes NEVER overlap DEF / STEP 1 below!
        if n * row_h + (n - 1) * row_gap > avail_h:
            row_gap = 8
            row_h = max(22, (avail_h - (n - 1) * row_gap) // n)
        box_w = min(640, w - 160)
        bx = x + (w - box_w) // 2
        v_font = _load_font(14 if row_h >= 34 else 12, kind="bold")
        centers = []
        used_bottom = cur_y
        for i, nd in enumerate(nodes):
            by = cur_y + i * (row_h + row_gap)
            by2 = min(y + h - 4, by + row_h)
            centers.append((bx + box_w / 2, by, by2, bx, bx + box_w))
            if i >= visible_n:
                continue
            used_bottom = max(used_bottom, by2)
            col = COLOR_MAP.get(nd.color, COLOR_CYAN)
            draw.rounded_rectangle([bx, by, bx + box_w, by2], radius=8, fill=_tint_fill(col, 38), outline=col, width=2)
            txt = nd.label + (f" ({nd.sublabel})" if nd.sublabel else "")
            use_f = v_font
            lines = _wrap_plain(txt, use_f, int(box_w - 24))
            if len(lines) > 2:
                use_f = _load_font(11, kind="bold")
                lines = _wrap_plain(txt, use_f, int(box_w - 20))[:2]
            step = max(12, int(use_f.size * 1.18))
            actual_h = by2 - by
            ty = by + max(2, (actual_h - len(lines) * step) / 2)
            for ln in lines:
                tw = use_f.getlength(ln)
                draw.text((bx + (box_w - tw) / 2, ty), ln, font=use_f, fill=CHALK_WHITE)
                ty += step

        edges = list(diag.edges) or [
            DiagramEdge(from_idx=i, to_idx=i + 1, label="", color="amber") for i in range(n - 1)
        ]
        skip_lane = 0
        for ed in edges:
            if ed.from_idx < visible_n and ed.to_idx < visible_n and max(ed.from_idx, ed.to_idx) < len(centers):
                c1 = centers[ed.from_idx]
                c2 = centers[ed.to_idx]
                ec = COLOR_MAP.get(ed.color, COLOR_AMBER)
                if ed.to_idx == ed.from_idx + 1:
                    # Direct adjacent downward connector cleanly between box borders
                    _draw_arrow(draw, (c1[0], c1[2] + 1), (c2[0], c2[1] - 1), ec, width=2, head_len=7)
                    if ed.label:
                        el_f = _load_font(11, kind="mono_bold")
                        draw.text((c1[0] + 14, (c1[2] + c2[1]) / 2 - 7), ed.label, font=el_f, fill=ec)
                else:
                    # Non-adjacent / loopback connector: route cleanly AROUND right border (never through text!)
                    lane_x = min(x + w - 18, c1[4] + 28 + skip_lane * 22)
                    skip_lane += 1
                    mid1_y = (c1[1] + c1[2]) / 2
                    mid2_y = (c2[1] + c2[2]) / 2
                    draw.line([(c1[4] + 2, mid1_y), (lane_x, mid1_y)], fill=ec, width=2)
                    draw.line([(lane_x, mid1_y), (lane_x, mid2_y)], fill=ec, width=2)
                    _draw_arrow(draw, (lane_x, mid2_y), (c2[4] + 2, mid2_y), ec, width=2, head_len=7)
                    if ed.label:
                        el_f = _load_font(10, kind="mono_bold")
                        draw.text((lane_x + 6, (mid1_y + mid2_y) / 2 - 6), ed.label, font=el_f, fill=ec)
        return int(used_bottom)

    # Horizontal flowchart (2 to 5 nodes) — auto-fit safely with clean word-wrapping & zero truncation
    gap = max(24, min(56, int(w * 0.042))) if n > 1 else 0
    box_w = max(120.0, (w - gap * (n - 1)) / n)
    if n * box_w + (n - 1) * gap > w:
        box_w = (w - (n - 1) * gap) / n

    chosen_font = _load_font(15, kind="bold")
    node_wrapped: List[List[str]] = []
    node_sub_wrapped: List[List[str]] = []
    for fsize in (15, 14, 13, 12, 11):
        cand_f = _load_font(fsize, kind="bold")
        sub_f = _load_font(max(10, fsize - 3), kind="mono")
        cand_lines = [_wrap_plain(nd.label, cand_f, int(max(64, box_w - 18))) for nd in nodes]
        cand_subs = [(_wrap_plain(nd.sublabel, sub_f, int(max(64, box_w - 16)))[:2] if nd.sublabel else []) for nd in nodes]
        max_total_h = max(
            (len(ll) * int(fsize * 1.24) + (len(sl) * int(sub_f.size * 1.2) + 4 if sl else 0) + 18)
            for ll, sl in zip(cand_lines, cand_subs)
        )
        chosen_font = cand_f
        sub_font = sub_f
        node_wrapped = cand_lines
        node_sub_wrapped = cand_subs
        if max_total_h <= 104:
            break

    max_needed_h = max(
        (len(ll) * int(chosen_font.size * 1.24) + (len(sl) * int(sub_font.size * 1.2) + 4 if sl else 0) + 20)
        for ll, sl in zip(node_wrapped, node_sub_wrapped)
    )
    box_h = min(max(76, max_needed_h), max(76, h - (cur_y - y) - 24))
    by = cur_y + max(18, (h - (cur_y - y) - box_h) // 2)
    rects = []
    for i, nd in enumerate(nodes):
        bx = x + i * (box_w + gap)
        bx2 = min(float(x + w), bx + box_w)
        rects.append((bx, by, bx2, by + box_h))
        if i >= visible_n:
            _draw_dashed_rect(draw, (bx, by, bx2, by + box_h), (64, 80, 102, 110), width=1)
            continue
        col = COLOR_MAP.get(nd.color, COLOR_CYAN)
        draw.rounded_rectangle([bx, by, bx2, by + box_h], radius=10, fill=_tint_fill(col, 42), outline=col, width=2)
        actual_w = bx2 - bx
        lines = node_wrapped[i]
        sub_lines = node_sub_wrapped[i]
        line_step = int(chosen_font.size * 1.24)
        sub_step = int(sub_font.size * 1.2)
        block_h = len(lines) * line_step + (len(sub_lines) * sub_step + 4 if sub_lines else 0)
        ty = by + max(6, (box_h - block_h) / 2)
        for ln in lines:
            tw = chosen_font.getlength(ln)
            draw.text((bx + (actual_w - tw) / 2, ty), ln, font=chosen_font, fill=CHALK_WHITE)
            ty += line_step
        if sub_lines:
            ty += 3
            for sln in sub_lines:
                stw = sub_font.getlength(sln)
                draw.text((bx + (actual_w - stw) / 2, ty), sln, font=sub_font, fill=_dim_rgba(col, 0.9))
                ty += sub_step

    # Edges (auto-link sequentially if LLM omitted edges; route skips cleanly ABOVE boxes!)
    edges = list(diag.edges) or [
        DiagramEdge(from_idx=i, to_idx=i + 1, label="", color="amber") for i in range(n - 1)
    ]
    h_skip_lane = 0
    for ed in edges:
        if ed.from_idx < visible_n and ed.to_idx < visible_n and max(ed.from_idx, ed.to_idx) < len(rects):
            r1, r2 = rects[ed.from_idx], rects[ed.to_idx]
            ec = COLOR_MAP.get(ed.color, COLOR_AMBER)
            if ed.to_idx == ed.from_idx + 1:
                mid_y = (r1[1] + r1[3]) / 2
                _draw_arrow(draw, (r1[2] + 3, mid_y), (r2[0] - 3, mid_y), ec, width=3, head_len=9)
                if ed.label:
                    el_lines = _wrap_plain(ed.label, edge_font, gap + 24)[:2]
                    ely = r1[1] - 18 - (len(el_lines) - 1) * 14
                    mx = (r1[2] + r2[0]) / 2
                    for ln in el_lines:
                        lw = edge_font.getlength(ln)
                        draw.text((mx - lw / 2, ely), ln, font=edge_font, fill=ec)
                        ely += 14
            else:
                # Non-adjacent / loopback edge: route cleanly ABOVE box borders
                lane_y = max(cur_y + 2, r1[1] - 18 - h_skip_lane * 16)
                h_skip_lane += 1
                mx1 = (r1[0] + r1[2]) / 2
                mx2 = (r2[0] + r2[2]) / 2
                draw.line([(mx1, r1[1] - 2), (mx1, lane_y)], fill=ec, width=2)
                draw.line([(mx1, lane_y), (mx2, lane_y)], fill=ec, width=2)
                _draw_arrow(draw, (mx2, lane_y), (mx2, r2[1] - 2), ec, width=2, head_len=8)
                if ed.label:
                    lw = edge_font.getlength(ed.label)
                    draw.text(((mx1 + mx2 - lw) / 2, lane_y - 14), ed.label, font=edge_font, fill=ec)
    return int(by + box_h)


def _measure_comparison_tchart(
    diag: DiagramBlock,
    w: int,
    max_h: Optional[int] = None,
) -> Dict:
    """Measure exact wrapped height of a comparison T-chart and auto-shrink font/padding to fit max_h."""
    rows = list(diag.rows)
    col_w = max(120, w // 2 - 28)
    title_h = 26 if diag.title else 0

    best = None
    for row_size, hdr_size, pad_y in ((18, 20, 10), (16, 18, 8), (14, 16, 6), (13, 15, 4)):
        hdr_font = _load_font(hdr_size, kind="bold")
        row_font = _load_font(row_size, kind="regular")
        line_h = int(row_size * 1.28)
        hdr_block = hdr_size + 12
        wrapped_rows = []
        total_rows_h = 0
        for r in rows:
            l_lines = _wrap_plain(r.left, row_font, col_w)
            r_lines = _wrap_plain(r.right, row_font, col_w)
            rh = max(len(l_lines), len(r_lines), 1) * line_h + pad_y
            wrapped_rows.append((l_lines, r_lines, rh))
            total_rows_h += rh
        total_h = title_h + hdr_block + 10 + total_rows_h + 6
        best = {
            "hdr_font": hdr_font,
            "row_font": row_font,
            "line_h": line_h,
            "pad_y": pad_y,
            "title_h": title_h,
            "hdr_block": hdr_block,
            "wrapped_rows": wrapped_rows,
            "total_h": total_h,
        }
        if max_h is None or total_h <= max_h:
            break
    return best


def _draw_comparison_tchart(
    draw: ImageDraw.ImageDraw,
    diag: DiagramBlock,
    x: int,
    y: int,
    w: int,
    h: int,
    stage: int,
) -> int:
    """Frameless 2-column chalk T-chart with dynamic height fitting (ZERO overlap below y + h!)."""
    rows = list(diag.rows)
    if not rows:
        return y
    layout = _measure_comparison_tchart(diag, w, max_h=h)
    title_font = _load_font(15, kind="mono_bold")
    hdr_font = layout["hdr_font"]
    row_font = layout["row_font"]
    line_h = layout["line_h"]

    cur_y = y
    if diag.title:
        draw.text((x, cur_y), diag.title, font=title_font, fill=COLOR_CYAN)
        cur_y += layout["title_h"]

    mid_x = x + w // 2
    lt = diag.left_title or "Column A"
    rt = diag.right_title or "Column B"
    draw.text((x + 12, cur_y), lt, font=hdr_font, fill=COLOR_CYAN)
    draw.text((mid_x + 22, cur_y), rt, font=hdr_font, fill=COLOR_AMBER)
    hdr_line_y = cur_y + layout["hdr_block"]
    draw.line([(x, hdr_line_y), (x + w, hdr_line_y)], fill=(86, 108, 134, 220), width=2)

    visible_rows = len(rows) if stage >= len(rows) else max(1, stage)
    ry = hdr_line_y + 10
    bottom_limit = y + h - 4
    for idx in range(visible_rows):
        l_lines, r_lines, rh = layout["wrapped_rows"][idx]
        if idx > 0 and (ry + rh) > bottom_limit:
            overflow = visible_rows - idx
            note_f = _load_font(12, kind="mono_bold")
            draw.text((x + 12, min(ry, bottom_limit - 14)), f"(+{overflow} more rows on next board)", font=note_f, fill=COLOR_AMBER)
            ry = min(bottom_limit, ry + 16)
            break
        is_latest = idx == visible_rows - 1
        col_l = CHALK_WHITE if is_latest else CHALK_DIM
        col_r = CHALK_WHITE if is_latest else CHALK_DIM
        for i, ll in enumerate(l_lines):
            draw.text((x + 12, ry + i * line_h), ll, font=row_font, fill=col_l)
        for i, rl in enumerate(r_lines):
            draw.text((mid_x + 22, ry + i * line_h), rl, font=row_font, fill=col_r)
        ry += rh
        if idx < visible_rows - 1 and (ry + 4) <= bottom_limit:
            draw.line([(x + 8, ry - max(2, layout["pad_y"] // 2)), (x + w - 8, ry - max(2, layout["pad_y"] // 2))], fill=(38, 52, 70, 120), width=1)

    draw.line([(mid_x, cur_y), (mid_x, min(bottom_limit, max(hdr_line_y + 20, ry)))], fill=(86, 108, 134, 220), width=2)
    return min(bottom_limit, ry)


def _draw_number_line(
    draw: ImageDraw.ImageDraw,
    diag: DiagramBlock,
    x: int,
    y: int,
    w: int,
    h: int,
    stage: int,
) -> None:
    title_font = _load_font(15, kind="mono_bold")
    tick_font = _load_font(15, kind="mono_bold")
    cur_y = y
    if diag.title:
        draw.text((x, cur_y), diag.title, font=title_font, fill=COLOR_CYAN)
        cur_y += 28
    ay = cur_y + 44
    _draw_arrow(draw, (x + 24, ay), (x + w - 24, ay), CHALK_WHITE, width=3, head_len=12)
    labels = diag.tick_labels or [str(int(diag.axis_min)), str(int((diag.axis_min + diag.axis_max) / 2)), str(int(diag.axis_max))]
    n = len(labels)
    vis = n if stage >= 3 else max(2, min(n, stage + 1))
    span = w - 120
    for i, lbl in enumerate(labels[:vis]):
        tx = x + 60 + (span * i / max(n - 1, 1))
        draw.line([(tx, ay - 9), (tx, ay + 9)], fill=CHALK_WHITE, width=2)
        tw = tick_font.getlength(lbl)
        is_hi = lbl in (diag.highlight_points or [])
        if is_hi:
            draw.ellipse([tx - 7, ay - 7, tx + 7, ay + 7], fill=COLOR_CYAN)
        draw.text((tx - tw / 2, ay + 16), lbl, font=tick_font, fill=COLOR_CYAN if is_hi else CHALK_DIM)


def _draw_graph(
    overlay: Image.Image,
    diag: DiagramBlock,
    x: int,
    y: int,
    w: int,
    h: int,
    stage: int,
) -> None:
    pts = [p for p in (diag.points or []) if len(p) >= 2]
    if len(pts) < 2:
        return
    vis_n = len(pts) if stage >= 3 else max(2, int(len(pts) * (0.5 if stage == 1 else 0.8)))
    sub = pts[:vis_n]
    xs, ys = [p[0] for p in sub], [p[1] for p in sub]
    fig = plt.figure(figsize=(max(4, w / 120), max(2.2, h / 120)), dpi=140)
    fig.patch.set_alpha(0.0)
    ax = fig.add_subplot(111)
    ax.set_facecolor("none")
    ax.plot(xs, ys, color="#22D3EE", linewidth=2.6, marker="o", markersize=5, label=diag.curve_label or None)
    ax.set_xlabel(diag.x_label or "x", color="#CBD5E1", fontsize=11)
    ax.set_ylabel(diag.y_label or "y", color="#CBD5E1", fontsize=11)
    if diag.title:
        ax.set_title(diag.title, color="#ECF2F8", fontsize=12, pad=8)
    ax.tick_params(colors="#94A3B8", labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#64748B")
    ax.grid(True, linestyle="--", alpha=0.18, color="#94A3B8")
    if diag.curve_label:
        ax.legend(frameon=False, labelcolor="#22D3EE", fontsize=10)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, transparent=True, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    g_img = Image.open(buf).convert("RGBA")
    rw, rh = g_img.size
    sc = min(1.0, w / max(rw, 1), h / max(rh, 1))
    if sc < 1.0:
        g_img = g_img.resize((max(1, int(rw * sc)), max(1, int(rh * sc))), resample=Image.LANCZOS)
    overlay.alpha_composite(g_img, (x + (w - g_img.size[0]) // 2, y + max(0, (h - g_img.size[1]) // 2)))


def _draw_matrix(
    draw: ImageDraw.ImageDraw,
    diag: DiagramBlock,
    x: int,
    y: int,
    w: int,
    h: int,
    stage: int,
) -> None:
    rows = diag.matrix_rows or []
    if not rows:
        return
    font = _load_font(22, kind="math")
    title_font = _load_font(15, kind="mono_bold")
    cur_y = y
    if diag.title:
        draw.text((x, cur_y), diag.title, font=title_font, fill=COLOR_CYAN)
        cur_y += 28
    nr = len(rows)
    nc = max(len(r) for r in rows)
    cw, ch = 76, 40
    mw, mh = nc * cw, nr * ch
    mx, my = x + (w - mw) // 2, cur_y + 12
    # Tall chalk square brackets
    for bx, sgn in ((mx - 12, 1), (mx + mw + 12, -1)):
        draw.line([(bx, my), (bx, my + mh)], fill=CHALK_WHITE, width=3)
        draw.line([(bx, my), (bx + 10 * sgn, my)], fill=CHALK_WHITE, width=3)
        draw.line([(bx, my + mh), (bx + 10 * sgn, my + mh)], fill=CHALK_WHITE, width=3)
    vis_r = nr if stage >= nr else max(1, stage)
    for ri, r in enumerate(rows[:vis_r]):
        for ci, val in enumerate(r):
            tw = font.getlength(val)
            draw.text((mx + ci * cw + (cw - tw) / 2, my + ri * ch + 6), val, font=font, fill=COLOR_CYAN if ri == vis_r - 1 else CHALK_WHITE)


def _diagram_has_data(diag: Optional[DiagramBlock]) -> bool:
    """Return True only when the diagram actually contains drawable primitives."""
    if not diag:
        return False
    dt = diag.diagram_type
    if dt == "sequence_bar":
        return bool(diag.segments)
    if dt == "flowchart":
        return bool(diag.nodes)
    if dt == "comparison":
        return bool(diag.rows)
    if dt == "number_line":
        return True
    if dt == "graph":
        return len([p for p in (diag.points or []) if len(p) >= 2]) >= 2
    if dt == "matrix":
        return bool(diag.matrix_rows)
    return False


def _draw_diagram(
    overlay: Image.Image,
    draw: ImageDraw.ImageDraw,
    diag: DiagramBlock,
    x: int,
    y: int,
    w: int,
    h: int,
    stage: int,
) -> int:
    if stage <= 0 or not _diagram_has_data(diag):
        return y
    dt = diag.diagram_type
    if dt == "sequence_bar":
        _draw_sequence_bar(draw, diag, x, y, w, h, stage)
    elif dt == "flowchart":
        return _draw_flowchart(draw, diag, x, y, w, h, stage)
    elif dt == "comparison":
        return _draw_comparison_tchart(draw, diag, x, y, w, h, stage)
    elif dt == "number_line":
        _draw_number_line(draw, diag, x, y, w, h, stage)
    elif dt == "graph":
        _draw_graph(overlay, diag, x, y, w, h, stage)
    elif dt == "matrix":
        _draw_matrix(draw, diag, x, y, w, h, stage)
    return y + h


# ---------------------------------------------------------------------------
# Progressive Blackboard Beat Renderer (Frameless Chalk Lines + Pulse)
# ---------------------------------------------------------------------------

def _effective_diagram_stage(board: BoardScreen, beat_idx: int) -> int:
    """Compute progressive reveal stage across beats; ALWAYS reveal 100% by the final beat."""
    if not board.diagram:
        return 0
    diag = board.diagram
    full_stage = 4
    if diag.diagram_type == "flowchart" and diag.nodes:
        full_stage = max(4, len(diag.nodes))
    elif diag.diagram_type == "comparison" and diag.rows:
        full_stage = max(4, len(diag.rows))
    elif diag.diagram_type == "matrix" and diag.matrix_rows:
        full_stage = max(4, len(diag.matrix_rows))

    # On the final beat of a board, ALWAYS show the complete diagram (never drop the last node!)
    if beat_idx >= max(0, len(board.beats) - 1):
        return full_stage

    max_stage = 0
    for bt in board.beats[: beat_idx + 1]:
        if bt.diagram_stage and bt.diagram_stage > max_stage:
            max_stage = bt.diagram_stage
        elif max_stage == 0 and bt.kind == "diagram_step":
            max_stage = 1
        elif bt.kind == "diagram_step":
            max_stage += 1
    if max_stage == 0:
        n = max(1, len(board.beats))
        max_stage = max(1, min(full_stage, int(math.ceil((beat_idx + 1) * full_stage / n))))
    return max_stage


def _draw_vector_beat_marker(
    draw: ImageDraw.ImageDraw,
    kind: str,
    x: float,
    y: float,
    color: Tuple[int, int, int, int],
) -> None:
    """Draw crisp geometric marker icons (ZERO Unicode tofu box risk!)."""
    if kind == "result":
        # Crisp vector checkmark
        draw.line([(x, y + 6), (x + 4, y + 10), (x + 11, y + 2)], fill=color, width=2)
    elif kind == "trap":
        # Crisp vector warning triangle + stem
        draw.polygon([(x + 6, y), (x, y + 12), (x + 12, y + 12)], outline=color, fill=_tint_fill(color, 36))
        draw.line([(x + 6, y + 4), (x + 6, y + 8)], fill=color, width=2)
        draw.point((x + 6, y + 10), fill=color)
    elif kind == "arrow_note":
        # Crisp vector L-arrow
        draw.line([(x, y + 2), (x, y + 8), (x + 9, y + 8)], fill=color, width=2)
        draw.polygon([(x + 12, y + 8), (x + 7, y + 5), (x + 7, y + 11)], fill=color)


def _beat_accent(bt: BoardBeat) -> Tuple[int, int, int, int]:
    if bt.kind == "result":
        return COLOR_GREEN
    if bt.kind == "trap":
        return COLOR_RED
    if bt.kind == "question":
        return COLOR_AMBER
    return COLOR_MAP.get(bt.accent, CHALK_WHITE)


def _measure_beat_block(
    bt: BoardBeat,
    max_w: int,
    compact: bool = False,
):
    accent = _beat_accent(bt)
    font_size = 18 if compact else 21
    indent = 38 if bt.kind == "arrow_note" else 16
    clean_tag = re.sub(r"[^A-Z0-9\s\-+/'&:.]", "", (bt.tag or "").upper()).strip()
    tag_font = _load_font(12, kind="mono_bold")
    tag_w = int(tag_font.getlength(clean_tag) + 14) if clean_tag else 0

    body_font = _load_font(font_size, kind="semibold" if bt.kind in ("result", "question") else "regular")
    sub_font = _load_font(15 if compact else 17, kind="regular")
    has_marker = bt.kind in ("arrow_note", "result", "trap")
    marker_w = 20 if has_marker else 0
    # ZERO Unicode symbols prefixed to text — geometric vector markers only!
    text_str = (bt.text or "").strip()
    text_avail = max(240, max_w - indent - (tag_w + 14 if tag_w else 0) - marker_w)

    eq_img = _render_equation_rgba(
        equation=bt.equation,
        color_hex=HEX_MAP.get(bt.accent if bt.accent != "white" else ("green" if bt.kind == "result" else "white"), "#ECF2F8"),
        font_size=18 if compact else 21,
        max_width=text_avail,
        max_height=42 if compact else 54,
    )
    line_h = int(font_size * 1.34)
    plain_for_measure = re.sub(r"(\*\*|\[\[|\]\]|\{\{|\}\}|!!)", "", text_str)
    n_lines = len(_wrap_plain(plain_for_measure, body_font, text_avail)) if plain_for_measure else 0

    # Measure concise answer-checkpoint sub-bullets (2M/4M/12M & summary boards)
    sub_points = [sp.strip() for sp in (getattr(bt, "sub_points", None) or []) if sp and sp.strip()][:4]
    sub_line_h = int((15 if compact else 17) * 1.30)
    sub_avail = max(220, max_w - indent - 28)
    sub_h = 0
    for sp in sub_points:
        sp_plain = re.sub(r"(\*\*|\[\[|\]\]|\{\{|\}\}|!!)", "", sp)
        sub_h += len(_wrap_plain(sp_plain, sub_font, sub_avail)) * sub_line_h + 3

    h = n_lines * line_h
    if eq_img is not None:
        h += (6 if n_lines else 0) + eq_img.size[1]
    if sub_h:
        h += (6 if (n_lines or eq_img is not None) else 0) + sub_h
    h = max(24, h + (6 if not compact else 4))
    return {
        "bt": bt,
        "clean_tag": clean_tag,
        "accent": accent,
        "indent": indent,
        "has_marker": has_marker,
        "marker_w": marker_w,
        "tag_w": tag_w,
        "tag_font": tag_font,
        "body_font": body_font,
        "sub_font": sub_font,
        "sub_points": sub_points,
        "sub_line_h": sub_line_h,
        "sub_avail": sub_avail,
        "line_h": line_h,
        "text_str": text_str,
        "text_avail": text_avail,
        "eq_img": eq_img,
        "h": h,
    }


def render_cheat_sheet_png(
    board: BoardScreen,
    out_png_path: Path,
    ep_num: int,
    total_episodes: int,
    board_idx: int,
    total_boards: int,
    global_beat_idx: int,
    total_beats: int,
    semester: str,
    subject_code: str,
    unit_tag: str,
) -> Path:
    """
    Clean screenshot-ready 1-Page Cheat Sheet final frame showing ONLY:
    (1) Core Definition / Formula, (2) Mini Visual Flow, (3) #1 Exam Trap.
    """
    out_png_path = Path(out_png_path)
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = _build_base_canvas()
    overlay = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    _draw_header(draw, ep_num, semester, subject_code, unit_tag, total_episodes=total_episodes)

    margin_x = 64
    content_w = VIDEO_WIDTH - margin_x * 2
    cs = board.cheat_sheet

    # Title
    y = 88
    tag_font = _load_font(13, kind="mono_bold")
    draw.text((margin_x, y), "1-PAGE CHEAT SHEET  |  SCREENSHOT FOR REVISION", font=tag_font, fill=COLOR_CYAN)
    y += 24
    title_font = _load_font(29, kind="bold")
    title_lines = _wrap_plain(fix_math_spelling(board.title), title_font, content_w)
    if len(title_lines) > 2:
        title_font = _load_font(23, kind="bold")
        title_lines = _wrap_plain(fix_math_spelling(board.title), title_font, content_w)
    t_step = int(title_font.size * 1.24)
    for tl in title_lines:
        draw.text((margin_x, y), tl, font=title_font, fill=CHALK_WHITE)
        y += t_step
    _draw_chalk_underline(draw, margin_x, margin_x + 420, y + 2, COLOR_CYAN, width=3)
    draw.line([(margin_x + 430, y + 3), (VIDEO_WIDTH - margin_x, y + 3)], fill=(38, 54, 74, 170), width=1)
    y += 28

    lbl_font = _load_font(14, kind="mono_bold")
    footer_limit = VIDEO_HEIGHT - 64

    # (1) Core Definition / Formula — auto-shrink font so NOTHING ever truncates mid-sentence!
    draw.text((margin_x, y), "1. CORE DEFINITION / FORMULA", font=lbl_font, fill=COLOR_CYAN)
    y += 24
    def_txt = fix_math_spelling((cs.core_definition if cs else board.title).strip())
    def_font = _load_font(22, kind="semibold")
    def_lines: List[str] = []
    for fsize in (22, 20, 18, 16, 14):
        cand_f = _load_font(fsize, kind="semibold")
        cand_l = _wrap_plain(def_txt, cand_f, content_w - 20)
        def_font, def_lines = cand_f, cand_l
        if len(cand_l) * int(fsize * 1.3) <= 105:
            break
    d_step = int(def_font.size * 1.30)
    for ln in def_lines:
        draw.text((margin_x + 14, y), ln, font=def_font, fill=CHALK_WHITE)
        y += d_step
    if cs and cs.core_formula.strip():
        eq_img = _render_equation_rgba(cs.core_formula.strip(), HEX_MAP["green"], 22, content_w - 40, 56)
        if eq_img is not None:
            y += 8
            overlay.alpha_composite(eq_img, (margin_x + 18, y))
            y += eq_img.size[1] + 4
    y += 24

    # (2) Mini Visual Flow — dynamic box height & font fit so zero step labels clip
    draw.text((margin_x, y), "2. MINI VISUAL FLOW", font=lbl_font, fill=COLOR_AMBER)
    y += 26
    steps = [s.strip() for s in ((cs.mini_flow if cs else []) or []) if s.strip()][:5]
    if not steps:
        steps = ["Concept", "Core Rule", "Example", "Exam Result"]
    n = len(steps)
    gap = max(22, min(48, int(content_w * 0.038))) if n > 1 else 0
    box_w = (content_w - gap * (n - 1)) / n
    palette = [COLOR_AMBER, COLOR_CYAN, COLOR_GREEN, COLOR_CYAN, COLOR_GREEN]
    max_box_h = max(68, footer_limit - y - 130)
    use_f = _load_font(15, kind="bold")
    step_wrapped: List[List[str]] = []
    for fsize in (15, 14, 13, 12, 11, 10, 9):
        cand_f = _load_font(fsize, kind="bold")
        cand_all = [_wrap_plain(st_lbl, cand_f, int(max(58, box_w - 14))) for st_lbl in steps]
        cand_step = int(fsize * 1.24)
        needed_h = max(len(x) for x in cand_all) * cand_step + 18
        use_f, step_wrapped = cand_f, cand_all
        if needed_h <= max_box_h:
            break
    lstep = max(11, int(use_f.size * 1.24))
    box_h = min(max_box_h, max(68, max(len(x) for x in step_wrapped) * lstep + 20))
    # Final safety cap so lines never cross past bottom border of the box
    max_lines_fit = max(1, (box_h - 10) // lstep)
    step_wrapped = [fl[:max_lines_fit] for fl in step_wrapped]
    for i, flines in enumerate(step_wrapped):
        bx = margin_x + i * (box_w + gap)
        bx2 = min(float(VIDEO_WIDTH - margin_x), bx + box_w)
        col = palette[i % len(palette)]
        draw.rounded_rectangle([bx, y, bx2, y + box_h], radius=10, fill=_tint_fill(col, 42), outline=col, width=2)
        actual_w = bx2 - bx
        ty = y + max(6, (box_h - len(flines) * lstep) / 2)
        for ln in flines:
            draw.text((bx + (actual_w - use_f.getlength(ln)) / 2, ty), ln, font=use_f, fill=CHALK_WHITE)
            ty += lstep
        if i < n - 1:
            _draw_arrow(draw, (bx2 + 3, y + box_h / 2), (bx2 + gap - 3, y + box_h / 2), COLOR_AMBER, width=3, head_len=9)
    y += box_h + 28

    # (3) #1 Exam Trap — auto-shrink font so FULL trap sentence displays cleanly!
    draw.text((margin_x, y), "3. #1 EXAM TRAP", font=lbl_font, fill=COLOR_RED)
    y += 26
    _draw_vector_beat_marker(draw, "trap", margin_x + 12, y + 6, COLOR_RED)
    trap_txt = fix_math_spelling((cs.top_exam_trap if cs else "Verify key definitions, labels, and contrast rules.").strip())
    rem_trap_h = max(40, footer_limit - y - 12)
    trap_font = _load_font(21, kind="semibold")
    trap_lines: List[str] = []
    for fsize in (21, 19, 17, 15, 13):
        cand_f = _load_font(fsize, kind="semibold")
        cand_l = _wrap_plain(trap_txt, cand_f, content_w - 48)
        trap_font, trap_lines = cand_f, cand_l
        if len(cand_l) * int(fsize * 1.28) <= rem_trap_h:
            break
    tr_step = int(trap_font.size * 1.28)
    for ln in trap_lines:
        if y + tr_step > footer_limit:
            break
        draw.text((margin_x + 36, y), ln, font=trap_font, fill=COLOR_RED)
        y += tr_step
    _draw_chalk_underline(draw, margin_x + 36, min(VIDEO_WIDTH - margin_x, margin_x + 480), min(footer_limit, y + 3), COLOR_RED, width=2)

    _draw_footer(draw, ep_num, board_idx, total_boards, global_beat_idx, total_beats, total_episodes=total_episodes)
    Image.alpha_composite(canvas, overlay).convert("RGB").save(str(out_png_path), format="PNG", optimize=True)
    return out_png_path


def render_board_beat_png(
    board: BoardScreen,
    beat_idx: int,
    out_png_path: Path,
    ep_num: int,
    board_idx: int,
    total_boards: int,
    global_beat_idx: int,
    total_beats: int,
    semester: str,
    subject_code: str,
    unit_tag: str,
    total_episodes: int = 7,
    pulse_soft: bool = False,
    board_complete: bool = False,
) -> Path:
    """
    Render one progressive blackboard state (beats 0..beat_idx revealed).
    - Spotlight dimming: active beat = 100% brightness + underline pulse; prior beats = ~50% opacity.
    - When board_complete=True: ALL beats brighten back to 100% opacity cleanly.
    """
    if getattr(board, "is_cheat_sheet", False) or getattr(board, "cheat_sheet", None):
        return render_cheat_sheet_png(
            board=board,
            out_png_path=out_png_path,
            ep_num=ep_num,
            total_episodes=total_episodes,
            board_idx=board_idx,
            total_boards=total_boards,
            global_beat_idx=global_beat_idx,
            total_beats=total_beats,
            semester=semester,
            subject_code=subject_code,
            unit_tag=unit_tag,
        )

    out_png_path = Path(out_png_path)
    out_png_path.parent.mkdir(parents=True, exist_ok=True)

    canvas = _build_base_canvas()
    overlay = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    _draw_header(draw, ep_num, semester, subject_code, unit_tag, total_episodes=total_episodes)

    margin_x = 58
    content_w = VIDEO_WIDTH - margin_x * 2

    # Board Header (drawn cleanly from Beat 1 — pure blackboard title + chalk underline)
    y = 88
    tag_font = _load_font(13, kind="mono_bold")
    sec_tag = (board.section_tag or f"BOARD {board_idx}").upper()
    draw.text((margin_x, y), sec_tag, font=tag_font, fill=COLOR_CYAN)
    y += 22

    title_font = _load_font(30, kind="bold")
    title_lines = _wrap_plain(fix_math_spelling(board.title), title_font, content_w)[:2]
    for tl in title_lines:
        draw.text((margin_x, y), tl, font=title_font, fill=CHALK_WHITE)
        y += 37
    # Hand-style chalk underline under title
    _draw_chalk_underline(draw, margin_x, margin_x + min(420, content_w * 0.48), y + 2, COLOR_CYAN, width=3)
    draw.line([(margin_x + min(420, content_w * 0.48) + 10, y + 3), (VIDEO_WIDTH - margin_x, y + 3)], fill=(38, 54, 74, 170), width=1)
    y += 18

    footer_top = VIDEO_HEIGHT - 56
    avail_total_h = footer_top - y

    # 1. Optional Real Vector Diagram (only reserve height when diagram has drawable data!)
    has_diag = _diagram_has_data(board.diagram)
    diag_stage = _effective_diagram_stage(board, beat_idx) if has_diag else 0
    diag_h = 0
    if has_diag and board.diagram and diag_stage > 0:
        if board.diagram.diagram_type == "sequence_bar":
            diag_h = 228 if diag_stage >= 4 else 166
        elif board.diagram.diagram_type == "comparison":
            # Measure actual wrapped table height so KEY / EX beats NEVER collide with table rows!
            t_max = max(140, int(avail_total_h * 0.62))
            measured_t = _measure_comparison_tchart(board.diagram, content_w, max_h=t_max)
            diag_h = min(t_max, measured_t["total_h"])
        elif board.diagram.diagram_type == "flowchart":
            diag_h = 195 if board.diagram.direction == "horizontal" else min(300, 70 + len(board.diagram.nodes) * 56)
        elif board.diagram.diagram_type == "graph":
            diag_h = 230
        elif board.diagram.diagram_type == "matrix":
            diag_h = min(220, 66 + len(board.diagram.matrix_rows) * 40)
        else:
            diag_h = 130
        if board.diagram.diagram_type != "comparison":
            diag_h = min(diag_h, max(130, int(avail_total_h * 0.56)))
        used_bottom = _draw_diagram(overlay, draw, board.diagram, margin_x, y, content_w, diag_h, diag_stage)
        y = max(y + diag_h, used_bottom) + 18

    # 2. Progressive Chalk Beats (beats 0..beat_idx ONLY — note-taking reveal!)
    visible_beats = list(board.beats[: beat_idx + 1])
    rem_h = max(60, footer_top - y)
    gap = 12

    measured = [_measure_beat_block(bt, content_w, compact=False) for bt in visible_beats]
    total_beats_h = sum(m["h"] for m in measured) + gap * max(0, len(measured) - 1)
    if total_beats_h > rem_h:
        gap = 8
        measured = [_measure_beat_block(bt, content_w, compact=True) for bt in visible_beats]
        total_beats_h = sum(m["h"] for m in measured) + gap * max(0, len(measured) - 1)

    # If still taller than remaining area, gently scroll oldest lines off cleanly? Better: tighten & drop earliest only if 7+ lines
    while total_beats_h > rem_h and len(measured) > 2:
        measured.pop(0)
        total_beats_h = sum(m["h"] for m in measured) + gap * max(0, len(measured) - 1)

    cur_y = y + (4 if has_diag else max(4, min(22, (rem_h - total_beats_h) // 6)))
    active_m = measured[-1] if measured else None

    for m in measured:
        bt: BoardBeat = m["bt"]
        is_active = (not board_complete) and (m is active_m)
        accent = m["accent"]
        # Spotlight dimming: 100% active (or 100% when board complete); ~50% on prior beats!
        dim = 1.0 if (board_complete or is_active) else 0.50
        eff_accent = accent if (board_complete or is_active) else _dim_rgba(accent, 0.50)
        base_text_col = CHALK_WHITE if ((board_complete or is_active) and bt.accent == "white" and bt.kind not in ("result", "trap")) else accent

        # Subtle pulsing left chalk bar on active beat ONLY (zero surrounding box!)
        line_x = margin_x + m["indent"]
        if is_active:
            bar_col = _dim_rgba(accent, 0.45) if pulse_soft else accent
            draw.rounded_rectangle([margin_x + 2, cur_y + 2, margin_x + 6, cur_y + m["h"] - 4], radius=2, fill=bar_col)
            if not pulse_soft:
                draw.ellipse([margin_x, cur_y + 9, margin_x + 8, cur_y + 17], fill=accent)

        # Plain ASCII chalk margin pill (e.g., 2M Q, 4M, 12M, TRAP, KEY — zero tofu boxes!)
        tx = line_x
        if m["clean_tag"]:
            pill_bg = _tint_fill(eff_accent, 42 if is_active else 22)
            draw.rounded_rectangle([tx, cur_y + 2, tx + m["tag_w"], cur_y + 22], radius=5, fill=pill_bg)
            draw.text((tx + 7, cur_y + 4), m["clean_tag"], font=m["tag_font"], fill=eff_accent)
            tx += m["tag_w"] + 12

        # Crisp drawn vector icon (zero Unicode tofu risk!)
        if m["has_marker"]:
            _draw_vector_beat_marker(draw, bt.kind, tx, cur_y + 7, eff_accent)
            tx += m["marker_w"]

        # Chalk line text
        ty = cur_y
        if m["text_str"]:
            segs = _parse_chalk_segments(m["text_str"], base_text_col, dim_factor=dim)
            wrapped = _wrap_segments(segs, m["body_font"], m["text_avail"])
            max_line_end_x = tx
            for ln in wrapped:
                lx = float(tx)
                for tok, col in ln:
                    draw.text((lx, ty), tok, font=m["body_font"], fill=col)
                    lx += m["body_font"].getlength(tok)
                max_line_end_x = max(max_line_end_x, lx)
                ty += m["line_h"]

            # Subtle pulsing highlight underline strictly under the CURRENT spoken line
            if is_active:
                _draw_chalk_underline(
                    draw,
                    tx,
                    min(VIDEO_WIDTH - margin_x, max_line_end_x + 6),
                    ty - 1,
                    accent,
                    width=2,
                    soft=pulse_soft,
                )
            elif bt.kind == "result":
                _draw_chalk_underline(
                    draw,
                    tx,
                    min(VIDEO_WIDTH - margin_x, max_line_end_x),
                    ty - 1,
                    COLOR_GREEN,
                    width=1,
                    soft=True,
                )

        # Crisp STIX equation directly on blackboard (zero box!)
        eq_img: Optional[Image.Image] = m["eq_img"]
        if eq_img is not None:
            if m["text_str"]:
                ty += 6
            if not (board_complete or is_active):
                # Spotlight dim completed equations to ~50% opacity
                eq_dim = eq_img.copy()
                r, g, b, a = eq_dim.split()
                a = a.point(lambda p: int(p * 0.50))
                eq_dim = Image.merge("RGBA", (r, g, b, a))
                overlay.alpha_composite(eq_dim, (tx + 12, ty))
            else:
                overlay.alpha_composite(eq_img, (tx + 12, ty))
            ty += eq_img.size[1]

        # Answer-checkpoint sub-bullets (2M/4M/12M & summary/export boards)
        if m["sub_points"]:
            ty += 6
            sub_x = margin_x + m["indent"] + 26
            dot_col = eff_accent if bt.kind == "question" else _dim_rgba(COLOR_CYAN, dim)
            sp_default_col = CHALK_DIM if not is_active else CHALK_WHITE
            for sp in m["sub_points"]:
                draw.ellipse([sub_x - 14, ty + 7, sub_x - 8, ty + 13], fill=dot_col)
                sp_segs = _parse_chalk_segments(sp, sp_default_col, dim_factor=dim)
                sp_wrapped = _wrap_segments(sp_segs, m["sub_font"], m["sub_avail"])
                for ln in sp_wrapped:
                    lx = float(sub_x)
                    for tok, col in ln:
                        draw.text((lx, ty), tok, font=m["sub_font"], fill=col)
                        lx += m["sub_font"].getlength(tok)
                    ty += m["sub_line_h"]
                ty += 3

        cur_y += m["h"] + gap

    _draw_footer(draw, ep_num, board_idx, total_boards, global_beat_idx, total_beats, total_episodes=total_episodes)

    final_rgb = Image.alpha_composite(canvas, overlay).convert("RGB")
    final_rgb.save(str(out_png_path), format="PNG", optimize=True)
    return out_png_path
