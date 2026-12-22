"""WeasyPrint HTML+CSS -> PDF renderer with distinct PRO (editorial) vs PLUS (plain white) themes."""

from __future__ import annotations

import html as html_lib
from pathlib import Path
from typing import Tuple

_GTK_INSTALL_MSG = (
    "WeasyPrint Python package is installed, but Windows GTK/Pango runtime libraries "
    "(libgobject-2.0-0) are missing on PATH.\n"
    "Fix in 1 minute:\n"
    "  1) Download GTK3 runtime (e.g., https://github.com/tschoonj/GTK-for-Windows-Runtime-Environment-Installer/releases)\n"
    "     OR install MSYS2 (`winget install MSYS2.MSYS2`) and run `pacman -S mingw-w64-ucrt-x86_64-pango`\n"
    "  2) Add the GTK/MSYS2 `bin\\` folder to System PATH and restart this terminal.\n"
    "  Docs: https://doc.courtbouillon.org/weasyprint/stable/first_steps.html#windows\n"
    "Note: Rendered .html files are ALWAYS saved next to the target .pdf so zero LLM output is lost."
)


def check_weasyprint() -> Tuple[bool, str]:
    """Return (ok, message) verifying WeasyPrint can actually render a PDF."""
    try:
        import weasyprint  # noqa: F401
        weasyprint.HTML(string="<html><body>ok</body></html>").write_pdf()
        return True, f"WeasyPrint {weasyprint.__version__} ready."
    except OSError:
        return False, _GTK_INSTALL_MSG
    except ImportError:
        return False, "weasyprint is not installed. Run: python -m pip install weasyprint"
    except Exception as exc:
        return False, f"WeasyPrint check warning: {exc}\n{_GTK_INSTALL_MSG}"


def esc(text: str) -> str:
    return html_lib.escape(str(text or ""))


def render_html_to_pdf(html_content: str, out_pdf_path: Path) -> Tuple[Path, bool, str]:
    """
    Save HTML source alongside target path and compile crisp PDF via WeasyPrint.
    Returns (target_pdf_path, pdf_succeeded, status_message).
    """
    out_pdf_path = Path(out_pdf_path)
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_backup = out_pdf_path.with_suffix(".html")
    html_backup.write_text(html_content, encoding="utf-8")

    try:
        import weasyprint

        weasyprint.HTML(string=html_content).write_pdf(str(out_pdf_path))
        return out_pdf_path, True, f"Rendered PDF: {out_pdf_path.name}"
    except OSError:
        return html_backup, False, f"Saved HTML ({html_backup.name}) — install GTK/Pango for PDF export."
    except Exception as exc:
        return html_backup, False, f"Saved HTML ({html_backup.name}) — WeasyPrint error: {exc}"


# ---------------------------------------------------------------------------
# PRO TIER — Modern Editorial Navy/Slate Theme (Inline SVG, Traps, Formula Boxes)
# ---------------------------------------------------------------------------

PRO_CSS = """
@page {
  size: A4;
  margin: 14mm 13mm 15mm 13mm;
  @top-left {
    content: "KTR CORΞBOOK  ·  PRO EDITION";
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748B;
    letter-spacing: 0.08em;
  }
  @bottom-left {
    content: "ktrcorebook";
    font-family: Consolas, monospace;
    font-size: 7.5pt;
    color: #CBD5E1;
  }
  @bottom-right {
    content: "Page " counter(page) " of " counter(pages);
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748B;
  }
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
  font-size: 9.2pt;
  line-height: 1.44;
  color: #0F172A;
  margin: 0;
}
.hero {
  background: linear-gradient(135deg, #0B1117 0%, #132235 100%);
  color: #F1F5F9;
  padding: 16px 20px;
  border-radius: 8px;
  border-left: 5px solid #22D3EE;
  margin-bottom: 14px;
}
.hero .eyebrow {
  font-family: Consolas, monospace;
  font-size: 8pt;
  color: #22D3EE;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  margin-bottom: 4px;
}
.hero h1 { font-size: 18pt; margin: 0 0 4px 0; color: #FFFFFF; }
.hero .meta { font-size: 8.6pt; color: #CBD5E1; margin: 0; }
h2.sec-head {
  background: #0F172A;
  color: #F8FAFC;
  padding: 6px 12px;
  border-radius: 5px;
  border-left: 4px solid #22D3EE;
  font-size: 11.5pt;
  margin: 14px 0 8px 0;
  page-break-after: avoid;
}
h3 { font-size: 10pt; color: #0E7490; margin: 10px 0 4px 0; page-break-after: avoid; }
.formula-box {
  background: #F0F9FF;
  border: 1.2px solid #0EA5E9;
  border-left: 4px solid #0284C7;
  border-radius: 5px;
  padding: 7px 12px;
  margin: 6px 0 8px 0;
  font-family: "Cambria Math", "DejaVu Sans", Consolas, monospace;
  font-size: 9.2pt;
  color: #0C4A6E;
  page-break-inside: avoid;
}
.trap-box {
  background: #FEF2F2;
  border: 1.2px solid #FCA5A5;
  border-left: 4px solid #DC2626;
  border-radius: 5px;
  padding: 7px 12px;
  margin: 6px 0 8px 0;
  font-size: 8.8pt;
  color: #7F1D1D;
  page-break-inside: avoid;
}
.trap-box strong { color: #B91C1C; }
.example-box {
  background: #F8FAFC;
  border: 1px solid #CBD5E1;
  border-left: 4px solid #16A34A;
  border-radius: 5px;
  padding: 8px 12px;
  margin: 6px 0 10px 0;
  page-break-inside: avoid;
}
.gap-badge {
  display: inline-block;
  background: #FEF3C7;
  border: 1px solid #F59E0B;
  color: #92400E;
  font-family: Consolas, monospace;
  font-size: 7pt;
  padding: 1px 6px;
  border-radius: 99px;
  margin-left: 6px;
}
.mark-badge {
  display: inline-block;
  background: #0F172A;
  color: #22D3EE;
  font-family: Consolas, monospace;
  font-size: 7.5pt;
  font-weight: 700;
  padding: 1px 7px;
  border-radius: 4px;
  margin-right: 6px;
}
.diff-badge {
  display: inline-block;
  background: #E2E8F0;
  color: #334155;
  font-size: 7pt;
  padding: 1px 6px;
  border-radius: 4px;
  margin-left: 4px;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 6px 0 10px 0;
  font-size: 8.6pt;
  page-break-inside: avoid;
}
th {
  background: #1E293B;
  color: #F8FAFC;
  text-align: left;
  padding: 5px 8px;
  border: 1px solid #334155;
}
td {
  padding: 5px 8px;
  border: 1px solid #CBD5E1;
  vertical-align: top;
}
tr:nth-child(even) td { background: #F8FAFC; }
.svg-wrap { margin: 8px 0 10px 0; text-align: center; page-break-inside: avoid; }
.page-break { page-break-before: always; }
ul { margin: 4px 0 6px 18px; padding: 0; }
li { margin-bottom: 2.5px; }
.q-card {
  border: 1px solid #CBD5E1;
  border-radius: 6px;
  padding: 8px 11px;
  margin-bottom: 8px;
  page-break-inside: avoid;
}
.q-head { font-weight: 700; color: #0F172A; margin-bottom: 4px; }
.q-ans { color: #1E293B; font-size: 8.8pt; white-space: pre-wrap; }
"""


# ---------------------------------------------------------------------------
# PLUS TIER — Strictly Plain #FFFFFF White Background, Zero SVG, Zero Traps
# ---------------------------------------------------------------------------

PLUS_CSS = """
@page {
  size: A4;
  margin: 16mm 15mm 16mm 15mm;
  @bottom-right {
    content: "Page " counter(page) " of " counter(pages);
    font-family: Georgia, serif;
    font-size: 8pt;
    color: #555555;
  }
}
body {
  background: #FFFFFF;
  color: #000000;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 10pt;
  line-height: 1.48;
  margin: 0;
}
h1 {
  font-size: 17pt;
  color: #000000;
  border-bottom: 1px solid #000000;
  padding-bottom: 4px;
  margin: 0 0 6px 0;
}
.sub { font-size: 9pt; color: #333333; margin: 0 0 14px 0; }
h2 {
  font-size: 12pt;
  color: #000000;
  border-bottom: 0.6px solid #888888;
  padding-bottom: 2px;
  margin: 14px 0 6px 0;
  page-break-after: avoid;
}
ul { margin: 4px 0 8px 20px; padding: 0; }
li { margin-bottom: 3px; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 8px 0 12px 0;
  font-size: 9.5pt;
}
th, td {
  border: 0.7px solid #333333;
  padding: 5px 8px;
  text-align: left;
  vertical-align: top;
  background: #FFFFFF;
  color: #000000;
}
th { font-weight: 700; }
"""


def wrap_pro_html(title: str, subtitle: str, eyebrow: str, body_html: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title><style>{PRO_CSS}</style></head>
<body>
  <div class="hero">
    <div class="eyebrow">{esc(eyebrow)}</div>
    <h1>{esc(title)}</h1>
    <p class="meta">{esc(subtitle)}</p>
  </div>
  {body_html}
</body></html>"""


def wrap_plus_html(title: str, subtitle: str, body_html: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title><style>{PLUS_CSS}</style></head>
<body>
  <h1>{esc(title)}</h1>
  <p class="sub">{esc(subtitle)}</p>
  {body_html}
</body></html>"""


def build_inline_svg_flow(steps: list[str], width: int = 680) -> str:
    """Clean horizontal inline SVG flowchart for Pro editorial PDFs."""
    clean = [s.strip() for s in (steps or []) if s and s.strip()][:5]
    if len(clean) < 2:
        return ""
    n = len(clean)
    gap = 26
    box_w = (width - gap * (n - 1) - 8) / n
    box_h = 44
    h = 58
    svg_parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{h}" viewBox="0 0 {width} {h}">']
    for i, label in enumerate(clean):
        x = 4 + i * (box_w + gap)
        stroke = "#0EA5E9" if i % 2 == 1 else "#0F172A"
        fill = "#F0F9FF" if i % 2 == 1 else "#F1F5F9"
        lbl = esc(label[:26])
        svg_parts.append(
            f'<rect x="{x:.1f}" y="7" width="{box_w:.1f}" height="{box_h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
            f'<text x="{x + box_w/2:.1f}" y="33" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="600" fill="#0F172A">{lbl}</text>'
        )
        if i < n - 1:
            ax1 = x + box_w + 3
            ax2 = ax1 + gap - 6
            svg_parts.append(
                f'<line x1="{ax1:.1f}" y1="29" x2="{ax2-5:.1f}" y2="29" stroke="#D97706" stroke-width="2"/>'
                f'<polygon points="{ax2:.1f},29 {ax2-7:.1f},24.5 {ax2-7:.1f},33.5" fill="#D97706"/>'
            )
    svg_parts.append("</svg>")
    return f'<div class="svg-wrap">{"".join(svg_parts)}</div>'
