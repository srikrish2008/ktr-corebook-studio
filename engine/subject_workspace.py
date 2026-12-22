"""Subject-wide workspace manager for Mentor's View dashboard.

Handles:
- Local workspace layout: workspace/{SEM}-{SUBJ}/
    syllabus_full.pdf | syllabus_full.txt
    pyqs_joint/            (CA1, CA2, Sem, Model PDFs/TXTs)
    units/U1/ ... units/U5/ (multiple .pdf / .ppt / .pptx per unit)
    subject_map.json
- Combined 5-unit syllabus splitting + joint PYQ mapping via HIGH_TIER.
- PDF + PPT/PPTX conversion/merging into clean material.pdf (LibreOffice or python-pptx fallback).
- Matched PYQ subset export into pyqs.pdf.
- Exporting up to 4 selected green units directly into queue/{SEM}-{SUBJ}_U{N}/ for batch_cli.py.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from .config import (
    APP_ROOT,
    LOW_TIER_MODELS,
    MEDIUM_TIER_MODELS,
    sanitize_code,
    sanitize_semester,
)
from .llm_planner import _is_immediate_fallback_error, call_tier_structured_json
from .pdf_extractor import extract_pdf_bytes

WORKSPACE_ROOT = APP_ROOT / "workspace"
QUEUE_ROOT = APP_ROOT / "queue"

StatusCallback = Optional[Callable[[str], None]]


# ---------------------------------------------------------------------------
# Pydantic Schemas for subject_map.json
# ---------------------------------------------------------------------------

class PYQMatchItem(BaseModel):
    paper_name: str
    exam_tag: str = Field(default="PYQ", description="e.g., CA1, CA2, End-Sem, Model.")
    page_num: int = Field(default=1, ge=1)
    question_snippet: str = Field(default="")
    unit_num: int = Field(..., ge=1, le=5)


class UnitMapEntry(BaseModel):
    unit_num: int = Field(..., ge=1, le=5)
    unit_title: str = ""
    syllabus_text: str = ""
    topics: List[str] = Field(default_factory=list)
    pyq_matches: List[PYQMatchItem] = Field(default_factory=list)


class _SyllabusSplitLLM(BaseModel):
    subject_title: str = ""
    units: List[UnitMapEntry] = Field(..., description="Exactly 5 unit entries (unit_num 1 through 5).")


class _PYQMapLLM(BaseModel):
    matches: List[PYQMatchItem] = Field(default_factory=list)


class SubjectMap(BaseModel):
    workspace_id: str
    semester: str
    subject_code: str
    subject_title: str = ""
    used_model: str = ""
    units: List[UnitMapEntry] = Field(default_factory=list)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "SubjectMap":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def get_unit(self, unit_num: int) -> Optional[UnitMapEntry]:
        return next((u for u in self.units if u.unit_num == unit_num), None)


# ---------------------------------------------------------------------------
# Workspace Path Helpers
# ---------------------------------------------------------------------------

def make_workspace_id(semester: str, subject_code: str) -> str:
    """Return clean folder token '{SEM}-{SUBJ}', e.g. 'SEM2-bio' or 'R2027-Sem2-CS101'."""
    sem_m = re.search(r"(\d+)", str(semester or ""))
    sem_short = f"SEM{sem_m.group(1)}" if sem_m else sanitize_semester(semester)
    subj = sanitize_code(subject_code)
    # Avoid duplicating SEM2-SEM2 if user already prefixed subject_code with SEM2-
    if subj.upper().startswith(sem_short.upper() + "-"):
        return subj
    return f"{sem_short}-{subj}"


def get_subject_dirs(workspace_id: str) -> Dict[str, Path]:
    root = WORKSPACE_ROOT / workspace_id
    return {
        "root": root,
        "pyqs_joint": root / "pyqs_joint",
        "units": root / "units",
        "u1": root / "units" / "U1",
        "u2": root / "units" / "U2",
        "u3": root / "units" / "U3",
        "u4": root / "units" / "U4",
        "u5": root / "units" / "U5",
        "map": root / "subject_map.json",
        "built": root / "built",
    }


def ensure_subject_dirs(workspace_id: str) -> Dict[str, Path]:
    dirs = get_subject_dirs(workspace_id)
    for k in ("root", "pyqs_joint", "u1", "u2", "u3", "u4", "u5", "built"):
        dirs[k].mkdir(parents=True, exist_ok=True)
    return dirs


def list_existing_workspaces() -> List[str]:
    if not WORKSPACE_ROOT.is_dir():
        return []
    return sorted(p.name for p in WORKSPACE_ROOT.iterdir() if p.is_dir() and not p.name.startswith("."))


def find_full_syllabus_file(dirs: Dict[str, Path]) -> Optional[Path]:
    for name in ("syllabus_full.pdf", "syllabus_full.txt"):
        p = dirs["root"] / name
        if p.exists():
            return p
    return None


def list_unit_files(dirs: Dict[str, Path], unit_num: int) -> List[Path]:
    udir = dirs[f"u{unit_num}"]
    if not udir.is_dir():
        return []
    return sorted(p for p in udir.iterdir() if p.is_file() and p.suffix.lower() in (".pdf", ".ppt", ".pptx"))


def list_joint_pyq_files(dirs: Dict[str, Path]) -> List[Path]:
    pdir = dirs["pyqs_joint"]
    if not pdir.is_dir():
        return []
    return sorted(p for p in pdir.iterdir() if p.is_file() and p.suffix.lower() in (".pdf", ".txt"))


# ---------------------------------------------------------------------------
# LibreOffice & PPTX -> PDF Conversion + PyMuPDF Merging
# ---------------------------------------------------------------------------

def find_libreoffice() -> Optional[str]:
    for cmd in ("soffice", "libreoffice"):
        found = shutil.which(cmd)
        if found:
            return found
    for win_path in (
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ):
        if Path(win_path).exists():
            return win_path
    return None


def _pptx_to_text_pdf(pptx_path: Path, out_pdf_path: Path) -> None:
    """Pure-Python PPTX -> clean readable PDF fallback (no LibreOffice needed)."""
    import pymupdf
    from pptx import Presentation

    prs = Presentation(str(pptx_path))
    doc = pymupdf.open()

    for idx, slide in enumerate(prs.slides, start=1):
        lines: List[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                for para in shape.text_frame.paragraphs:
                    txt = (para.text or "").strip()
                    if txt:
                        lines.append(txt)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [(c.text or "").replace("\n", " ").strip() for c in row.cells]
                    if any(cells):
                        lines.append(" | ".join(cells))
        if slide.has_notes_slide:
            notes = (slide.notes_slide.notes_text_frame.text or "").strip()
            if notes:
                lines.append(f"[Speaker Note] {notes}")

        page = doc.new_page(width=595, height=842)  # A4
        header = f"{pptx_path.name} — Slide {idx}"
        content = f"{header}\n{'-' * len(header)}\n\n" + ("\n".join(lines) if lines else "(No text on slide)")
        rect = pymupdf.Rect(40, 40, 555, 802)
        page.insert_textbox(rect, content, fontsize=10.5, fontname="helv", color=(0.08, 0.08, 0.08))

    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_pdf_path))
    doc.close()


def _convert_ppt_to_pdf(src_path: Path, tmp_dir: Path, soffice_path: Optional[str]) -> Tuple[Optional[Path], Optional[str]]:
    """Convert a .ppt/.pptx file to PDF via LibreOffice (preferred) or python-pptx fallback."""
    ext = src_path.suffix.lower()
    if soffice_path:
        proc = subprocess.run(
            [soffice_path, "--headless", "--convert-to", "pdf", "--outdir", str(tmp_dir), str(src_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        out_pdf = tmp_dir / f"{src_path.stem}.pdf"
        if proc.returncode == 0 and out_pdf.exists():
            return out_pdf, None

    if ext == ".pptx":
        out_pdf = tmp_dir / f"{src_path.stem}.pdf"
        _pptx_to_text_pdf(src_path, out_pdf)
        return out_pdf, (
            f"LibreOffice not found — converted `{src_path.name}` using python-pptx text fallback "
            "(install LibreOffice to preserve original slide graphics/diagrams)."
        )

    return None, (
        f"Skipped legacy binary `{src_path.name}`: LibreOffice is required to convert `.ppt`. "
        "Re-save as `.pptx`/`.pdf` or install LibreOffice."
    )


def build_unit_material_pdf(files: List[Path], out_pdf_path: Path) -> Tuple[Path, List[str]]:
    """Merge PDF/PPT/PPTX files for a unit into a single clean material.pdf."""
    import pymupdf

    if not files:
        raise ValueError("No unit material files uploaded.")

    soffice_path = find_libreoffice()
    warnings: List[str] = []
    merged = pymupdf.open()
    tmp_dir = Path(tempfile.mkdtemp(prefix="ktr_merge_"))

    try:
        for fpath in files:
            ext = fpath.suffix.lower()
            if ext == ".pdf":
                with pymupdf.open(str(fpath)) as src_doc:
                    merged.insert_pdf(src_doc)
            elif ext in (".ppt", ".pptx"):
                conv_pdf, warn = _convert_ppt_to_pdf(fpath, tmp_dir, soffice_path)
                if warn:
                    warnings.append(warn)
                if conv_pdf and conv_pdf.exists():
                    with pymupdf.open(str(conv_pdf)) as src_doc:
                        merged.insert_pdf(src_doc)

        if merged.page_count == 0:
            raise RuntimeError("No readable PDF/PPTX pages could be merged for this unit.")

        out_pdf_path = Path(out_pdf_path)
        out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        merged.save(str(out_pdf_path))
        return out_pdf_path, warnings
    finally:
        merged.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_unit_pyqs_pdf(
    unit_entry: UnitMapEntry,
    pyq_dir: Path,
    out_pdf_path: Path,
) -> Optional[Path]:
    """
    Build a targeted pyqs.pdf containing a clean index header page + every matched
    CA1/CA2/Sem page from pyqs_joint/ for this unit. Returns None if no matches exist.
    """
    import pymupdf

    matches = list(unit_entry.pyq_matches or [])
    if not matches:
        return None

    out_doc = pymupdf.open()
    # Cover summary page listing exact matched CA1/CA2/Sem questions
    summary_lines = [
        f"Unit {unit_entry.unit_num}: {unit_entry.unit_title} — Matched PYQ Subset",
        "=" * 64,
        "",
    ]
    for i, m in enumerate(matches, start=1):
        summary_lines.append(f"{i}. [{m.exam_tag}] {m.paper_name} (p.{m.page_num}): {m.question_snippet}")
    cover = out_doc.new_page(width=595, height=842)
    cover.insert_textbox(pymupdf.Rect(38, 38, 557, 804), "\n".join(summary_lines), fontsize=9.8, fontname="helv")

    # Append unique matched source PDF pages directly
    pages_by_file: Dict[str, List[int]] = {}
    for m in matches:
        pages_by_file.setdefault(m.paper_name, [])
        if m.page_num not in pages_by_file[m.paper_name]:
            pages_by_file[m.paper_name].append(m.page_num)

    for fname, pnums in pages_by_file.items():
        fpath = pyq_dir / fname
        if fpath.exists() and fpath.suffix.lower() == ".pdf":
            with pymupdf.open(str(fpath)) as src:
                for p in sorted(pnums):
                    if 1 <= p <= src.page_count:
                        out_doc.insert_pdf(src, from_page=p - 1, to_page=p - 1)

    out_pdf_path = Path(out_pdf_path)
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    out_doc.save(str(out_pdf_path))
    out_doc.close()
    return out_pdf_path


# ---------------------------------------------------------------------------
# AI Syllabus Analyzer & Joint PYQ Mapper (HIGH_TIER)
# ---------------------------------------------------------------------------

MIN_LOCAL_TEXT_CHARS = 100
_OCR_INLINE_LIMIT_BYTES = 18 * 1024 * 1024

_OCR_PROMPT = (
    "Transcribe ALL text from this scanned/photo-only academic PDF verbatim and accurately. "
    "Preserve every page boundary using '--- PDF PAGE N ---', every exam header (e.g., CT1, CT2, CA1, CA2, End-Sem, Slot/Set), "
    "every Part heading (Part A / Part B / Part C), every question number (1, 2(a), etc.), marks in brackets, "
    "formulas, and options exactly as shown. Do NOT solve or summarize anything — transcribe ONLY what appears on the pages."
)


def _ocr_cache_path(pdf_path: Path) -> Path:
    """Return local OCR cache path right beside the PDF: <dir>/.ocr_cache/<filename>.txt."""
    return pdf_path.parent / ".ocr_cache" / f"{pdf_path.name}.txt"


def _gemini_ocr_pdf(
    pdf_path: Path,
    api_key: str,
    locked_high_model: str = "gemini-helium",
    status_cb: StatusCallback = None,
) -> str:
    """Transcribe a photo-only/scanned PDF using Gemini Vision/Files API (zero sampling params)."""
    if not (api_key or "").strip():
        raise RuntimeError(f"OCR needed for `{pdf_path.name}`, but GEMINI_API_KEY is missing.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    raw_bytes = pdf_path.read_bytes()

    # Fast OCR model order (cheaper quota first, escalates cleanly to locked_high_model)
    ocr_chain: List[str] = []
    for m in (*LOW_TIER_MODELS, *MEDIUM_TIER_MODELS, locked_high_model):
        if m and m not in ocr_chain:
            ocr_chain.append(m)

    uploaded_ref = None
    try:
        if len(raw_bytes) <= _OCR_INLINE_LIMIT_BYTES:
            pdf_part = types.Part.from_bytes(data=raw_bytes, mime_type="application/pdf")
        else:
            if status_cb:
                status_cb(f"Uploading large PDF for OCR: {pdf_path.name}...")
            uploaded_ref = client.files.upload(file=str(pdf_path))
            pdf_part = uploaded_ref

        last_exc: Optional[Exception] = None
        for idx, cur_model in enumerate(ocr_chain):
            if status_cb:
                status_cb(f"OCR via Gemini ({cur_model}): {pdf_path.name}")
            try:
                resp = client.models.generate_content(
                    model=cur_model,
                    contents=[pdf_part, _OCR_PROMPT],
                    config=types.GenerateContentConfig(max_output_tokens=8192),
                )
                text = (getattr(resp, "text", None) or "").strip()
                if len(text) < 20:
                    raise RuntimeError(f"Gemini ({cur_model}) returned empty/too-short OCR text.")
                return text
            except Exception as exc:
                last_exc = exc
                should_switch, reason = _is_immediate_fallback_error(exc)
                if idx + 1 < len(ocr_chain):
                    nxt = ocr_chain[idx + 1]
                    print(
                        f"[OCR FALLBACK] {pdf_path.name}: {cur_model} failed ({reason or type(exc).__name__}) -> {nxt}",
                        flush=True,
                    )
                    continue
                raise last_exc
        raise last_exc if last_exc else RuntimeError(f"OCR failed for {pdf_path.name}.")
    finally:
        if uploaded_ref is not None:
            try:
                client.files.delete(name=uploaded_ref.name)
            except Exception:
                pass


def _read_text_from_file(
    path: Path,
    api_key: str = "",
    locked_high_model: str = "gemini-helium",
    status_cb: StatusCallback = None,
) -> str:
    """
    Extract text from TXT or PDF:
    1) Fast local extraction (pymupdf / pypdf).
    2) If PDF has <100 chars extracted text (photo/scanned PDF), check .ocr_cache/{filename}.txt.
    3) On cache miss, transcribe via Gemini Vision/Files API and save to .ocr_cache/.
    """
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8", errors="replace").strip()

    raw_bytes = path.read_bytes()
    local_text = ""
    try:
        parsed = extract_pdf_bytes(raw_bytes, filename=path.name)
        local_text = (parsed.full_text or "").strip()
    except Exception:
        local_text = ""

    if len(local_text) >= MIN_LOCAL_TEXT_CHARS:
        return local_text

    # Photo-only / scanned PDF -> check local OCR cache first
    cache_file = _ocr_cache_path(path)
    if cache_file.exists():
        cached = cache_file.read_text(encoding="utf-8", errors="replace").strip()
        if len(cached) >= 40:
            if status_cb:
                status_cb(f"OCR cache hit: {path.name}")
            return cached

    # Cache miss -> transcribe via Gemini Vision/Files API
    if status_cb:
        status_cb(f"OCR via Gemini: {path.name}")
    try:
        ocr_text = _gemini_ocr_pdf(
            pdf_path=path,
            api_key=api_key,
            locked_high_model=locked_high_model,
            status_cb=status_cb,
        )
    except Exception as exc:
        raise RuntimeError(f"OCR failed for `{path.name}`: {exc}") from exc

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(ocr_text, encoding="utf-8")
    return ocr_text


def _guess_exam_tag(filename: str) -> str:
    low = filename.lower()
    if "ca1" in low or "ct1" in low or "cat1" in low or "cycle 1" in low:
        return "CA1"
    if "ca2" in low or "ct2" in low or "cat2" in low or "cycle 2" in low:
        return "CA2"
    if "ca3" in low or "ct3" in low:
        return "CA3"
    if "model" in low or "mock" in low:
        return "Model"
    if "sem" in low or "end" in low or "final" in low:
        return "End-Sem"
    return "PYQ"


def analyze_subject_and_build_map(
    workspace_id: str,
    semester: str,
    subject_code: str,
    api_key: str,
    locked_high_model: str,
    key_label: str = "Key 1",
    status_cb: StatusCallback = None,
) -> SubjectMap:
    """
    1. Splits combined 5-unit syllabus into clean Unit 1–5 topics.
    2. Scans joint PYQ papers (CA1, CA2, Sem, Model) and maps questions/pages to Units 1–5.
    3. Saves workspace/{SEM}-{SUBJ}/subject_map.json.
    """
    dirs = ensure_subject_dirs(workspace_id)
    syl_file = find_full_syllabus_file(dirs)
    if not syl_file:
        raise FileNotFoundError("Upload the Official 5-Unit Syllabus (PDF or TXT) first.")

    if status_cb:
        status_cb(f"Reading combined syllabus `{syl_file.name}`...")
    syl_text = _read_text_from_file(
        syl_file,
        api_key=api_key,
        locked_high_model=locked_high_model,
        status_cb=status_cb,
    )

    if status_cb:
        status_cb(f"Splitting 5-unit syllabus via HIGH_TIER ({locked_high_model}) on {key_label}...")
    split_res, used_model = call_tier_structured_json(
        api_key=api_key,
        tier="HIGH",
        locked_high_model=locked_high_model,
        key_label=key_label,
        system_prompt=(
            "Parse the combined university syllabus into EXACTLY 5 clean units (unit_num 1 through 5). "
            "Preserve each unit's exact syllabus wording in `syllabus_text` and extract concise bullet `topics`."
        ),
        user_prompt=f"SEMESTER: {semester}\nSUBJECT: {subject_code}\n\n=== COMBINED 5-UNIT SYLLABUS ===\n{syl_text[:28000]}",
        schema_cls=_SyllabusSplitLLM,
        status_cb=status_cb,
    )

    units_by_num: Dict[int, UnitMapEntry] = {u.unit_num: u for u in split_res.units if 1 <= u.unit_num <= 5}
    ordered_units: List[UnitMapEntry] = []
    for n in range(1, 6):
        entry = units_by_num.get(n) or UnitMapEntry(unit_num=n, unit_title=f"Unit {n}", syllabus_text="", topics=[])
        entry.pyq_matches = []
        ordered_units.append(entry)

    # Scan joint PYQ papers (CA1/CT1, CA2/CT2, Sem, Model) and map to Units 1–5
    pyq_files = list_joint_pyq_files(dirs)
    ocr_failures: List[str] = []
    if pyq_files:
        pyq_chunks = []
        for pf in pyq_files:
            tag = _guess_exam_tag(pf.name)
            try:
                txt = _read_text_from_file(
                    pf,
                    api_key=api_key,
                    locked_high_model=locked_high_model,
                    status_cb=status_cb,
                )
                pyq_chunks.append(f"=== PAPER: {pf.name} (tag={tag}) ===\n{txt[:9000]}")
            except Exception as exc:
                err_line = f"{pf.name}: {exc}"
                ocr_failures.append(err_line)
                print(f"[PYQ OCR ERROR] {err_line}", flush=True)
                if status_cb:
                    status_cb(f"Skipped `{pf.name}` — OCR failed: {exc}")

        if pyq_chunks:
            unit_brief = "\n".join(
                f"Unit {u.unit_num}: {u.unit_title} — Topics: {', '.join(u.topics[:12])}" for u in ordered_units
            )
            if status_cb:
                status_cb(f"Mapping {len(pyq_chunks)} joint PYQ paper(s) across Units 1–5...")
            pyq_res, _ = call_tier_structured_json(
                api_key=api_key,
                tier="HIGH",
                locked_high_model=locked_high_model,
                key_label=key_label,
                system_prompt=(
                    "Map EVERY question (with its exact `paper_name`, `exam_tag`, 1-based `page_num`, short `question_snippet`, "
                    "and matching `unit_num` 1-5) from the joint PYQ papers to the correct unit syllabus below. "
                    "CA1/CT1 typically covers Units 1-2; CA2/CT2 covers Units 3-4; End-Sem/Model cover Units 1-5."
                ),
                user_prompt=f"=== UNIT TOPICS ===\n{unit_brief}\n\n=== JOINT PYQ PAPERS ===\n" + "\n\n".join(pyq_chunks),
                schema_cls=_PYQMapLLM,
                status_cb=status_cb,
            )
            for m in pyq_res.matches:
                if 1 <= m.unit_num <= 5:
                    ordered_units[m.unit_num - 1].pyq_matches.append(m)
        elif ocr_failures:
            raise RuntimeError(
                "All joint PYQ PDFs failed OCR: " + " | ".join(ocr_failures)
            )

    smap = SubjectMap(
        workspace_id=workspace_id,
        semester=sanitize_semester(semester),
        subject_code=sanitize_code(subject_code),
        subject_title=split_res.subject_title or subject_code,
        used_model=used_model,
        units=ordered_units,
    )
    smap.save(dirs["map"])
    if status_cb:
        total_pyq = sum(len(u.pyq_matches) for u in smap.units)
        fail_note = f" | {len(ocr_failures)} PYQ OCR error(s): {', '.join(ocr_failures)}" if ocr_failures else ""
        status_cb(f"Saved subject_map.json via {used_model} — 5 units parsed, {total_pyq} PYQ item(s) mapped!{fail_note}")
    return smap


# ---------------------------------------------------------------------------
# Readiness Check & Cloud Queue Exporter (max 4 green units -> queue/{UNIT_ID}/)
# ---------------------------------------------------------------------------

def evaluate_unit_readiness(
    dirs: Dict[str, Path],
    smap: Optional[SubjectMap],
    unit_num: int,
) -> Dict[str, Any]:
    """Return traffic-light readiness info for one unit card (Green / Amber / Red)."""
    entry = smap.get_unit(unit_num) if smap else None
    files = list_unit_files(dirs, unit_num)
    has_syl = bool(entry and (entry.topics or entry.syllabus_text.strip()))
    has_mat = bool(files)
    pyq_matches = entry.pyq_matches if entry else []
    pyq_tags = sorted({m.exam_tag for m in pyq_matches})

    missing: List[str] = []
    if not has_syl:
        missing.append("Run 'Analyze Subject' to extract syllabus topics")
    if not has_mat:
        missing.append(f"Upload Unit {unit_num} PDF/PPT/PPTX material")

    if has_syl and has_mat:
        light = "green"
    elif has_syl or has_mat:
        light = "amber"
    else:
        light = "red"

    return {
        "unit_num": unit_num,
        "light": light,
        "has_syllabus": has_syl,
        "has_material": has_mat,
        "topic_count": len(entry.topics) if entry else 0,
        "material_files": [f.name for f in files],
        "pyq_count": len(pyq_matches),
        "pyq_tags": pyq_tags,
        "missing": missing,
    }


def export_units_to_cloud_queue(
    workspace_id: str,
    smap: SubjectMap,
    selected_units: List[int],
    push_git: bool = True,
    status_cb: StatusCallback = None,
) -> Dict[str, Any]:
    """
    Export up to 4 selected green units to queue/{WORKSPACE_ID}_U{N}/ (100% batch_cli.py compatible),
    then optionally run git add queue/, commit, and git push origin main.
    """
    units = sorted({int(u) for u in selected_units if 1 <= int(u) <= 5})[:4]
    if not units:
        raise ValueError("Select at least one Green (ready) unit.")

    dirs = ensure_subject_dirs(workspace_id)
    exported_ids: List[str] = []
    all_warnings: List[str] = []

    for u_num in units:
        entry = smap.get_unit(u_num)
        files = list_unit_files(dirs, u_num)
        if not entry or not (entry.topics or entry.syllabus_text.strip()):
            raise RuntimeError(f"Unit {u_num} is missing syllabus topics.")
        if not files:
            raise RuntimeError(f"Unit {u_num} is missing uploaded material files.")

        unit_id = f"{workspace_id}_U{u_num}"
        q_dir = QUEUE_ROOT / unit_id
        q_dir.mkdir(parents=True, exist_ok=True)

        if status_cb:
            status_cb(f"Exporting `{unit_id}` → syllabus.txt, material.pdf, pyqs.pdf...")

        # 1. syllabus.txt
        syl_body = f"{entry.unit_title}\n\n{entry.syllabus_text.strip()}"
        if not entry.syllabus_text.strip() and entry.topics:
            syl_body = f"{entry.unit_title}\n\n" + "\n".join(f"- {t}" for t in entry.topics)
        (q_dir / "syllabus.txt").write_text(syl_body.strip() + "\n", encoding="utf-8")

        # 2. material.pdf (merged PDF + converted PPT/PPTX)
        _, warns = build_unit_material_pdf(files, q_dir / "material.pdf")
        all_warnings.extend(warns)

        # 3. pyqs.pdf (optional matched CA1/CA2/Sem subset)
        pyq_out = build_unit_pyqs_pdf(entry, dirs["pyqs_joint"], q_dir / "pyqs.pdf")
        if pyq_out is None and (q_dir / "pyqs.pdf").exists():
            (q_dir / "pyqs.pdf").unlink(missing_ok=True)

        exported_ids.append(unit_id)

    pushed = False
    if push_git:
        if status_cb:
            status_cb("Running git add queue/ → commit → push origin main...")
        add_r = subprocess.run(["git", "add", "queue/"], cwd=str(APP_ROOT), capture_output=True, text=True)
        if add_r.returncode != 0:
            raise RuntimeError(f"git add failed: {add_r.stderr.strip() or add_r.stdout.strip()}")

        msg = f"Queue {', '.join(exported_ids)}"
        com_r = subprocess.run(["git", "commit", "-m", msg], cwd=str(APP_ROOT), capture_output=True, text=True)
        if com_r.returncode != 0 and "nothing to commit" not in (com_r.stdout + com_r.stderr).lower():
            raise RuntimeError(f"git commit failed: {com_r.stderr.strip() or com_r.stdout.strip()}")

        push_r = subprocess.run(["git", "push", "origin", "main"], cwd=str(APP_ROOT), capture_output=True, text=True)
        if push_r.returncode != 0:
            raise RuntimeError(f"git push failed: {push_r.stderr.strip() or push_r.stdout.strip()}")
        pushed = True

    return {"exported": exported_ids, "warnings": all_warnings, "pushed": pushed}
