# KTR CORΞBOOK Studio — Queue Folder Layout (5 Units, 1 at a Time)

Upload up to **5 unit folders** inside `queue/` using the **4-file source bundle** per unit:

```text
queue/
  SEM2-bio_U1/
    syllabus.pdf        # Official unit syllabus scope (.pdf, .json, or .txt)
    unit_ppt.pdf        # Official lecture slides PDF (falls back to material.pdf)
    mastery_notes.pdf   # Finalized PRO Mastery Notes (PRIMARY accuracy anchor)
    pyq_bank.json       # Verified real PYQs (year, slot/set, marks 2M/4M/12M, topic tags, question)
  SEM2-bio_U2/
    syllabus.pdf
    unit_ppt.pdf
    mastery_notes.pdf
    pyq_bank.json
  SEM2-bio_U3/
    ...
  SEM2-bio_U4/
    ...
  SEM2-bio_U5/
    ...
```

### Rules
- **Groq-only & Video-only:** `kaggle_runner.ipynb` uses `GROQ_API_KEY` + Kokoro-ONNX (`bm_george`, `1.15x`) + FFmpeg `<8 MB`. Zero Gemini keys required.
- **Strict sequential execution:** Processes **1 unit at a time** (never in parallel) and saves a Completion Gate report at `/kaggle/working/output/<unit_id>/batch_summary.json`.
- **`FORCE_REDO = True`:** Archives old `videos/`, `_scripts/`, and `unit_spine.json` ONLY — never deletes or overwrites `mastery_notes.pdf` or any PDF/notes files.
