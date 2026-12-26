# AGENTS.md — KTR CORΞBOOK Studio Permanent Video Workflow

This file defines the mandatory, zero-stress workflow for generating syllabus-locked, QA-verified video script bundles in this repository for Kaggle `RENDER_ONLY` execution.

---

## Permanent Trigger

Whenever Krish says **`"make <UNIT_ID> videos"`** or casually names a unit (e.g., `"bio u1 videos"`, `"phy u2 videos"`, `"chem u3 videos"`, `"eee u2 videos"`), execute **Phases 1 → 4 automatically end-to-end** without asking for syllabus text, formula lists, API keys, or manual terminal commands.

---

## Phase 1 — Auto-Resolve Inputs & Rulebooks (No Questions Asked)

1. Map shorthand to the exact folder in `queue/<UNIT_ID>/`:
   - `bio u1` → `SEM2-bio_U1`
   - `phy u2` → `SEM2-phy_U2`
   - `chem u3` → `SEM2-chem_U3`
   - `eee u2` → `SEM2-eee_U2`
   *(Match existing folder names inside `queue/` first; check `ktr_r2_release/` if a unit folder is not yet queued.)*
2. Inspect existing source files in the repo / document-engine folders:
   - `pyq_bank.json`, syllabus PDFs/text, `unit_ppt.pdf` (or `material.pdf`), and `mastery_notes.pdf`.
3. If `queue/<UNIT_ID>/syllabus.txt` is missing:
   - Extract the exact verbatim session-by-session syllabus (`S1..SN`) from the existing unit PDF / document-engine files and save it to `queue/<UNIT_ID>/syllabus.txt`.
4. If `queue/<UNIT_ID>/invariants.json` is missing:
   - Create it matching the exact schema of `queue/SEM2-eee_U1/invariants.json`:
     - Read `regulation` and `course_code` **strictly** from `queue/<UNIT_ID>/pyq_bank.json` (never guess or hardcode a wrong regulation).
     - Build structured `sessions` (`S1..SN`) with realistic, hyphen-safe keywords matching the syllabus.
     - Add subject/unit-specific `canonical_formulas` and `banned_confusions` (and `banned_tokens` for wrong regulation codes).
     - Reuse existing subject invariants from earlier units of the same subject whenever available.

---

## Phase 2 — Direct Script Generation (ZERO Groq Calls)

1. Write directly (using the agent's own model — **do NOT call Groq or require `GROQ_API_KEY`**):
   - `output/<UNIT_ID>/unit_spine.json`
   - `output/<UNIT_ID>/_scripts/EP01_script.json` … `EP<N>_script.json`
2. Strictly match the existing `UnitSpine` (`engine/syllabus_gate.py`) and `EpisodeScript` (`engine/llm_planner.py`) schemas so `kaggle_batch.py --render-only` loads them with zero adapter glue.
3. Enforce **before saving**:
   - **Paid-subscription depth standard (MANDATORY):** Every episode must be **≥ 8 minutes** (`1,150–1,350` spoken words, hard floor `1,100` words; `6–8` boards; `20–28` progressive beats) and every unit must total **≥ 40 minutes** (`≥ 5,500` total spoken words across `EP01..EPN`).
   - Episodes strictly contiguous `EP01..EPN` within `MIN_EPISODES..MAX_EPISODES` (`5..9`), with zero gaps.
   - Every single syllabus session (`S1..SN`) is explicitly covered in at least one episode.
   - `total_episodes` and `"VIDEO X OF N"` self-references match the final episode count `N` exactly across ALL episodes.
   - Every structured entry in `calculations` uses **pure numeric** expressions and numeric `expected` values (no symbolic variables like `V`, `I`, or `0.707*Vm` inside `calculations`) so Python/SymPy verifies them cleanly.
   - Zero repeated adjacent sentences/phrases (no TTS glitches like `"Key concept summary."` repeated), zero placeholders (`TODO`, `TBD`, `FIXME`, `{{...}}`), and zero wrong regulation codes.
   - Ground explanations in `mastery_notes.pdf` and `pyq_bank.json` so high-weight `2M / 4M / 12M` PYQ patterns are covered accurately (never invent fake PYQ years).

---

## Phase 3 — Mandatory QA Gate Loop

1. Run:
   ```powershell
   python -m engine.qa_gate --unit <UNIT_ID> --scripts-dir output/<UNIT_ID>/_scripts --out output/<UNIT_ID>/qa_report.json
   ```
2. If status is `FAIL`, fix **only** the flagged episode(s)/fields and re-run `engine.qa_gate` until it prints **`status=PASS` (`errors=0`)**.
   - **Never** weaken or bypass `engine/qa_gate.py` just to force a `PASS`.
   - Only adjust `invariants.json` keywords if the episode genuinely teaches the concept using a valid phrasing.

---

## Phase 4 — Commit, Push & 3-Line Kaggle Handoff

1. Stage, commit, and push to `origin/main` **ONLY**:
   - `queue/<UNIT_ID>/syllabus.txt` and `queue/<UNIT_ID>/invariants.json` *(if created/updated)*
   - `output/<UNIT_ID>/unit_spine.json`, `output/<UNIT_ID>/qa_report.json`, and `output/<UNIT_ID>/_scripts/EP*.json` *(use `git add -f` strictly on these JSONs so `output/` stays gitignored for MP4s/PDFs)*
2. Keep `script_batch.py` (Groq backup), `engine/slide_renderer.py`, `engine/video_builder.py`, `engine/manifest_r2.py`, `app.py`, untracked folders, and existing PDFs untouched unless a bug blocks the run.
3. Reply with **ONLY** this 3-line handoff summary:
   - **Unit:** `<UNIT_ID>` (`EP01..EPN`, `S1..SN` covered)
   - **QA & Commit:** `PASS (0 errors)` | commit `<hash>`
   - **Kaggle Step:** Set `UNITS = ["<UNIT_ID>"]` (`RENDER_ONLY = True`, Accelerator: `None` / CPU) and click **Save & Run All (Commit)**.

---

## Quick Repo Reference

- `kaggle_runner.ipynb` — Kaggle `RENDER_ONLY = True` notebook (pulls `origin/main`, stages `output/<UNIT_ID>/` JSONs, renders Kokoro-ONNX + two-pass FFmpeg `<8 MB`, runs `engine/media_check.py` → `media_report.json`, optional R2 upload).
- `script_batch.py` — Groq-only backup script generator (do not remove; not used during direct agent runs).
- `engine/qa_gate.py` — deterministic 0-LLM Python/SymPy QA gate (`strict` mode when `invariants.json` exists, `generic` otherwise).
- `engine/media_check.py` — post-render `ffprobe` MP4 + R2 URL audit gate.
- `queue/SEM2-eee_U1/invariants.json` — canonical schema reference for all new unit rulebooks.
