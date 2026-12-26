"""Mocked unit tests for script_batch.py and kaggle_batch.py --render-only."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from functools import partial

import kaggle_batch as kb
import script_batch as sb
from engine.qa_gate import audit_episode as _raw_audit_episode, audit_unit as _raw_audit_unit
from engine.syllabus_gate import SpineEpisode, UnitSpine


class _FakeMsg:
    def __init__(self, content: str):
        self.content = content


class _FakeChoice:
    def __init__(self, content: str, finish_reason: str = "stop"):
        self.message = _FakeMsg(content)
        self.finish_reason = finish_reason


class _FakeResp:
    def __init__(self, content: str, finish_reason: str = "stop"):
        self.choices = [_FakeChoice(content, finish_reason)]


def _make_fake_openai(handler):
    class _FC:
        def create(self, **kw):
            return handler(**kw)

    class _FCh:
        def __init__(self):
            self.completions = _FC()

    class _FO:
        def __init__(self, **kw):
            self.chat = _FCh()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    mod = types.ModuleType("openai")
    mod.OpenAI = _FO
    return mod


def _good_ep_dict(ep_num: int, total: int = 5, **extra) -> dict:
    d = {
        "ep_num": ep_num,
        "total_episodes": total,
        "episode_label": f"VIDEO {ep_num} OF {total}",
        "title": f"Topic {ep_num}",
        "subtitle": "",
        "course_code": "26EEE1001T",
        "regulation": "R2026",
        "boards": [
            {
                "board_num": 1,
                "section_tag": "CORE",
                "title": f"Topic {ep_num}",
                "beats": [
                    {
                        "beat_num": 1,
                        "kind": "line",
                        "tag": "KEY",
                        "text": "Vs = Is * R, KCL, KVL, Req, mesh analysis, nodal analysis, sine wave RMS value, pure R, pure L, pure C, RLC series, star, delta, wattmeter.",
                        "narration": "Clear valid explanation covering source transformation, Kirchhoff's laws, network reduction, AC waves, RLC circuits, star delta, and wattmeter.",
                    }
                ],
            }
        ],
    }
    d.update(extra)
    return d


def _make_spine(n: int = 5) -> UnitSpine:
    return UnitSpine(
        unit_title="Electric Circuit",
        semester="SEM2",
        subject_code="eee",
        unit_tag="U1",
        locked_high_model="openai/gpt-oss-120b",
        used_model="openai/gpt-oss-120b",
        official_syllabus_text="S1..S9",
        in_syllabus_pages=list(range(1, n + 1)),
        out_of_syllabus_pages=[],
        episodes=[
            SpineEpisode(
                ep_num=i,
                title=f"Topic {i}",
                pdf_pages=f"Pages {i}-{i}",
                in_syllabus_pages=[i],
                scope_summary="Scope",
                key_terms=["KCL", "KVL"],
            )
            for i in range(1, n + 1)
        ],
    )


class TestScriptBatch(unittest.TestCase):
    def test_token_guard_caps_within_7500(self) -> None:
        sys_p = "S" * 1000
        usr_p = "U" * 15000  # ~4436 tokens
        est_in, safe_max = sb.compute_safe_max_tokens(sys_p, usr_p, requested_max_tokens=4096)
        self.assertLessEqual(est_in + safe_max, 7500)
        self.assertGreater(safe_max, 0)

    def test_daily_cap_skips_immediately_to_qwen_no_65s_sleep(self) -> None:
        seen_models: list[str] = []
        sleeps: list[float] = []

        def handler(**kw):
            m = kw["model"]
            seen_models.append(m)
            if m == "openai/gpt-oss-120b":
                raise RuntimeError("Rate limit reached: tokens per day (TPD) limit exceeded")
            return _FakeResp(json.dumps({"ok": True}))

        router = sb.SingleKeyGroqRouter(
            api_key="fake-key",
            min_interval_sec=0.0,
            sleep_fn=lambda s: sleeps.append(s),
        )
        with patch.dict(sys.modules, {"openai": _make_fake_openai(handler)}):
            res1, used1 = router.call_json(system_prompt="sys", user_prompt="usr", requested_max_tokens=500)
            res2, used2 = router.call_json(system_prompt="sys", user_prompt="usr", requested_max_tokens=500)
        self.assertEqual(used1, "qwen/qwen3.8-27b")
        self.assertEqual(used2, "qwen/qwen3.8-27b")
        self.assertIn("openai/gpt-oss-120b", router.exhausted_models)
        # Second call skipped exhausted gpt-oss-120b completely
        self.assertEqual(seen_models, ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "qwen/qwen3.8-27b"])
        self.assertFalse(any(s >= 60 for s in sleeps), sleeps)
        self.assertTrue(res1["ok"] and res2["ok"])

    def test_qa_rewrite_loop_fixes_bad_draft_and_caps_at_3_attempts(self) -> None:
        # Case A: Attempt 1 fails QA (R2027), error fed back, Attempt 2 passes
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir(parents=True)
            _make_spine(5).save(out_dir / "unit_spine.json")
            prompts_seen: list[str] = []
            call_n = {"n": 0}

            def handler(**kw):
                prompts_seen.append(kw["messages"][1]["content"])
                call_n["n"] += 1
                if call_n["n"] == 1:
                    return _FakeResp(json.dumps(_good_ep_dict(1, 5, regulation="R2027")))
                return _FakeResp(json.dumps(_good_ep_dict(1, 5)))

            router = sb.SingleKeyGroqRouter(api_key="fake", min_interval_sec=0.0, sleep_fn=lambda _: None)
            with patch.dict(sys.modules, {"openai": _make_fake_openai(handler)}), \
                 patch.dict("os.environ", {"OPENROUTER_API_KEY": ""}, clear=False), \
                 patch.object(sb, "audit_episode", partial(_raw_audit_episode, strict_length=False)), \
                 patch.object(sb, "audit_unit", partial(_raw_audit_unit, strict_length=False)):
                sb.run_script_batch("SEM2-eee_U1", out_dir=out_dir, only_eps={1}, router=router)
            self.assertEqual(call_n["n"], 2)
            self.assertIn("R2027", prompts_seen[1])
            saved = json.loads((out_dir / "_scripts" / "EP01_script.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["regulation"], "R2026")

        # Case B: Always fails QA -> stops strictly at 3 attempts (max 2 rewrites)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir(parents=True)
            _make_spine(5).save(out_dir / "unit_spine.json")
            call_n = {"n": 0}

            def always_bad(**kw):
                call_n["n"] += 1
                return _FakeResp(json.dumps(_good_ep_dict(1, 5, regulation="R2027")))

            router = sb.SingleKeyGroqRouter(api_key="fake", min_interval_sec=0.0, sleep_fn=lambda _: None)
            with patch.dict(sys.modules, {"openai": _make_fake_openai(always_bad)}), \
                 patch.dict("os.environ", {"OPENROUTER_API_KEY": ""}, clear=False), \
                 patch.object(sb, "audit_episode", partial(_raw_audit_episode, strict_length=False)), \
                 patch.object(sb, "audit_unit", partial(_raw_audit_unit, strict_length=False)):
                rep = sb.run_script_batch("SEM2-eee_U1", out_dir=out_dir, only_eps={1}, router=router)
            self.assertEqual(call_n["n"], 3)
            self.assertEqual(rep["status"], "FAIL")

    def test_dry_run_injects_untruncated_syllabus_and_invariants(self) -> None:
        rep = sb.run_script_batch("SEM2-eee_U1", dry_run=True)
        self.assertEqual(rep["status"], "PASS", rep)
        self.assertTrue(rep["syllabus_untruncated_in_spine"])
        self.assertTrue(rep["syllabus_untruncated_in_episode"])
        self.assertTrue(rep["invariants_untruncated_in_spine"])
        self.assertTrue(rep["invariants_untruncated_in_episode"])
        self.assertLessEqual(rep["spine_tokens"]["total"], 7500)
        self.assertLessEqual(rep["episode_tokens"]["total"], 7500)

    def test_missing_openrouter_key_skips_cleanly(self) -> None:
        res = sb.run_openrouter_audit(_good_ep_dict(1, 5), None, api_key="")
        self.assertIsNone(res)

    def test_kaggle_render_only_without_groq_key_and_qa_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            q_root = tdp / "queue"
            u_dir = q_root / "SEM2-eee_U1"
            out_root = tdp / "out"
            u_out = out_root / "SEM2-eee_U1"
            (u_out / "_scripts").mkdir(parents=True)
            u_dir.mkdir(parents=True)

            _make_spine(5).save(u_out / "unit_spine.json")
            for i in range(1, 6):
                (u_out / "_scripts" / f"EP{i:02d}_script.json").write_text(
                    json.dumps(_good_ep_dict(i, 5)), encoding="utf-8"
                )

            # 1. Missing qa_report.json -> hard block (exit 1)
            with patch.object(kb, "load_secrets", return_value={"GROQ_API_KEY": ""}), \
                 patch.object(kb, "check_ffmpeg", return_value=(True, "ff", "fp", "ok")), \
                 patch.object(kb, "install_kokoro_tts", return_value=None):
                rc_missing = kb.main([
                    "--units", "SEM2-eee_U1", "--queue-dir", str(q_root),
                    "--output-dir", str(out_root), "--render-only",
                ])
            self.assertEqual(rc_missing, 1)

            # 2. FAIL qa_report.json -> hard block (exit 1)
            (u_out / "qa_report.json").write_text(json.dumps({"status": "FAIL"}), encoding="utf-8")
            with patch.object(kb, "load_secrets", return_value={"GROQ_API_KEY": ""}), \
                 patch.object(kb, "check_ffmpeg", return_value=(True, "ff", "fp", "ok")), \
                 patch.object(kb, "install_kokoro_tts", return_value=None):
                rc_fail = kb.main([
                    "--units", "SEM2-eee_U1", "--queue-dir", str(q_root),
                    "--output-dir", str(out_root), "--render-only",
                ])
            self.assertEqual(rc_fail, 1)

            # 3. PASS qa_report.json + empty GROQ_API_KEY -> succeeds with zero LLM calls
            (u_out / "qa_report.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
            def fake_pipeline(**kw):
                ep_n = kw["episode_plan"].ep_num
                self.assertIsNotNone(kw["pre_script"])
                mp4 = tdp / f"EP{ep_n:02d}.mp4"
                mp4.write_bytes(b"0" * 1024)
                return SimpleNamespace(
                    output_path=mp4, ep_num=ep_n, total_episodes=5, title=f"T{ep_n}",
                    duration_sec=300.0, size_mb=5.2, used_model="pre_script", isolation_warnings=[],
                )

            with patch.object(kb, "load_secrets", return_value={"GROQ_API_KEY": ""}), \
                 patch.object(kb, "check_ffmpeg", return_value=(True, "ff", "fp", "ok")), \
                 patch.object(kb, "install_kokoro_tts", return_value=None), \
                 patch.object(kb, "install_groq_only_router", side_effect=AssertionError("Must NOT install LLM router!")), \
                 patch.object(kb, "upload_to_r2_if_configured", return_value=False), \
                 patch.object(kb, "run_media_audit", return_value={"status": "PASS", "episode_count": 5, "expected_count": 5, "skip_r2": True, "warnings": [], "errors": [], "episodes": []}), \
                 patch.object(kb.pipeline, "run_episode_pipeline", side_effect=fake_pipeline):
                rc_pass = kb.main([
                    "--units", "SEM2-eee_U1", "--queue-dir", str(q_root),
                    "--output-dir", str(out_root), "--render-only",
                ])
            self.assertEqual(rc_pass, 0)


if __name__ == "__main__":
    unittest.main()
