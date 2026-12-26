"""Unit tests for the deterministic 0-LLM QA gate (engine/qa_gate.py)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from functools import partial

from engine.qa_gate import audit_episode as _raw_audit_episode, audit_unit as _raw_audit_unit

audit_episode = partial(_raw_audit_episode, strict_length=False)
audit_unit = partial(_raw_audit_unit, strict_length=False)

INVARIANTS_PATH = Path(__file__).resolve().parent.parent / "queue" / "SEM2-eee_U1" / "invariants.json"
PYQ_PATH = Path(__file__).resolve().parent.parent / "queue" / "SEM2-eee_U1" / "pyq_bank.json"


def _make_ep(ep_num: int, total: int, title: str, beats: list[dict], **extra) -> dict:
    ep = {
        "ep_num": ep_num,
        "total_episodes": total,
        "episode_label": f"VIDEO {ep_num} OF {total}",
        "title": title,
        "course_code": "26EEE1001T",
        "regulation": "R2026",
        "boards": [
            {
                "board_num": 1,
                "title": title,
                "beats": beats,
            }
        ],
    }
    ep.update(extra)
    return ep


def _valid_6ep_unit() -> list[dict]:
    return [
        _make_ep(1, 6, "DC Sources & Kirchhoff Laws", [
            {
                "beat_num": 1,
                "text": "Source transformation: Vs = Is * R, ideal and practical DC source.",
                "narration": "A practical current source transforms using Vs equals Is times R for any DC circuit.",
            },
            {
                "beat_num": 2,
                "text": "KCL at node, KVL around closed loop, current division.",
                "narration": "Apply Kirchhoff's current law at every node and Kirchhoff's voltage law around loops.",
            },
        ], calculations=[{"expr": "4 * 12", "expected": 48}]),
        _make_ep(2, 6, "Network Reduction Techniques", [
            {
                "beat_num": 1,
                "text": "Series-parallel equivalent resistance Req: 20 Ω || 5 Ω = 4 Ω.",
                "narration": "Parallel reduction gives Req equal to 4 ohms, smaller than both branch resistors.",
            },
        ], calculations=[{"expr": "parallel(20, 5)", "expected": 4}]),
        _make_ep(3, 6, "Mesh & Nodal Analysis Practice", [
            {
                "beat_num": 1,
                "text": "Mesh analysis, nodal analysis, reference node, supernode.",
                "narration": "We solve DC networks using mesh and nodal practice with a clean reference node.",
            },
        ]),
        _make_ep(4, 6, "AC Sine Wave & Rectified Factors", [
            {
                "beat_num": 1,
                "text": "Sine wave RMS value, average value, form factor, peak factor.",
                "narration": "For a half-wave rectifier with Vm = 10 V, Vavg = 3.18 V and Vrms = 5 V.",
            },
            {
                "beat_num": 2,
                "text": "Full-wave rectifier has higher average value and 81.2% max efficiency.",
                "narration": "Full-wave rectified sine delivers twice the DC average of the half-wave case.",
            },
        ], calculations=[{"expr": "10 / pi", "expected": 3.1831}]),
        _make_ep(5, 6, "Pure R, L, C & Series RLC Circuits", [
            {
                "beat_num": 1,
                "text": "Pure R, pure L (XL), pure C (XC), phase angle.",
                "narration": "In pure L current lags voltage by 90 degrees with inductive reactance XL.",
            },
            {
                "beat_num": 2,
                "text": "RLC series impedance Z, power factor, phasor diagram, power triangle.",
                "narration": "Real power and power factor measurement with a wattmeter apply to single phase AC.",
            },
        ]),
        _make_ep(6, 6, "Three-Phase Star & Delta Systems", [
            {
                "beat_num": 1,
                "text": "Star (Y): VL = sqrt(3) * Vph, IL = Iph. Delta: VL = Vph, IL = sqrt(3) * Iph.",
                "narration": "Balanced three-phase winding connections relate line voltage and phase current cleanly.",
            },
        ], calculations=[{"expr": "415 / sqrt(3)", "expected": 239.6}]),
    ]


class TestQAGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.invariants = json.loads(INVARIANTS_PATH.read_text(encoding="utf-8"))
        cls.pyq_bank = json.loads(PYQ_PATH.read_text(encoding="utf-8"))

    def _write_unit(self, tmp_dir: str, eps: list[dict]) -> Path:
        sdir = Path(tmp_dir) / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        for ep in eps:
            (sdir / f"EP{ep['ep_num']:02d}_script.json").write_text(json.dumps(ep), encoding="utf-8")
        return sdir

    def test_valid_unit_passes_strict_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sdir = self._write_unit(td, _valid_6ep_unit())
            out_rep = Path(td) / "qa_report.json"
            rep = audit_unit("SEM2-eee_U1", sdir, out_path=out_rep)
            self.assertEqual(rep["mode"], "strict")
            self.assertEqual(rep["status"], "PASS", rep["errors"])
            self.assertEqual(rep["episode_count"], 6)
            self.assertEqual(len(rep["session_coverage"]), 9)
            self.assertTrue(all(v["covered_by"] for v in rep["session_coverage"].values()))
            self.assertTrue(out_rep.exists())

    def test_generic_mode_without_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sdir = self._write_unit(td, _valid_6ep_unit())
            rep = audit_unit("SEM2-unknown_U9", sdir, queue_root=td)
            self.assertEqual(rep["mode"], "generic")
            self.assertEqual(rep["status"], "PASS", rep["errors"])
            self.assertTrue(any("generic mode" in w["message"].lower() for w in rep["warnings"]))

    def test_fail_source_transformation_4A_parallel_12ohm_8V(self) -> None:
        ep = _make_ep(1, 6, "Source Transform", [{
            "beat_num": 1,
            "text": "4 A in parallel with 12 Ω yields 8 V.",
            "narration": "Converting a 4 A current source in parallel with 12 Ω gives 8 V.",
        }])
        res = audit_episode(ep, invariants=self.invariants, pyq_bank=self.pyq_bank)
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(any(e["check"] == "math_check" and "48" in e["message"] for e in res["errors"]), res["errors"])

    def test_fail_parallel_resistance_20_and_5(self) -> None:
        ep = _make_ep(2, 6, "Parallel Reduction", [{
            "beat_num": 1,
            "text": "20 Ω || 5 Ω = 3.33 Ω",
            "narration": "Combine 20 ohms in parallel with 5 ohms to get the equivalent value.",
        }])
        res = audit_episode(ep, invariants=self.invariants, pyq_bank=self.pyq_bank)
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(any(e["check"] == "math_check" and "4" in e["message"] for e in res["errors"]), res["errors"])

    def test_fail_half_wave_wrong_vavg_and_48_2_efficiency(self) -> None:
        ep = _make_ep(4, 6, "Half-Wave Rectifier", [{
            "beat_num": 1,
            "text": "Half-wave rectifier: Vm = 10 V, Vavg = 6.37 V, max efficiency = 48.2%.",
            "narration": "For a half-wave rectified sine with 10 V peak, Vavg = 6.37 V and efficiency is 48.2%.",
        }])
        res = audit_episode(ep, invariants=self.invariants, pyq_bank=self.pyq_bank)
        self.assertEqual(res["status"], "FAIL")
        checks = [e["check"] for e in res["errors"]]
        self.assertIn("math_check", checks, res["errors"])
        self.assertTrue(any("48.2%" in e["message"] for e in res["errors"]), res["errors"])
        self.assertTrue(any(c.startswith("banned_confusion:") for c in checks), res["errors"])

    def test_fail_star_wrong_iph_formula(self) -> None:
        ep = _make_ep(6, 6, "Star (Y) Connection", [{
            "beat_num": 1,
            "text": "For star (Y) connection: Iph = IL / sqrt(3).",
            "narration": "In a star connected load, Iph = IL / sqrt(3).",
        }])
        res = audit_episode(ep, invariants=self.invariants, pyq_bank=self.pyq_bank)
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(
            any(e["check"] == "banned_confusion:star_current_relation" for e in res["errors"]),
            res["errors"],
        )

    def test_fail_wrong_regulation_R2027(self) -> None:
        ep = _make_ep(1, 6, "Unit Intro", [{
            "beat_num": 1,
            "text": "KTR Corebook R2027 Sem 2 Electric Circuits.",
            "narration": "Welcome to our R2027 syllabus walkthrough.",
        }])
        res = audit_episode(ep, invariants=self.invariants, pyq_bank=self.pyq_bank)
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(
            any(e["check"] == "banned_token" and "R2027" in e["message"] for e in res["errors"]),
            res["errors"],
        )

    def test_fail_repeated_sentence_3x(self) -> None:
        ep = _make_ep(1, 6, "Summary Repeat", [{
            "beat_num": 1,
            "text": "Key concept summary.",
            "narration": "Key concept summary. Key concept summary. Key concept summary.",
        }])
        res = audit_episode(ep, invariants=self.invariants, pyq_bank=self.pyq_bank)
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(
            any(e["check"] == "tts_linter" and "Repeated sentence" in e["message"] for e in res["errors"]),
            res["errors"],
        )

    def test_fail_missing_syllabus_sessions_s6_s7(self) -> None:
        eps = _valid_6ep_unit()
        # Drop S6 & S7 content from EP05 while keeping S9 wattmeter/single phase AC
        eps[4]["title"] = "Single-Phase Measurement Practice"
        eps[4]["boards"][0]["title"] = "Single-Phase Measurement Practice"
        eps[4]["boards"][0]["beats"] = [{
            "beat_num": 1,
            "text": "Measurement of power using wattmeter in single phase AC.",
            "narration": "Use a wattmeter for single phase AC power measurement.",
        }]
        with tempfile.TemporaryDirectory() as td:
            sdir = self._write_unit(td, eps)
            rep = audit_unit("SEM2-eee_U1", sdir)
            self.assertEqual(rep["status"], "FAIL")
            cov_errs = [e for e in rep["errors"] if e["check"] == "syllabus_coverage"]
            missing_fields = {e["field"] for e in cov_errs}
            self.assertIn("sessions.S6", missing_fields, cov_errs)
            self.assertIn("sessions.S7", missing_fields, cov_errs)

    def test_fail_self_reference_and_episode_gap(self) -> None:
        # Case A: EP01..EP05 while narration says "of 6"
        eps_five = _valid_6ep_unit()[:5]
        for ep in eps_five:
            ep["total_episodes"] = 6
            ep["episode_label"] = f"VIDEO {ep['ep_num']} OF 6"
        with tempfile.TemporaryDirectory() as td:
            sdir = self._write_unit(td, eps_five)
            rep = audit_unit("SEM2-eee_U1", sdir)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(
                any(e["check"] == "episode_sequence" and "of 6" in e["message"].lower() for e in rep["errors"]),
                rep["errors"],
            )

        # Case B: Gap EP01, EP02, EP04
        eps_gap = [
            _valid_6ep_unit()[0],
            _valid_6ep_unit()[1],
            _make_ep(4, 3, "Gap Test", [{
                "beat_num": 1,
                "text": "Some valid note text here.",
                "narration": "This episode intentionally skips episode three.",
            }]),
        ]
        with tempfile.TemporaryDirectory() as td:
            sdir = self._write_unit(td, eps_gap)
            rep = audit_unit("SEM2-eee_U1", sdir)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(
                any(e["check"] == "episode_sequence" and "contiguous" in e["message"].lower() for e in rep["errors"]),
                rep["errors"],
            )

    def test_fail_short_episode_and_short_unit_when_strict_length_enabled(self) -> None:
        ep = _make_ep(1, 6, "Too Short Episode", [{
            "beat_num": 1,
            "text": "Short bullet.",
            "narration": "This narration is far too short for a paid lecture episode.",
        }])
        res = _raw_audit_episode(ep, invariants=self.invariants, pyq_bank=self.pyq_bank)
        self.assertEqual(res["status"], "FAIL")
        fields = {e["field"] for e in res["errors"] if e["check"] == "episode_length"}
        self.assertIn("narration_words", fields, res["errors"])
        self.assertIn("boards", fields, res["errors"])
        self.assertIn("beats", fields, res["errors"])

        with tempfile.TemporaryDirectory() as td:
            sdir = self._write_unit(td, _valid_6ep_unit())
            rep = _raw_audit_unit("SEM2-eee_U1", sdir)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(
                any(e["check"] == "episode_length" and e["field"] == "unit_total_words" for e in rep["errors"]),
                rep["errors"],
            )


if __name__ == "__main__":
    unittest.main()
