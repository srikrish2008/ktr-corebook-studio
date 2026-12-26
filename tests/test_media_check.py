"""Mocked unit tests for post-render media & R2 sanity checks (engine/media_check.py)."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from engine import media_check as mc


def _probe_payload(duration: float = 420.0, video: bool = True, audio: bool = True) -> dict:
    streams = []
    if video:
        streams.append({"codec_type": "video", "codec_name": "h264"})
    if audio:
        streams.append({"codec_type": "audio", "codec_name": "aac"})
    return {
        "streams": streams,
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": str(duration)},
    }


class _FakeHTTPResp:
    def __init__(self, status: int):
        self.status = status

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestMediaCheck(unittest.TestCase):
    def test_valid_mp4_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "EP01.mp4"
            mp4.write_bytes(b"X" * (2 * 1024 * 1024))  # 2 MB
            with patch.object(mc, "_ffprobe_info", return_value=(_probe_payload(480.0, True, True), None)):
                res = mc.check_mp4(mp4)
            self.assertEqual(res["status"], "PASS", res["errors"])
            self.assertTrue(res["has_video"] and res["has_audio"])
            self.assertEqual(res["duration_s"], 480.0)

    def test_short_mp4_under_8min_and_unit_under_40min_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td) / "videos"
            vdir.mkdir()
            for ep_n in range(1, 6):
                (vdir / f"EP{ep_n:02d}.mp4").write_bytes(b"X" * 2048)
            # 300s (5 min) < 480s default & 1500s (25 min) < 2400s unit default
            with patch.object(mc, "_ffprobe_info", return_value=(_probe_payload(300.0, True, True), None)):
                res = mc.check_mp4(vdir / "EP01.mp4")
                self.assertEqual(res["status"], "FAIL")
                self.assertTrue(any("480.00s" in e for e in res["errors"]), res["errors"])
                rep = mc.run_media_audit("SEM2-eee_U1", vdir, expected_eps=5, skip_r2=True)
                self.assertEqual(rep["status"], "FAIL")
                self.assertTrue(any("40.00 min" in e for e in rep["errors"]), rep["errors"])

    def test_oversized_mp4_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "EP01.mp4"
            mp4.write_bytes(b"X" * (9 * 1024 * 1024))  # 9 MB > 8 MB
            with patch.object(mc, "_ffprobe_info", return_value=(_probe_payload(480.0, True, True), None)):
                res = mc.check_mp4(mp4, max_mb=8.0)
            self.assertEqual(res["status"], "FAIL")
            self.assertTrue(any("Oversized" in e for e in res["errors"]), res["errors"])

    def test_missing_audio_or_truncated_duration_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "EP01.mp4"
            mp4.write_bytes(b"X" * 1024)
            with patch.object(mc, "_ffprobe_info", return_value=(_probe_payload(300.0, True, False), None)):
                res_no_audio = mc.check_mp4(mp4)
            self.assertEqual(res_no_audio["status"], "FAIL")
            self.assertTrue(any("audio stream" in e for e in res_no_audio["errors"]), res_no_audio["errors"])

            with patch.object(mc, "_ffprobe_info", return_value=(_probe_payload(8.5, True, True), None)):
                res_short = mc.check_mp4(mp4, min_duration_s=15.0)
            self.assertEqual(res_short["status"], "FAIL")
            self.assertTrue(any("duration" in e.lower() for e in res_short["errors"]), res_short["errors"])

    def test_missing_episode_fails_run_media_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td) / "videos"
            vdir.mkdir()
            for ep_n in (1, 2, 4):  # EP03 missing!
                (vdir / f"EP{ep_n:02d}.mp4").write_bytes(b"X" * 2048)
            out_json = Path(td) / "media_report.json"
            with patch.object(mc, "_ffprobe_info", return_value=(_probe_payload(200.0, True, True), None)):
                rep = mc.run_media_audit(
                    "SEM2-eee_U1", vdir, expected_eps=4, out_path=out_json, skip_r2=True
                )
            self.assertEqual(rep["status"], "FAIL")
            self.assertEqual(rep["episode_count"], 3)
            self.assertEqual(rep["expected_count"], 4)
            self.assertTrue(any("EP03" in e for e in rep["errors"]), rep["errors"])
            self.assertTrue(out_json.exists())

    def test_verify_r2_urls_200_404_empty_and_r2dev_warning(self) -> None:
        # 200 on custom domain -> PASS, no warnings
        manifest_ok = {
            "videos": [
                {"ep_num": 1, "r2_url": "https://cdn.ktrcorebook.com/SEM2/eee/U1/videos/EP01.mp4"},
            ]
        }
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(200)):
            r_ok = mc.verify_r2_urls(manifest_ok)
        self.assertEqual(r_ok["status"], "PASS")
        self.assertEqual(r_ok["warnings"], [])

        # .r2.dev with 405 HEAD -> Range GET 206 -> PASS with warning
        manifest_r2dev = {
            "videos": [
                {"ep_num": 1, "r2_url": "https://pub-123.r2.dev/SEM2/eee/U1/videos/EP01.mp4"},
            ]
        }
        def _fake_405_then_206(req, timeout=10.0):
            if req.get_method() == "HEAD":
                raise urllib.error.HTTPError(req.full_url, 405, "Method Not Allowed", {}, None)
            return _FakeHTTPResp(206)

        with patch("urllib.request.urlopen", side_effect=_fake_405_then_206):
            r_dev = mc.verify_r2_urls(manifest_r2dev)
        self.assertEqual(r_dev["status"], "PASS", r_dev["errors"])
        self.assertTrue(any(".r2.dev" in w for w in r_dev["warnings"]), r_dev["warnings"])

        # 404 & empty URL -> FAIL
        manifest_bad = {
            "videos": [
                {"ep_num": 1, "r2_url": "https://cdn.ktrcorebook.com/missing.mp4"},
                {"ep_num": 2, "r2_url": ""},
            ]
        }
        def _fake_404(req, timeout=10.0):
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

        with patch("urllib.request.urlopen", side_effect=_fake_404):
            r_bad = mc.verify_r2_urls(manifest_bad)
        self.assertEqual(r_bad["status"], "FAIL")
        self.assertEqual(len(r_bad["errors"]), 2, r_bad["errors"])


if __name__ == "__main__":
    unittest.main()
