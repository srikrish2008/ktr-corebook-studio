"""Post-render media & Cloudflare R2 sanity checker (0 LLM calls).

Provides:
  - check_mp4(path, max_mb=8.0, min_duration_s=480.0)
  - verify_r2_urls(manifest, timeout_s=10.0)
  - run_media_audit(unit, videos_dir, expected_eps, manifest=None, out_path=None, skip_r2=False)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _ffprobe_info(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Run ffprobe JSON probe on path. Returns (probe_dict, error_message)."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None, "ffprobe not found on PATH"

    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception as exc:
        return None, f"ffprobe failed to run: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:200]
        return None, f"ffprobe returned exit {proc.returncode}: {detail}"
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        return None, f"ffprobe returned invalid JSON: {exc}"
    if not isinstance(data, dict):
        return None, "ffprobe returned unexpected non-object JSON"
    return data, None


def check_mp4(
    path: Path | str,
    max_mb: float = 8.0,
    min_duration_s: float = 480.0,
) -> Dict[str, Any]:
    """
    Validate one MP4 file using ffprobe:
      - Exists, non-empty, size_mb <= max_mb
      - At least one valid video stream and one valid audio stream
      - Readable container metadata and duration_s >= min_duration_s
    """
    p = Path(path)
    errors: List[str] = []
    warnings: List[str] = []
    result: Dict[str, Any] = {
        "file": p.name,
        "path": str(p),
        "exists": p.exists(),
        "size_mb": 0.0,
        "duration_s": 0.0,
        "has_video": False,
        "has_audio": False,
        "status": "FAIL",
        "errors": errors,
        "warnings": warnings,
    }

    if not p.exists():
        errors.append(f"Missing MP4 file: {p}")
        return result

    size_bytes = p.stat().st_size
    size_mb = round(size_bytes / (1024 * 1024), 3)
    result["size_mb"] = size_mb
    if size_bytes <= 0:
        errors.append(f"Empty MP4 file (0 bytes): {p.name}")
        return result
    if size_mb > max_mb:
        errors.append(f"Oversized MP4 ({size_mb:.2f} MB > {max_mb:.2f} MB): {p.name}")

    probe, probe_err = _ffprobe_info(p)
    if probe is None:
        if probe_err and "not found on PATH" in probe_err:
            warnings.append(f"{probe_err}; stream/duration checks skipped for {p.name}")
            result["status"] = "PASS" if not errors else "FAIL"
            return result
        errors.append(f"Unreadable MP4 metadata for {p.name}: {probe_err}")
        return result

    streams = probe.get("streams") or []
    fmt = probe.get("format") or {}
    if not isinstance(fmt, dict) or not fmt:
        errors.append(f"Missing container format metadata in {p.name}")

    has_video = any(isinstance(s, dict) and s.get("codec_type") == "video" for s in streams)
    has_audio = any(isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams)
    result["has_video"] = has_video
    result["has_audio"] = has_audio

    if not has_video:
        errors.append(f"Missing video stream in {p.name}")
    if not has_audio:
        errors.append(f"Missing audio stream in {p.name}")

    dur_raw = fmt.get("duration") if isinstance(fmt, dict) else None
    if dur_raw is None:
        for s in streams:
            if isinstance(s, dict) and s.get("duration") is not None:
                dur_raw = s.get("duration")
                break
    try:
        duration_s = float(dur_raw) if dur_raw is not None else 0.0
    except (TypeError, ValueError):
        duration_s = 0.0
    result["duration_s"] = round(duration_s, 2)

    if duration_s < min_duration_s:
        errors.append(
            f"Truncated or too-short duration ({duration_s:.2f}s < {min_duration_s:.2f}s) in {p.name}"
        )

    result["status"] = "PASS" if not errors else "FAIL"
    return result


def _probe_url_status(url: str, timeout_s: float = 10.0) -> Tuple[Optional[int], Optional[str]]:
    """Issue HTTP HEAD, falling back to Range: bytes=0-0 GET only on HTTP 405."""
    req_head = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req_head, timeout=timeout_s) as resp:
            return int(getattr(resp, "status", resp.getcode())), None
    except urllib.error.HTTPError as exc:
        if exc.code != 405:
            return int(exc.code), f"HTTP {exc.code}"
    except Exception as exc:
        return None, str(exc)

    req_get = urllib.request.Request(url, method="GET", headers={"Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(req_get, timeout=timeout_s) as resp:
            return int(getattr(resp, "status", resp.getcode())), None
    except urllib.error.HTTPError as exc:
        return int(exc.code), f"HTTP {exc.code}"
    except Exception as exc:
        return None, str(exc)


def verify_r2_urls(
    manifest: Dict[str, Any],
    timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Verify every episode entry in manifest['videos'] has a reachable HTTP 200/206 r2_url."""
    errors: List[str] = []
    warnings: List[str] = []
    checks: List[Dict[str, Any]] = []

    videos = manifest.get("videos") if isinstance(manifest, dict) else []
    if not videos:
        errors.append("manifest.json contains no episode video entries to verify on R2.")
        return {"status": "FAIL", "errors": errors, "warnings": warnings, "urls": checks}

    for v in videos:
        ep_num = v.get("ep_num")
        ep_label = f"EP{int(ep_num):02d}" if isinstance(ep_num, int) or (isinstance(ep_num, str) and ep_num.isdigit()) else str(v.get("path") or "EP??")
        url = str(v.get("r2_url") or "").strip()
        if not url:
            errors.append(f"{ep_label}: empty r2_url in manifest.json")
            checks.append({"episode": ep_label, "r2_url": "", "http_status": None, "status": "FAIL"})
            continue

        if ".r2.dev" in url.lower():
            warnings.append(f"{ep_label}: r2_url uses *.r2.dev instead of a custom domain ({url})")

        code, err = _probe_url_status(url, timeout_s=timeout_s)
        ok = code in (200, 206)
        if not ok:
            reason = f"HTTP {code}" if code is not None else (err or "request failed")
            errors.append(f"{ep_label}: r2_url returned {reason} ({url})")
        checks.append({
            "episode": ep_label,
            "r2_url": url,
            "http_status": code,
            "status": "PASS" if ok else "FAIL",
        })

    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "warnings": warnings,
        "urls": checks,
    }


def _normalize_expected_eps(expected_eps: int | Sequence[int]) -> List[int]:
    if isinstance(expected_eps, int):
        return list(range(1, max(0, expected_eps) + 1))
    return sorted({int(x) for x in expected_eps if int(x) > 0})


def run_media_audit(
    unit: str,
    videos_dir: Path | str,
    expected_eps: int | Sequence[int],
    manifest: Optional[Dict[str, Any]] = None,
    out_path: Optional[Path | str] = None,
    skip_r2: bool = False,
    max_mb: float = 8.0,
    min_duration_s: float = 480.0,
    min_unit_duration_s: float = 2400.0,
    timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Audit rendered MP4s (contiguous EP01..EPN + ffprobe) and optionally verify R2 URLs."""
    vdir = Path(videos_dir)
    exp_list = _normalize_expected_eps(expected_eps)
    errors: List[str] = []
    warnings: List[str] = []
    ep_results: List[Dict[str, Any]] = []

    if not exp_list:
        errors.append(f"{unit}: expected_eps is empty.")

    present_count = 0
    for ep_num in exp_list:
        ep_id = f"EP{ep_num:02d}"
        mp4_path = vdir / f"{ep_id}.mp4"
        res = check_mp4(mp4_path, max_mb=max_mb, min_duration_s=min_duration_s)
        res["episode"] = ep_id
        res["ep_num"] = ep_num
        ep_results.append(res)
        if res["exists"]:
            present_count += 1
        errors.extend(f"{ep_id}: {e}" for e in res["errors"])
        warnings.extend(f"{ep_id}: {w}" for w in res["warnings"])

    if not skip_r2:
        if manifest is None:
            errors.append(f"{unit}: skip_r2=False but no manifest was provided for R2 URL verification.")
        else:
            r2_res = verify_r2_urls(manifest, timeout_s=timeout_s)
            errors.extend(r2_res["errors"])
            warnings.extend(r2_res["warnings"])
            url_map = {u["episode"]: u for u in r2_res["urls"]}
            for er in ep_results:
                uinfo = url_map.get(er["episode"])
                if uinfo is not None:
                    er["r2_url"] = uinfo["r2_url"]
                    er["r2_http_status"] = uinfo["http_status"]
                    if uinfo["status"] != "PASS":
                        er["status"] = "FAIL"

    total_duration_s = round(sum(float(er.get("duration_s", 0.0)) for er in ep_results), 2)
    probed_any = any(bool(er.get("has_video") or er.get("has_audio")) for er in ep_results)
    if min_unit_duration_s > 0 and probed_any and total_duration_s < min_unit_duration_s:
        errors.append(
            f"{unit}: Total unit duration {total_duration_s / 60.0:.2f} min below minimum "
            f"{min_unit_duration_s / 60.0:.2f} min ({total_duration_s:.1f}s < {min_unit_duration_s:.1f}s)."
        )

    report: Dict[str, Any] = {
        "unit": unit,
        "status": "PASS" if not errors else "FAIL",
        "episode_count": present_count,
        "expected_count": len(exp_list),
        "total_duration_s": total_duration_s,
        "total_duration_min": round(total_duration_s / 60.0, 2),
        "skip_r2": skip_r2,
        "warnings": warnings,
        "errors": errors,
        "episodes": ep_results,
    }

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
