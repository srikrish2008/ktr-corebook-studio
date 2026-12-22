"""manifest.json lifecycle manager & optional Cloudflare R2 S3-compatible uploader."""

from __future__ import annotations

import json
import mimetypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import get_r2_config, is_r2_configured, sanitize_code, sanitize_semester, normalize_unit

StatusCallback = Optional[Callable[[str], None]]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 3) if path.exists() else 0.0


def load_or_init_manifest(
    bundle_root: Path,
    semester: str,
    subject_code: str,
    unit_value: str | int,
    unit_title: str = "",
    locked_high_model: str = "",
    total_episodes: int = 0,
    ai_synthesized_gaps: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Load existing manifest.json or initialize a fresh R2-ready bundle manifest."""
    bundle_root = Path(bundle_root)
    manifest_path = bundle_root / "manifest.json"
    sem = sanitize_semester(semester)
    subj = sanitize_code(subject_code)
    _, unit_tag = normalize_unit(unit_value)

    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    else:
        data = {}

    data.setdefault("schema_version", "1.0")
    data["semester"] = sem
    data["subject_code"] = subj
    data["unit"] = unit_tag
    data["r2_prefix"] = f"{sem}/{subj}/{unit_tag}"
    if unit_title:
        data["unit_title"] = unit_title
    if locked_high_model:
        data["locked_high_model"] = locked_high_model
    if total_episodes:
        data["total_episodes"] = int(total_episodes)
    if ai_synthesized_gaps is not None:
        data["ai_synthesized_gaps"] = ai_synthesized_gaps
    data.setdefault("ai_synthesized_gaps", [])
    data.setdefault("videos", [])
    data.setdefault(
        "assets",
        {
            "unit_spine": {"tier": "CORE", "model_tier": "HIGH", "status": "pending", "files": []},
            "lectures": {"tier": "PRO", "model_tier": "HIGH", "status": "pending", "files": []},
            "mastery_notes": {"tier": "PRO", "model_tier": "HIGH", "status": "pending", "files": []},
            "quick_notes_3p": {"tier": "PRO", "model_tier": "MEDIUM", "status": "pending", "files": []},
            "question_bank": {"tier": "PRO", "model_tier": "MEDIUM", "status": "pending", "files": []},
            "pyq_vault": {"tier": "PRO", "model_tier": "HIGH", "status": "pending", "files": []},
            "model_sweep": {"tier": "PRO", "model_tier": "LOW", "status": "pending", "files": []},
            "short_notes": {"tier": "PLUS", "model_tier": "LOW", "status": "pending", "files": []},
            "formulas": {"tier": "PLUS", "model_tier": "LOW", "status": "pending", "files": []},
            "flashcards": {"tier": "PLUS", "model_tier": "LOW", "status": "pending", "files": []},
        },
    )
    data["updated_at"] = _utc_now_iso()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _rel_path(bundle_root: Path, file_path: Path) -> str:
    try:
        return file_path.resolve().relative_to(bundle_root.resolve()).as_posix()
    except Exception:
        return file_path.name


def update_manifest_asset(
    bundle_root: Path,
    asset_key: str,
    files: List[Path],
    model_used: str,
    status: str = "done",
    tier: Optional[str] = None,
    model_tier: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Record a completed asset's relative paths, sizes, model used, and metadata in manifest.json."""
    bundle_root = Path(bundle_root)
    manifest_path = bundle_root / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"assets": {}, "videos": []}
    assets = data.setdefault("assets", {})
    entry = assets.setdefault(asset_key, {})
    if tier:
        entry["tier"] = tier
    if model_tier:
        entry["model_tier"] = model_tier
    entry["status"] = status
    entry["model_used"] = model_used
    entry["updated_at"] = _utc_now_iso()
    entry["files"] = [
        {
            "path": _rel_path(bundle_root, f),
            "size_mb": _file_size_mb(f),
            "r2_url": _build_public_url(data.get("r2_prefix", ""), _rel_path(bundle_root, f)),
        }
        for f in files
        if f is not None
    ]
    if extra:
        entry.update(extra)
    data["updated_at"] = _utc_now_iso()
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def update_manifest_video(
    bundle_root: Path,
    ep_num: int,
    total_episodes: int,
    title: str,
    duration_sec: float,
    size_mb: float,
    model_used: str,
    video_path: Path,
    source: str = "pdf",
    isolation_warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Upsert one episode video entry in manifest.json and refresh the lectures asset summary."""
    bundle_root = Path(bundle_root)
    manifest_path = bundle_root / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"assets": {}, "videos": []}
    data["total_episodes"] = int(total_episodes)

    rel = _rel_path(bundle_root, video_path)
    videos: List[Dict[str, Any]] = [v for v in data.get("videos", []) if int(v.get("ep_num", -1)) != int(ep_num)]
    videos.append(
        {
            "ep_num": int(ep_num),
            "title": title,
            "path": rel,
            "r2_url": _build_public_url(data.get("r2_prefix", ""), rel),
            "duration_sec": round(float(duration_sec), 2),
            "size_mb": round(float(size_mb), 3),
            "model_used": model_used,
            "source": source,
            "isolation_warnings": list(isolation_warnings or []),
            "updated_at": _utc_now_iso(),
        }
    )
    videos.sort(key=lambda v: int(v["ep_num"]))
    data["videos"] = videos

    lec = data.setdefault("assets", {}).setdefault("lectures", {"tier": "PRO", "model_tier": "HIGH"})
    lec["status"] = "done" if len(videos) >= total_episodes else "partial"
    lec["completed_count"] = len(videos)
    lec["total_count"] = int(total_episodes)
    lec["model_used"] = model_used
    lec["files"] = [{"path": v["path"], "size_mb": v["size_mb"], "r2_url": v["r2_url"]} for v in videos]
    lec["updated_at"] = _utc_now_iso()

    data["updated_at"] = _utc_now_iso()
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _build_public_url(r2_prefix: str, rel_path: str) -> str:
    base = get_r2_config().get("public_base_url", "")
    if not base:
        return ""
    return f"{base}/{r2_prefix}/{rel_path}".replace("//", "/").replace(":/", "://")


def _guess_content_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".pdf":
        return "application/pdf"
    if ext == ".json":
        return "application/json"
    ctype, _ = mimetypes.guess_type(str(path))
    return ctype or "application/octet-stream"


def upload_bundle_to_r2(
    bundle_root: Path,
    status_cb: StatusCallback = None,
) -> Dict[str, Any]:
    """Upload the complete output/{SEM}/{SUBJ}/{UNIT}/ folder to Cloudflare R2 via boto3."""
    if not is_r2_configured():
        raise RuntimeError(
            "Cloudflare R2 credentials are not configured in .env. "
            "Set R2_ENDPOINT_URL, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and R2_BUCKET_NAME."
        )
    import boto3

    cfg = get_r2_config()
    bundle_root = Path(bundle_root).resolve()
    manifest_path = bundle_root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {bundle_root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prefix = (manifest.get("r2_prefix") or bundle_root.name).strip("/")

    s3 = boto3.client(
        "s3",
        endpoint_url=cfg["endpoint_url"],
        aws_access_key_id=cfg["access_key_id"],
        aws_secret_access_key=cfg["secret_access_key"],
        region_name="auto",
    )

    files_to_upload = [
        p for p in sorted(bundle_root.rglob("*"))
        if p.is_file() and "_scripts" not in p.parts
    ]
    uploaded: List[str] = []
    for idx, fpath in enumerate(files_to_upload, start=1):
        rel = fpath.relative_to(bundle_root).as_posix()
        key = f"{prefix}/{rel}"
        if status_cb:
            status_cb(f"Uploading {idx}/{len(files_to_upload)}: {key}")
        s3.upload_file(
            str(fpath),
            cfg["bucket_name"],
            key,
            ExtraArgs={"ContentType": _guess_content_type(fpath)},
        )
        uploaded.append(key)

    return {"bucket": cfg["bucket_name"], "prefix": prefix, "uploaded_count": len(uploaded), "keys": uploaded}
