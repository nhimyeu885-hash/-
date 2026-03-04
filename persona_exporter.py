"""
Persona exporter for session-level persona snapshots.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _safe_session_id(session_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", (session_id or "").strip())
    return cleaned or "default"


def _session_dir(session_id: str, base_dir: str = "state/personas") -> Path:
    return Path(base_dir) / _safe_session_id(session_id)


def _build_export_payload(session_id: str, persona_data: Dict[str, Any]) -> Dict[str, Any]:
    now_iso = datetime.utcnow().isoformat()
    return {
        "session_id": session_id,
        "exported_at": now_iso,
        "persona": persona_data.get("profile", {}),
        "items": persona_data.get("items", []),
        "raw": persona_data,
    }


def export_persona_snapshot(session_id: str, persona_data: Dict[str, Any]) -> Dict[str, Any]:
    target_dir = _session_dir(session_id)
    target_dir.mkdir(parents=True, exist_ok=True)

    payload = _build_export_payload(session_id, persona_data)
    stamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")

    version_path = target_dir / f"persona-{stamp}.json"
    latest_path = target_dir / "latest.json"

    body = json.dumps(payload, ensure_ascii=False, indent=2)
    version_path.write_text(body, encoding="utf-8")
    latest_path.write_text(body, encoding="utf-8")

    return {
        "ok": True,
        "session_id": session_id,
        "latest_path": str(latest_path.as_posix()),
        "version_path": str(version_path.as_posix()),
        "exported_at": payload["exported_at"],
    }


def list_persona_files(session_id: str) -> List[Dict[str, Any]]:
    target_dir = _session_dir(session_id)
    if not target_dir.exists():
        return []

    items: List[Dict[str, Any]] = []
    for item in target_dir.glob("*.json"):
        stat = item.stat()
        items.append(
            {
                "name": item.name,
                "path": str(item.as_posix()),
                "size": stat.st_size,
                "updated_at": datetime.utcfromtimestamp(stat.st_mtime).isoformat(),
                "is_latest": item.name == "latest.json",
            }
        )
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return items


def load_latest_persona_file(session_id: str) -> Optional[Dict[str, Any]]:
    latest_path = _session_dir(session_id) / "latest.json"
    if not latest_path.exists():
        return None
    try:
        content = latest_path.read_text(encoding="utf-8")
        data = json.loads(content)
        return {
            "ok": True,
            "session_id": session_id,
            "path": str(latest_path.as_posix()),
            "data": data,
        }
    except Exception as e:
        return {
            "ok": False,
            "session_id": session_id,
            "path": str(latest_path.as_posix()),
            "error": str(e),
        }

