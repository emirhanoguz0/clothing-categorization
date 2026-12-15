"""EXP-018 generated-result allowlist and path containment."""
from __future__ import annotations

from pathlib import Path
import re
from urllib.parse import unquote

from .upload import InputError

RUN_ID_PATTERN = re.compile(r"live_photo_[0-9]{8}_[0-9]{6}_[0-9]{6}")
ALLOWED_STATIC = frozenset({".html", ".png", ".jpg", ".jpeg", ".json", ".csv"})
MIME = {".html": "text/html; charset=utf-8", ".png": "image/png",
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".json": "application/json; charset=utf-8",
        ".csv": "text/csv; charset=utf-8"}

def safe_result_path(root: Path, run_id: str, rest: str) -> Path:
    """Serve ONLY generated run outputs; never expose uploads or project files."""
    if not RUN_ID_PATTERN.fullmatch(run_id) or not rest or "\\" in rest or "\x00" in rest:
        raise InputError("Invalid run path")
    normalized = unquote(rest)
    if "\\" in normalized or "\x00" in normalized:
        raise InputError("Invalid path separator")
    relative = Path(normalized)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() not in ALLOWED_STATIC:
        raise InputError("Unsafe static path")
    # Only generated report assets are reachable, including the re-encoded photo preview.
    permitted = (
        (len(relative.parts) >= 2 and relative.parts[0] == "photo_dashboard_live" and
         relative.parts[1] == "index.html" and len(relative.parts) == 2)
        or (len(relative.parts) >= 3 and relative.parts[0] == "samples" and
            relative.parts[1] == "000" and (
                (len(relative.parts) == 3 and relative.parts[2] in {"overlay.png", "original.jpg"})
                or (len(relative.parts) == 4 and relative.parts[2] == "instances"
                    and relative.parts[3].startswith("instance_"))))
        or (len(relative.parts) == 2 and relative.parts[0] == "dinov2_batch_live" and
            relative.parts[1] in {
                "result.json", "summary.json", "common16_scores.csv", "dinov2_scores.csv",
                "gallery.html",
            })
    )
    if not permitted:
        raise InputError("Static file is outside public report allowlist")
    root = root.resolve()
    target = (root / run_id / relative).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise FileNotFoundError("Requested report file not present")
    if not target.is_relative_to((root / run_id).resolve()):
        raise InputError("Path escapes run")
    return target
