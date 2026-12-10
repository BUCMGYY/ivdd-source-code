#!/usr/bin/env python3
"""Write the complete relative-path/size/mtime/SHA256 inventory for the delta package."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "DELTA_MANIFEST.tsv"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


rows = []
for path in sorted(ROOT.rglob("*")):
    if not path.is_file() or path == OUT:
        continue
    stat = path.stat()
    rows.append({
        "relative_path": path.relative_to(ROOT).as_posix(),
        "bytes": stat.st_size,
        "mtime_epoch_ns": stat.st_mtime_ns,
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": digest(path),
    })

with OUT.open("w", encoding="utf-8") as handle:
    handle.write("relative_path\tbytes\tmtime_epoch_ns\tmtime_utc\tsha256\n")
    for row in rows:
        handle.write("\t".join(str(row[key]) for key in (
            "relative_path", "bytes", "mtime_epoch_ns", "mtime_utc", "sha256")) + "\n")
print(f"DELTA_MANIFEST_DONE files={len(rows)} output={OUT}")
