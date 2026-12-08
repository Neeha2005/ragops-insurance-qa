"""Download the UBL Insurers policy-wording snapshot into data/raw.

Usage:  python scripts/download_dataset.py
(The ingest-bootstrap container does the same automatically on startup.)
"""
import json
import pathlib
import urllib.request

root = pathlib.Path(__file__).resolve().parents[1]
manifest = json.loads((root / "data" / "dataset.json").read_text())
out = root / "data" / "raw"
out.mkdir(parents=True, exist_ok=True)
for d in manifest["documents"]:
    dst = out / d["file"]
    if dst.exists() and dst.stat().st_size > 0:
        print("exists  ", dst.name)
        continue
    req = urllib.request.Request(d["url"], headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        dst.write_bytes(r.read())
    print("fetched ", dst.name, dst.stat().st_size, "bytes")
