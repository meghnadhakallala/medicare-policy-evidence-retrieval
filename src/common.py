"""Shared serialization, provenance and text helpers."""
from __future__ import annotations
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(value):
    if not isinstance(value, bytes):
        value = (value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)).encode()
    return hashlib.sha256(value).hexdigest()

def normalize(value):
    return re.sub(r"\s+", " ", value).strip()

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def find_evidence(text, quote):
    """Find a quote allowing whitespace changes only; return original character offsets."""
    pattern = r"\s+".join(re.escape(part) for part in quote.split())
    matches = list(re.finditer(pattern, text)) if pattern else []
    if not matches:
        raise ValueError(f"Evidence not found: {quote[:100]}")
    return matches[0].span()

def coverage(spans, start, end, original):
    """Fraction of reference non-whitespace characters covered by original spans."""
    required = {i for i in range(start, end) if not original[i].isspace()}
    if not required:
        return 0.0
    found = set()
    for left, right in spans:
        found.update(range(max(start, left), min(end, right)))
    return len(required.intersection(found)) / len(required)
