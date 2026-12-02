"""Inventory the raw V4 result tree for archival deposition.

Produces one CSV row per file with relative path, size, SHA-256 and a tier
label. It never writes into the source tree.

Usage:
    python scripts/make_raw_manifest.py --results-root <path-to-results-dir>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "RAW_TRACE_MANIFEST.csv"

TRACE_SUFFIXES = {".json", ".jsonl"}
WEIGHT_SUFFIXES = {".pt"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tier_of(path: Path) -> str:
    name = path.name
    if path.suffix in WEIGHT_SUFFIXES:
        return "weight"
    if name == "BUDGET_LEDGER.jsonl":
        return "budget_ledger"
    if name in {"RUN_METADATA.json", "FINAL_RECEIPT.json", "RECALCULATED_SUMMARY.json"}:
        return "receipt"
    if path.suffix in TRACE_SUFFIXES:
        return "trace"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--out", default=str(DEFAULT_OUT), type=Path)
    args = parser.parse_args()

    results = args.results_root.resolve()
    if not results.exists():
        print(f"results root not found: {results}")
        return 2

    rows = []
    totals = {}
    for path in sorted(results.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(results)).replace("\\", "/")
        digest = sha256_file(path)
        size = path.stat().st_size
        tier = tier_of(path)
        rows.append({"relative_path": rel, "bytes": size, "sha256": digest, "tier": tier})
        totals[tier] = totals.get(tier, 0) + size

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "bytes", "sha256", "tier"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"files={len(rows)} total_bytes={sum(r['bytes'] for r in rows)}")
    for tier, size in sorted(totals.items(), key=lambda item: -item[1]):
        print(f"  {tier}: {size/1e6:.1f} MB")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
