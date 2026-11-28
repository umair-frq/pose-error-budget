"""Writing result tables as CSV."""

import csv
from pathlib import Path


def write_csv(path: Path, rows: list[dict], digits: int = 6) -> None:
    """Write rows (dicts) to a CSV file; floats are rounded to `digits` decimals and the columns are the keys in order of first appearance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows([{k: round(v, digits) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
