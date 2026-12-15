"""Merge the shards of compare_diffuserecon.py into one per-volume CSV, summary table and JSON.

    python scripts/evaluation/merge_diffuserecon_shards.py logs/<run>/last.ckpt [--output-dir DIR]

Looks in <run dir>/eval (or --output-dir) for `diffuserecon_*_shard<i>of<n>_per_volume.csv`, merges every
complete set of shards, and refuses overlapping or missing volumes.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from scripts.evaluation.compare_diffuserecon import summarize
from src.utils.checkpoint import run_dir_of

PATTERN = re.compile(r"^(?P<stem>.+)_shard(?P<index>\d+)of(?P<count>\d+)_per_volume\.csv$")
NUMERIC = ("acceleration", "center_fraction", "slices", "MSE", "NMSE", "PSNR", "SSIM")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Default: <run dir>/eval")
    args = parser.parse_args()
    directory = args.output_dir or run_dir_of(args.checkpoint) / "eval"

    sets = defaultdict(dict)
    for path in sorted(directory.glob("diffuserecon_*_per_volume.csv")):
        match = PATTERN.match(path.name)
        if match:
            sets[(match["stem"], int(match["count"]))][int(match["index"])] = path
    if not sets:
        raise SystemExit(f"No shard CSVs found in {directory}")
    for (stem, count), shards in sets.items():
        if sorted(shards) != list(range(count)):
            raise SystemExit(f"{stem}: found shards {sorted(shards)} of {count}")
        rows, seen = [], set()
        for path in shards.values():
            with path.open() as handle:
                for row in csv.DictReader(handle):
                    key = (row["filename"], row["acceleration"], row["estimate"])
                    if key in seen:
                        raise SystemExit(f"{stem}: {key} appears in more than one shard")
                    seen.add(key)
                    rows.append({**row, **{name: (int(row[name]) if name in ("acceleration", "slices")
                                                  else float(row[name])) for name in NUMERIC}})
        accelerations = sorted({row["acceleration"] for row in rows})
        estimates = list(dict.fromkeys(row["estimate"] for row in rows))
        print(f"\n== {stem}: {len({row['filename'] for row in rows})} volumes from {count} shards ==")
        summary = summarize(rows, accelerations, estimates)
        with (directory / f"{stem}_per_volume.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        meta = json.loads((directory / f"{stem}_shard0of{count}.json").read_text())
        meta.update(shard=f"merged {count}", num_volumes=len({row["filename"] for row in rows}), summary=summary)
        meta["timing"] = {"per_shard": [json.loads((directory / f"{stem}_shard{i}of{count}.json").read_text())["timing"]
                                        for i in range(count)]}
        (directory / f"{stem}.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        print(f"Wrote {directory / stem}.json and _per_volume.csv")


if __name__ == "__main__":
    main()
