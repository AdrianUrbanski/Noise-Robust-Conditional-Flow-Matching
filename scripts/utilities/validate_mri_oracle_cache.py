"""Validate every manifest slice's oracle covariance without modifying the cache.

This checks completeness, source/checkpoint/scientific provenance, finite PSD
values, raw per-real-channel units and sigma summaries. It does not measure
accuracy against an unavailable clean MRI target.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import torch

from scripts.utilities.precompute_mri_oracle_covariance import (
    record_provenance, select_slices, source_identity,
)
from scripts.utilities.precompute_mri_oracle_covariance_fast import (
    cache_is_compatible, scientific_settings,
)
from src.datasets.mri_oracle_covariance import load_oracle_covariance_metadata


EXAMPLE_LIMIT = 20
_WORKER_CONFIG = None


def _worker_init(config: dict) -> None:
    global _WORKER_CONFIG
    _WORKER_CONFIG = config
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _range(values) -> dict:
    values = list(values)
    return {"min": min(values) if values else None, "max": max(values) if values else None}


def _validate_volume(volume: dict, config: dict | None = None) -> dict:
    config = _WORKER_CONFIG if config is None else config
    if config is None:
        raise RuntimeError("Missing validation configuration")
    filename, count = volume["filename"], int(volume["num_slices"])
    directory = Path(config["cache_dir"]) / filename
    available = {path.name for path in directory.glob("slice_*.pt") if path.is_file()}
    expected_names = {f"slice_{index:05d}.pt" for index in range(count)}
    result = {"filename": filename, "expected_slices": count, "present_slices": 0,
              "valid_slices": 0, "missing_slices": 0, "invalid_slices": 0,
              "unexpected_records": len(available - expected_names),
              "zero_sigma_slices": 0, "missing_examples": [], "invalid_examples": []}
    raw_sigmas, normalized_sigmas = [], []
    source = None
    source_error = None
    try:
        source = source_identity(Path(config["data_root"]) / filename)
    except (OSError, ValueError) as error:
        source_error = f"Source identity unavailable: {type(error).__name__}: {error}"
    for index in range(count):
        path = directory / f"slice_{index:05d}.pt"
        if path.name not in available:
            result["missing_slices"] += 1
            if len(result["missing_examples"]) < EXAMPLE_LIMIT:
                result["missing_examples"].append(str(path))
            continue
        result["present_slices"] += 1
        try:
            if source_error is not None:
                raise ValueError(source_error)
            expected = {
                **record_provenance(source, index, config["checkpoint"], config["scientific_settings"]),
                "manifest": config["manifest"],
            }
            if not cache_is_compatible(path, expected):
                raise ValueError("Record disappeared during validation")
            # Compatibility includes validated legacy settings, so a second
            # exact settings equality check would incorrectly reject old files.
            record = load_oracle_covariance_metadata(path)
            sigma = float(record["sigma_image_raw"])
            if not math.isfinite(sigma) or sigma < 0:
                raise ValueError("Marginal raw sigma must be finite and nonnegative")
            scales = [float(item["scale"]) for item in record["provenance"]["calibration"]]
            if not scales or any(not math.isfinite(scale) or scale <= 0 for scale in scales):
                raise ValueError("Calibration scales must be finite and positive")
            normalized = [sigma / scale for scale in scales]
            if any(not math.isfinite(value) for value in normalized):
                raise ValueError("Normalized marginal sigma overflowed")
            scalar_variance = record["provenance"].get("oracle_scalar_variance_raw")
            if scalar_variance is not None and (not isinstance(scalar_variance, (int, float))
                    or not math.isfinite(scalar_variance) or scalar_variance < 0):
                raise ValueError("Scalar comparator raw variance must be finite and nonnegative")
        except Exception as error:
            result["invalid_slices"] += 1
            if len(result["invalid_examples"]) < EXAMPLE_LIMIT:
                result["invalid_examples"].append({"path": str(path),
                                                    "error": f"{type(error).__name__}: {error}"})
            continue
        result["valid_slices"] += 1
        result["zero_sigma_slices"] += sigma == 0
        raw_sigmas.append(sigma)
        normalized_sigmas.extend(normalized)
    result["sigma_image_raw_range"] = _range(raw_sigmas)
    result["normalized_sigma_calibration_range"] = _range(normalized_sigmas)
    return result


def _merged_range(rows: list[dict], key: str) -> dict:
    values = [bound for row in rows for bound in row[key].values() if bound is not None]
    return _range(values)


def _atomic_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    if min(args.workers, args.draws_per_mask, args.masks_per_acceleration) < 1:
        raise ValueError("Worker, draw and mask counts must be positive")
    if args.smoothing_width < 1 or args.smoothing_width % 2 != 1 or args.smoothing_width > 320:
        raise ValueError("smoothing_width must be positive, odd and no larger than 320")
    manifest = json.loads(args.manifest.read_text())
    data_root = args.data_root.expanduser().resolve()
    if manifest.get("root") and Path(manifest["root"]).resolve() != data_root:
        raise ValueError("Manifest root differs from requested data-root")
    selected = select_slices(manifest, 0, 1)
    if not selected:
        raise ValueError("Manifest must contain at least one slice")
    config = {"data_root": str(data_root), "cache_dir": str(args.cache_dir.expanduser().resolve()),
              "checkpoint": source_identity(args.checkpoint), "manifest": source_identity(args.manifest),
              "scientific_settings": scientific_settings(args)}
    volumes = sorted(manifest["volumes"], key=lambda volume: volume["filename"])
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker_init, initargs=(config,)) as executor:
        rows = list(executor.map(_validate_volume, volumes, chunksize=1))
    counters = ("expected_slices", "present_slices", "valid_slices", "missing_slices",
                "invalid_slices", "unexpected_records", "zero_sigma_slices")
    totals = {key: sum(row[key] for row in rows) for key in counters}
    if totals["expected_slices"] != len(selected):
        raise RuntimeError("Internal expected-slice accounting mismatch")
    complete = totals["valid_slices"] == totals["expected_slices"]
    success = totals["invalid_slices"] == 0 and (args.only_existing or complete)
    report = {
        "version": "mri_oracle_cache_validation_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "success": success, "complete": complete, "only_existing": args.only_existing,
        "cache_dir": config["cache_dir"], "data_root": config["data_root"],
        "manifest": config["manifest"], "checkpoint": config["checkpoint"],
        "scientific_settings": config["scientific_settings"], "workers": args.workers,
        "worker_cpu_threads": 1, "gpu_jobs_launched": 0, "volume_count": len(volumes), **totals,
        "sigma_image_raw_range": _merged_range(rows, "sigma_image_raw_range"),
        "normalized_sigma_calibration_range": _merged_range(rows, "normalized_sigma_calibration_range"),
        "normalized_sigma_note": "Raw marginal sigma divided by each stored calibration ZF scale; future masks use their own scale.",
        "missing_examples": [path for row in rows for path in row["missing_examples"]][:EXAMPLE_LIMIT],
        "invalid_examples": [error for row in rows for error in row["invalid_examples"]][:EXAMPLE_LIMIT],
        "validation_scope": "Completeness, strict scientific/source/checkpoint provenance, finite PSD, raw variance units, and marginal sigma consistency. Not a clean-target accuracy measurement.",
        "elapsed_seconds": time.monotonic() - started,
        "volumes": [{key: value for key, value in row.items()
                     if key not in {"missing_examples", "invalid_examples"}} for row in rows],
    }
    _atomic_json(args.output_report, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws-per-mask", type=int, default=8)
    parser.add_argument("--masks-per-acceleration", type=int, default=2)
    parser.add_argument("--seed", type=int, default=44913)
    parser.add_argument("--smoothing-width", type=int, default=5)
    parser.add_argument("--only-existing", action="store_true",
                        help="Allow missing records while validating every existing manifest record")
    args = parser.parse_args()
    report = validate(args)
    print(json.dumps({key: report[key] for key in (
        "success", "complete", "expected_slices", "present_slices", "valid_slices", "missing_slices",
        "invalid_slices", "sigma_image_raw_range", "normalized_sigma_calibration_range", "elapsed_seconds",
    )}, indent=2), flush=True)
    print(f"Report: {args.output_report}", flush=True)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
