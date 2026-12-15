"""Bind the recorded MRI volume split to a local fastMRI data directory.

Only HDF5 headers are read. The reference contains filenames, geometry and
split assignments; no image data, checkpoint or machine-specific path.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path

import h5py


DEFAULT_REFERENCE_SPLIT = (
    Path(__file__).resolve().parents[2] / "src/config/mri/reference_split.json"
)
VOLUME_FIELDS = ("filename", "num_slices", "kspace_shape", "split")
COUNT_FIELDS = ("train_volumes", "val_volumes", "train_slices", "val_slices")


def _counts(volumes):
    return {
        f"{split}_{kind}": sum(
            (1 if kind == "volumes" else volume["num_slices"])
            for volume in volumes if volume["split"] == split
        )
        for split in ("train", "val") for kind in ("volumes", "slices")
    }


def _load_reference(path):
    reference = json.loads(Path(path).read_text())
    if (reference.get("version") != 1 or type(reference.get("crop_size")) is not int
            or reference["crop_size"] < 1 or type(reference.get("seed")) is not int
            or not isinstance(reference.get("val_fraction"), (int, float))
            or not 0 < reference["val_fraction"] < 1):
        raise ValueError("Invalid reference split settings")
    volumes = reference.get("volumes")
    if not isinstance(volumes, list) or not volumes:
        raise ValueError("Reference split must contain volumes")
    filenames = set()
    for volume in volumes:
        if not isinstance(volume, dict) or set(volume) != set(VOLUME_FIELDS):
            raise ValueError(f"Reference volumes require exactly {VOLUME_FIELDS}")
        name, shape = volume["filename"], volume["kspace_shape"]
        if (not isinstance(name, str) or Path(name).name != name
                or not name.endswith(".h5") or name in filenames):
            raise ValueError(f"Invalid or duplicate reference filename: {name!r}")
        filenames.add(name)
        if (not isinstance(shape, list) or len(shape) != 3
                or any(type(n) is not int or n < 1 for n in shape)
                or type(volume["num_slices"]) is not int
                or volume["num_slices"] != shape[0]
                or min(shape[1:]) < reference["crop_size"]
                or volume["split"] not in {"train", "val"}):
            raise ValueError(f"Invalid reference geometry or split: {name}")
    counts = _counts(volumes)
    if not counts["train_volumes"] or not counts["val_volumes"]:
        raise ValueError("Reference split must include training and validation volumes")
    if (any(reference.get(key) != value for key, value in counts.items())
            or reference.get("source_h5_count") != len(volumes)):
        raise ValueError("Reference split counts do not match its volumes")
    return reference


def prepare_manifest(data_root, output_dir, reference_split=DEFAULT_REFERENCE_SPLIT):
    """Create data_manifest.json, preserving an equivalent existing manifest.

    Additional HDF5 files in the local directory are left out of the recorded
    split. A different existing manifest is never replaced automatically.
    """
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"MRI data directory does not exist: {root}")
    reference = _load_reference(reference_split)
    volumes = []
    for volume in reference["volumes"]:
        path = root / volume["filename"]
        before = path.stat()
        with h5py.File(path, "r") as handle:
            kspace = handle.get("kspace")
            if (not isinstance(kspace, h5py.Dataset) or kspace.dtype.kind != "c"
                    or list(kspace.shape) != volume["kspace_shape"]):
                raise ValueError(
                    f"Expected complex kspace with shape {volume['kspace_shape']} in {path}"
                )
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"MRI volume changed while reading its header: {path}")
        volumes.append({**volume, "size_bytes": after.st_size})
    manifest = {
        **{key: reference[key] for key in ("version", "crop_size", "val_fraction", "seed")},
        "root": str(root), "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_h5_count": sum(path.is_file() for path in root.glob("*.h5")),
        "volumes": volumes, "skipped": [], **_counts(volumes),
    }
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "data_manifest.json"
    with manifest_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text())
            keys = ("version", "root", "crop_size", "val_fraction", "seed", "volumes",
                    "source_h5_count", "skipped", *COUNT_FIELDS)
            if any(existing.get(key) != manifest[key] for key in keys):
                raise ValueError(
                    f"Refusing to overwrite a different existing manifest: {manifest_path}"
                )
            return existing
        temporary = manifest_path.with_suffix(f".tmp.{os.getpid()}")
        try:
            temporary.write_text(json.dumps(manifest, indent=2) + "\n")
            temporary.replace(manifest_path)
        finally:
            temporary.unlink(missing_ok=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-split", type=Path, default=DEFAULT_REFERENCE_SPLIT)
    args = parser.parse_args()
    try:
        manifest = prepare_manifest(args.data_root, args.output_dir, args.reference_split)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps({"manifest": str(args.output_dir.resolve() / "data_manifest.json"),
                      **{key: manifest[key] for key in COUNT_FIELDS}}))


if __name__ == "__main__":
    main()
