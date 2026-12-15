"""Strict slice-wise cache for privileged fully sampled MRI covariance metadata."""

from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
import pickle

import torch
from torch.utils.data import default_collate

from src.datasets.mri_oracle_covariance import (
    MRI_ORACLE_COVARIANCE_VERSION, load_oracle_covariance_metadata,
)


class MRIOracleCovarianceCacheMiss(RuntimeError):
    """Missing, stale, or incompatible metadata; never triggers online fitting."""


def oracle_primary_checkpoint_identity(path):
    """Resolve and stat the frozen primary once, matching fitter provenance."""
    path = Path(path).expanduser().resolve()
    status = path.stat()
    return {"path": str(path), "size": status.st_size, "mtime_ns": status.st_mtime_ns}


def _validated_checkpoint_identity(identity):
    if identity is None:
        return None
    if (not isinstance(identity, Mapping) or set(identity) != {"path", "size", "mtime_ns"}
            or not isinstance(identity["path"], str) or not Path(identity["path"]).is_absolute()
            or not isinstance(identity["size"], int) or identity["size"] < 0
            or not isinstance(identity["mtime_ns"], int) or identity["mtime_ns"] < 0):
        raise ValueError("Expected primary checkpoint identity must contain absolute path, size, mtime_ns")
    return dict(identity)


def oracle_covariance_cache_path(cache_dir, source_file, slice_index):
    index = int(slice_index)
    if index != slice_index or index < 0:
        raise IndexError("MRI oracle covariance slice index must be a nonnegative integer")
    return Path(cache_dir) / Path(source_file).name / f"slice_{index:05d}.pt"


def require_complete_oracle_covariance_cache(cache_dir, volumes):
    """Fail before model allocation if the declared dataset has missing files.

    This cheap check reads directory entries, not PSD tensors. Per-file source,
    version and crop validation still occurs when the dataset loads metadata.
    """
    expected = present = 0
    missing_examples = []
    for volume in volumes:
        directory = Path(cache_dir) / Path(volume["filename"]).name
        available = {path.name for path in directory.glob("slice_*.pt") if path.is_file()}
        for index in range(int(volume["num_slices"])):
            expected += 1
            name = f"slice_{index:05d}.pt"
            if name in available:
                present += 1
            elif len(missing_examples) < 5:
                missing_examples.append(str(directory / name))
    if not expected or present != expected:
        raise MRIOracleCovarianceCacheMiss(
            f"Oracle covariance cache is incomplete: {present}/{expected} slice files present; "
            "no fallback estimator or partial-dataset training is allowed. "
            f"Missing examples: {missing_examples}"
        )
    return {"expected_slices": expected, "present_slices": present,
            "validation": "file completeness; source/version/crop checked on each metadata load"}


class MRIOracleCovarianceCache:
    """Read one CPU raw PSD per slice with a small bounded worker-local LRU.

    Each record must name the exact source file path, size, modification time,
    filename, and slice index in its provenance. The cache never synthesizes a
    missing estimate or reuses a record from another acquisition or crop grid.
    """

    def __init__(self, cache_dir, *, crop_size=320, max_ram_slices=32,
                 expected_primary_checkpoint=None):
        if int(crop_size) != crop_size or crop_size < 1:
            raise ValueError("crop_size must be a positive integer")
        if int(max_ram_slices) != max_ram_slices or max_ram_slices < 0:
            raise ValueError("max_ram_slices must be a nonnegative integer")
        self.cache_dir = Path(cache_dir)
        self.crop_size = int(crop_size)
        self.max_ram_slices = int(max_ram_slices)
        self.expected_primary_checkpoint = _validated_checkpoint_identity(expected_primary_checkpoint)
        self._ram = OrderedDict()

    def cache_path(self, filename, slice_index):
        return oracle_covariance_cache_path(self.cache_dir, filename, slice_index)

    def get_noise(self, filename, slice_index):
        filename = Path(filename).expanduser().resolve()
        path = self.cache_path(filename, slice_index)
        key = (str(filename), int(slice_index))
        try:
            source_stat, record_stat = filename.stat(), path.stat()
            signature = (source_stat.st_size, source_stat.st_mtime_ns,
                         record_stat.st_size, record_stat.st_mtime_ns)
            expected = {
                "source_path": str(filename), "source_size_bytes": source_stat.st_size,
                "source_mtime_ns": source_stat.st_mtime_ns,
                "filename": filename.name, "slice_index": int(slice_index),
            }
            if self.expected_primary_checkpoint is not None:
                expected["source_checkpoint"] = self.expected_primary_checkpoint
            cached = self._ram.pop(key, None)
            if cached is None or cached[0] != signature:
                record = load_oracle_covariance_metadata(path, expected_provenance=expected)
                if record["spatial_shape"] != [self.crop_size, self.crop_size]:
                    raise ValueError("Oracle covariance crop size does not match the dataset")
            else:
                record = cached[1]
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError,
                IndexError, pickle.UnpicklingError) as error:
            self._ram.pop(key, None)
            raise MRIOracleCovarianceCacheMiss(
                f"Missing, stale, or incompatible MRI oracle covariance metadata: {path}: {error}"
            ) from error
        if self.max_ram_slices:
            self._ram[key] = (signature, record)
            while len(self._ram) > self.max_ram_slices:
                self._ram.popitem(last=False)
        return {
            "noise_estimator": MRI_ORACLE_COVARIANCE_VERSION,
            "noise_metadata_path": str(path.resolve()),
            "sigma_image_raw": torch.tensor(record["sigma_image_raw"], dtype=torch.float32),
            "corruption_params": {"raw_spectral_power": record["raw_spectral_power"].clone()},
        }


def refresh_batch_oracle_noise_metadata(batch, root, cache):
    """Replace only noise metadata, retaining an existing fixed ZF and scale."""
    records = []
    for index, filename in enumerate(batch["filename"]):
        noise = cache.get_noise(Path(root) / filename, int(batch["slice_index"][index]))
        scale = torch.as_tensor(batch["scale"][index], dtype=torch.float32).detach().cpu().clone()
        if scale.ndim or not bool(torch.isfinite(scale)) or float(scale) <= 0:
            raise ValueError("Saved MRI normalization scale must be finite and positive")
        sigma = noise["sigma_image_raw"] / scale
        noise["corruption_params"].update(scale=scale, sigma=sigma)
        records.append({**noise, "sigma": sigma})
    updated = {key: value for key, value in batch.items()
               if key not in {"sigma", "corruption_params"}
               and not key.startswith(("noise_", "sigma_"))}
    updated.update(default_collate(records))
    return updated
