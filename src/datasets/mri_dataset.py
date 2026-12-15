"""Complex, slice-wise fastMRI observations for conditional flow matching.

The measured fully sampled image is Y1, including its acquisition noise. We
center-crop that *complex image* before masking its Fourier transform, so both
Y1 and its zero-filled conditioning image have exactly the requested size.
Neither synthetic noise nor magnitude conversion is applied to training data.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence
import warnings

import h5py
import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate



def fft2c(image: torch.Tensor) -> torch.Tensor:
    """Centered, orthonormal 2D FFT of a native complex tensor."""
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(image, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def ifft2c(kspace: torch.Tensor) -> torch.Tensor:
    """Centered, orthonormal 2D inverse FFT of native complex k-space."""
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(kspace, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def complex_center_crop(image: torch.Tensor, size: int) -> torch.Tensor:
    if image.shape[-2] < size or image.shape[-1] < size:
        raise ValueError(f"Cannot crop {tuple(image.shape)} to {size} x {size}")
    top = (image.shape[-2] - size) // 2
    left = (image.shape[-1] - size) // 2
    return image[..., top:top + size, left:left + size].contiguous()


def fastmri_random_mask(
    num_cols: int, acceleration: int, center_fraction: float, seed: int
) -> torch.Tensor:
    """fastMRI RandomMaskFunc's Bernoulli columns plus centered ACS region.

    As in fastMRI, acceleration is an expectation; individual random masks
    need not contain exactly ``num_cols / acceleration`` sampled columns.
    Defaults pair 4x with .08 and 8x with .04. The random columns use NumPy's
    RandomState, matching fastMRI's implementation.
    """
    num_low_freqs = int(round(num_cols * center_fraction))
    probability = (num_cols / acceleration - num_low_freqs) / (num_cols - num_low_freqs)
    if not 0 <= probability <= 1:
        raise ValueError("Center fraction and acceleration give an invalid mask probability")
    mask = np.random.RandomState(seed).uniform(size=num_cols) < probability
    pad = (num_cols - num_low_freqs + 1) // 2
    mask[pad:pad + num_low_freqs] = True
    return torch.from_numpy(mask)




def build_manifest(
    root: str | Path,
    manifest_path: str | Path,
    *,
    crop_size: int = 320,
    val_fraction: float = 0.05,
    seed: int = 42,
    refresh: bool = False,
) -> dict:
    """Freeze complete volumes and a seeded split, shared safely across ranks.

    A running archive extraction can leave a truncated final HDF5 file. Such
    files are recorded as skipped; new arrivals require an explicit refresh
    between runs. Existing manifests never change silently during training.
    """
    root = Path(root).resolve()
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    expected = {"version": 1, "root": str(root), "crop_size": crop_size,
                "val_fraction": val_fraction, "seed": seed}
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    with manifest_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = None
        if manifest_path.exists():
            with manifest_path.open() as handle:
                previous = json.load(handle)
            for key, value in expected.items():
                if previous.get(key) != value:
                    raise ValueError(
                        f"Manifest {key}={previous.get(key)!r} differs from requested {value!r}; "
                        "choose another output directory to avoid changing a saved split"
                    )
            if not refresh:
                return previous

        paths = sorted(root.glob("*.h5"))
        if not paths:
            raise FileNotFoundError(f"No .h5 volumes found in {root}")
        volumes, skipped = [], []
        for path in paths:
            try:
                before = path.stat()
                with h5py.File(path, "r") as handle:
                    kspace = handle["kspace"]
                    shape = kspace.shape
                    if len(shape) != 3 or kspace.dtype.kind != "c":
                        raise ValueError(f"Expected complex singlecoil (slices,H,W), got {shape}/{kspace.dtype}")
                    if shape[0] < 1 or min(shape[1:]) < crop_size:
                        raise ValueError(f"Volume {shape} is smaller than required crop {crop_size}")
                    # Probe endpoints as well as the header before accepting an
                    # HDF5 volume that may still be arriving from an extraction.
                    if not np.isfinite(kspace[0]).all() or not np.isfinite(kspace[-1]).all():
                        raise ValueError("Non-finite k-space values in endpoint slices")
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError("Volume is still being written")
                volumes.append({"filename": path.name, "num_slices": int(shape[0]),
                                "kspace_shape": list(shape), "size_bytes": after.st_size})
            except (OSError, ValueError, KeyError) as error:
                skipped.append({"filename": path.name, "reason": str(error)})
        if len(volumes) < 2:
            raise ValueError(f"Need at least two complete volumes for a disjoint train/validation split; found {len(volumes)}")
        if previous is None:
            num_val = min(len(volumes) - 1, max(1, int(round(len(volumes) * val_fraction))))
            val_indices = set(np.random.RandomState(seed).permutation(len(volumes))[:num_val].tolist())
            for index, volume in enumerate(volumes):
                volume["split"] = "val" if index in val_indices else "train"
        else:
            # Keep the first snapshot's split forever. New extracted volumes
            # get a stable assignment without moving old validation volumes
            # into training (or training volumes into validation).
            old_splits = {v["filename"]: v["split"] for v in previous["volumes"]}
            for volume in volumes:
                filename = volume["filename"]
                digest = hashlib.sha256(f"{seed}:{filename}".encode()).digest()
                fraction = int.from_bytes(digest[:8], "big") / 2**64
                volume["split"] = old_splits.get(filename, "val" if fraction < val_fraction else "train")
            num_val = sum(v["split"] == "val" for v in volumes)
        manifest = {
            **expected,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_h5_count": len(paths),
            "volumes": volumes,
            "skipped": skipped,
            "train_volumes": sum(v["split"] == "train" for v in volumes),
            "val_volumes": num_val,
            "train_slices": sum(v["num_slices"] for v in volumes if v["split"] == "train"),
            "val_slices": sum(v["num_slices"] for v in volumes if v["split"] == "val"),
        }
        temporary = manifest_path.with_suffix(f".tmp.{os.getpid()}")
        with temporary.open("w") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
        os.replace(temporary, manifest_path)
        if skipped:
            warnings.warn(f"Skipped {len(skipped)} incomplete/incompatible MRI volumes; see {manifest_path}")
        return manifest


class MRISliceDataset(Dataset):
    """Two-channel complex images with zero-filled measurement conditioning."""

    def __init__(
        self,
        root: str | Path,
        volumes: Sequence[dict],
        *,
        split: str = "train",
        crop_size: int = 320,
        accelerations: Sequence[int] = (4, 8),
        center_fractions: Sequence[float] = (0.08, 0.04),
        noise_model: str | None = None,
        oracle_covariance_cache_dir: str | Path | None = None,
        expected_primary_checkpoint: dict | None = None,
        norm_percentile: float = 99.0,
        seed: int = 42,
        max_open_files: int = 8,
    ):
        if split not in {"train", "val"}:
            raise ValueError(f"Unknown split {split!r}")
        if not accelerations or len(accelerations) != len(center_fractions):
            raise ValueError("Each acceleration requires one paired center fraction")
        if any(a <= 1 for a in accelerations) or any(not 0 < c < 1 for c in center_fractions):
            raise ValueError("Accelerations must exceed one and center fractions must be in (0,1)")
        if not 0 < norm_percentile <= 100 or max_open_files < 1:
            raise ValueError("Invalid normalization percentile or HDF5 handle limit")
        self.root = Path(root)
        self.volumes = list(volumes)
        self.split = split
        self.crop_size = crop_size
        self.accelerations = tuple(accelerations)
        self.center_fractions = tuple(center_fractions)
        from src.datasets.mri_oracle_covariance import MRI_ORACLE_COVARIANCE_VERSION
        if noise_model not in (None, MRI_ORACLE_COVARIANCE_VERSION):
            raise ValueError(f"Unknown MRI noise model {noise_model!r}; use the cached oracle PSD for stage two")
        self.noise_model = noise_model
        self._oracle_covariance_cache = None
        if noise_model == MRI_ORACLE_COVARIANCE_VERSION:
            if oracle_covariance_cache_dir is None:
                raise ValueError("Oracle covariance requires a precomputed metadata cache directory")
            from src.datasets.mri_oracle_covariance_cache import MRIOracleCovarianceCache
            self._oracle_covariance_cache = MRIOracleCovarianceCache(
                oracle_covariance_cache_dir, crop_size=crop_size,
                expected_primary_checkpoint=expected_primary_checkpoint)
        elif oracle_covariance_cache_dir is not None:
            raise ValueError("An oracle cache requires the explicit oracle noise model")
        self.norm_percentile = norm_percentile
        self.seed = seed
        self.max_open_files = max_open_files
        self.examples = [(volume_index, slice_index)
                         for volume_index, volume in enumerate(self.volumes)
                         for slice_index in range(volume["num_slices"])]
        self._handles: OrderedDict[int, h5py.File] = OrderedDict()
        self._handle_pid = os.getpid()

    def __len__(self) -> int:
        return len(self.examples) * (len(self.accelerations) if self.split == "val" else 1)

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # Spawn workers must open their own handles; h5py handles cannot pickle.
        state["_handles"] = OrderedDict()
        return state

    def _get_handle(self, volume_index: int) -> h5py.File:
        if self._handle_pid != os.getpid():
            self.close()
            self._handle_pid = os.getpid()
        handle = self._handles.pop(volume_index, None)
        if handle is None:
            if len(self._handles) >= self.max_open_files:
                _, oldest = self._handles.popitem(last=False)
                oldest.close()
            handle = h5py.File(self.root / self.volumes[volume_index]["filename"], "r")
        self._handles[volume_index] = handle
        return handle

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.split == "val":
            example_index, factor_index = divmod(index, len(self.accelerations))
        else:
            example_index = index
            factor_index = int(torch.randint(len(self.accelerations), ()).item())
        volume_index, slice_index = self.examples[example_index]
        filename = self.volumes[volume_index]["filename"]
        acceleration = self.accelerations[factor_index]
        center_fraction = self.center_fractions[factor_index]
        if self.split == "val":
            token = f"{self.seed}:{filename}:{slice_index}:{acceleration}".encode()
            mask_seed = int.from_bytes(hashlib.sha256(token).digest()[:4], "little")
        else:
            mask_seed = int(torch.randint(0, 2**32, (), dtype=torch.int64).item())
        handle = self._get_handle(volume_index)
        raw = np.asarray(handle["kspace"][slice_index], dtype=np.complex64)
        if raw.ndim != 2 or not np.isfinite(raw).all():
            raise ValueError(f"Invalid native complex k-space at {filename}:{slice_index}")
        # Stage one needs only Y1 and its ZF condition. Stage two retrieves
        # immutable raw PSD metadata before generating this access's mask.
        noise = (self._oracle_covariance_cache.get_noise(handle.filename, slice_index)
                 if self._oracle_covariance_cache is not None else None)
        full_image = complex_center_crop(ifft2c(torch.from_numpy(raw)), self.crop_size)
        mask = fastmri_random_mask(self.crop_size, acceleration, center_fraction, mask_seed)
        zero_filled = ifft2c(fft2c(full_image) * mask[None, :])
        # A measurement-only scalar preserves phase and makes normalization
        # available at inference. It is shared by target, ZF, and noise sigma.
        scale = max(float(np.percentile(zero_filled.abs().numpy(), self.norm_percentile)), 1e-12)
        noisy = torch.view_as_real(full_image).permute(2, 0, 1).contiguous() / scale
        condition = torch.view_as_real(zero_filled).permute(2, 0, 1).contiguous() / scale
        metadata = {}
        if noise is not None:
            sigma = noise["sigma_image_raw"] / scale
            corruption_params = {**noise.pop("corruption_params"), "sigma": sigma,
                                 "scale": torch.tensor(scale, dtype=torch.float32)}
            metadata = {**noise, "sigma": sigma, "corruption_params": corruption_params}
        return {
            **metadata,
            "noisy": noisy,
            "condition": condition,
            "scale": torch.tensor(scale, dtype=torch.float32),
            "acceleration": acceleration,
            "center_fraction": center_fraction,
            "filename": filename,
            "slice_index": slice_index,
            "mask": mask.reshape(1, 1, -1),
        }


class MRIDataModule(L.LightningDataModule):
    """Volume-disjoint MRI training/validation with a reproducible manifest."""

    def __init__(
        self,
        root: str | Path = "data/fastmri/singlecoil_train",
        output_dir: str | Path = "data/fastmri",
        batch_size: int = 8,
        num_workers: int = 8,
        val_fraction: float = 0.05,
        seed: int = 42,
        crop_size: int = 320,
        accelerations: Sequence[int] = (4, 8),
        center_fractions: Sequence[float] = (0.08, 0.04),
        noise_model: str | None = None,
        oracle_covariance_cache_dir: str | Path | None = None,
        expected_primary_checkpoint: dict | None = None,
        primary_checkpoint_path: str | Path | None = None,
        norm_percentile: float = 99.0,
        max_open_files: int = 8,
        refresh_manifest: bool = False,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        prefetch_factor: int = 2,
    ):
        super().__init__()
        if primary_checkpoint_path is not None:
            # Same provenance the fitter recorded: resolved path, size and mtime of the frozen primary.
            if expected_primary_checkpoint is not None:
                raise ValueError("Pass primary_checkpoint_path or expected_primary_checkpoint, not both")
            from src.datasets.mri_oracle_covariance_cache import oracle_primary_checkpoint_identity
            expected_primary_checkpoint = oracle_primary_checkpoint_identity(primary_checkpoint_path)
        self.root = Path(root)
        self.oracle_covariance_cache_dir = (
            None if oracle_covariance_cache_dir is None else Path(oracle_covariance_cache_dir).resolve())
        self.manifest_path = Path(output_dir) / "data_manifest.json"
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_fraction = val_fraction
        self.seed = seed
        self.crop_size = crop_size
        self.refresh_manifest = refresh_manifest
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        # Lightning reloads loaders each epoch for dataset expansion. Keep
        # generators alive across those reloads so ordering and worker seeds
        # advance rather than replaying the first epoch's random masks.
        self._train_generator = torch.Generator().manual_seed(seed)
        self._val_generator = torch.Generator().manual_seed(seed + 1)
        self.dataset_kwargs = dict(
            crop_size=crop_size, accelerations=accelerations, center_fractions=center_fractions,
            norm_percentile=norm_percentile,
            noise_model=noise_model,
            oracle_covariance_cache_dir=self.oracle_covariance_cache_dir,
            expected_primary_checkpoint=expected_primary_checkpoint,
            seed=seed, max_open_files=max_open_files,
        )

    def prepare_data(self) -> None:
        build_manifest(self.root, self.manifest_path, crop_size=self.crop_size,
                       val_fraction=self.val_fraction, seed=self.seed, refresh=self.refresh_manifest)

    def setup(self, stage: str | None = None) -> None:
        if hasattr(self, "train_dataset"):
            return
        # Under DDP, prepare_data runs only on rank zero. setup reads the same
        # immutable manifest on every rank and never refreshes it independently.
        self.manifest = build_manifest(self.root, self.manifest_path, crop_size=self.crop_size,
                                       val_fraction=self.val_fraction, seed=self.seed)
        volumes = self.manifest["volumes"]
        if self.oracle_covariance_cache_dir is not None:
            # Fail before any network is trained or allocated on a partial cache.
            from src.datasets.mri_oracle_covariance_cache import require_complete_oracle_covariance_cache
            self.oracle_cache_check = require_complete_oracle_covariance_cache(
                self.oracle_covariance_cache_dir, volumes)
        self.train_dataset = MRISliceDataset(
            self.root, [v for v in volumes if v["split"] == "train"], split="train", **self.dataset_kwargs)
        self.val_dataset = MRISliceDataset(
            self.root, [v for v in volumes if v["split"] == "val"], split="val", **self.dataset_kwargs)
        self.dataset = self.train_dataset

    def refresh_data_manifest(self) -> dict:
        """Rank-zero operation: include newly extracted files, retaining splits."""
        return build_manifest(self.root, self.manifest_path, crop_size=self.crop_size,
                              val_fraction=self.val_fraction, seed=self.seed, refresh=True)

    def reload_data_manifest(self) -> None:
        """All-rank operation after a barrier: reopen datasets from the snapshot.

        Call at an epoch boundary with Trainer reload_dataloaders_every_n_epochs=1.
        Existing worker iterators must be allowed to finish before replacement.
        """
        self.teardown()
        for name in ("train_dataset", "val_dataset", "dataset"):
            if hasattr(self, name):
                delattr(self, name)
        self.setup()

    def _loader(self, dataset: Dataset, *, shuffle: bool) -> DataLoader:
        kwargs = {"prefetch_factor": self.prefetch_factor} if self.num_workers > 0 else {}
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, pin_memory=self.pin_memory,
                          persistent_workers=self.persistent_workers and self.num_workers > 0,
                          generator=self._train_generator if shuffle else self._val_generator, **kwargs)

    def train_dataloader(self) -> DataLoader:
        self.setup()
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        self.setup()
        return self._loader(self.val_dataset, shuffle=False)

    def montage_batch(self, num_slices: int = 2) -> dict:
        """Fixed central heldout slices, each shown at every acceleration."""
        self.setup()
        dataset = self.val_dataset
        if num_slices < 1:
            raise ValueError("num_slices must be positive")
        num_slices = min(num_slices, len(dataset.examples))
        volume_indices = np.linspace(0, len(dataset.volumes) - 1,
                                     min(num_slices, len(dataset.volumes)), dtype=int).tolist()
        offsets = np.cumsum([0] + [v["num_slices"] for v in dataset.volumes])
        # Small initial snapshots can have only one heldout volume. In that
        # case use multiple distinct interior slices from that volume.
        counts = {volume_index: 1 for volume_index in volume_indices}
        remaining = num_slices - len(volume_indices)
        while remaining:
            for volume_index in volume_indices:
                if remaining and counts[volume_index] < dataset.volumes[volume_index]["num_slices"]:
                    counts[volume_index] += 1
                    remaining -= 1
        items = []
        for volume_index in volume_indices:
            size = dataset.volumes[volume_index]["num_slices"]
            count = counts[volume_index]
            for slot in range(count):
                slice_index = min(size - 1, (slot + 1) * size // (count + 1))
                example_index = int(offsets[volume_index]) + slice_index
                items.extend(dataset[example_index * len(dataset.accelerations) + factor_index]
                             for factor_index in range(len(dataset.accelerations)))
        return default_collate(items)

    def teardown(self, stage: str | None = None) -> None:
        if hasattr(self, "train_dataset"):
            self.train_dataset.close()
            self.val_dataset.close()
