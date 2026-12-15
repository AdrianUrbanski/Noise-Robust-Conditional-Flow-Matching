"""Reusable preparation core for the successful bridge-proxy MRI metadata fit.

CPU-seeded priors, crop-before-mask preprocessing and pooled raw-unit fitting
match the saved oracle covariance recipe. The command line uses the pipelined
implementation; there is no inference-trajectory calibration mode.
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.datasets.mri_dataset import fastmri_random_mask, fft2c, ifft2c

CROP_SIZE = 320
TCUT = .95
ACCELERATIONS = ((4, .08), (8, .04))


def source_identity(path: Path) -> dict:
    path = path.expanduser().resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def stable_seed(seed: int, filename: str, slice_index: int, kind: str,
                acceleration: int, mask_index: int, draw_index: int = -1) -> int:
    identity = json.dumps([seed, filename, slice_index, kind, acceleration,
                           mask_index, draw_index], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big") & (2**63 - 1)


def tensor_hash(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def select_slices(manifest: dict, shard_index: int, num_shards: int,
                  limit_slices: int | None = None) -> list[tuple[str, int]]:
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Require num_shards >= 1 and 0 <= shard_index < num_shards")
    if limit_slices is not None and limit_slices < 1:
        raise ValueError("limit_slices must be positive")
    volumes = sorted(manifest["volumes"], key=lambda v: v["filename"])
    names = [v["filename"] for v in volumes]
    if len(names) != len(set(names)):
        raise ValueError("Manifest contains duplicate volume filenames")
    if any(Path(name).name != name for name in names):
        raise ValueError("Manifest filenames must be plain source basenames")
    if any(int(v["num_slices"]) != v["num_slices"] or int(v["num_slices"]) < 1 for v in volumes):
        raise ValueError("Every manifest volume must have a positive integer slice count")
    all_slices = [(v["filename"], index) for v in volumes for index in range(int(v["num_slices"]))]
    selected = all_slices[shard_index::num_shards]
    return selected if limit_slices is None else selected[:limit_slices]


def prepare_condition(image: torch.Tensor, acceleration: int, center_fraction: float,
                      mask_seed: int) -> tuple[torch.Tensor, float, torch.Tensor]:
    """Match training crop-then-mask and NumPy ZF-magnitude p99 normalization."""
    if image.shape != (CROP_SIZE, CROP_SIZE) or not torch.is_complex(image):
        raise ValueError("Expected one cropped complex image with shape [320,320]")
    if image.device.type != "cpu" or not bool(torch.isfinite(image).all()):
        raise ValueError("Condition preparation requires finite CPU image data")
    mask = fastmri_random_mask(CROP_SIZE, acceleration, center_fraction, mask_seed % 2**32)
    zero_filled = ifft2c(fft2c(image) * mask[None, :])
    scale = max(float(np.percentile(zero_filled.abs().numpy(), 99.0)), 1e-12)
    condition = torch.stack((zero_filled.real, zero_filled.imag)) / scale
    return condition, scale, mask


@torch.inference_mode()
def sample_direct_bridge(
    primary, conditions: torch.Tensor, initial: torch.Tensor, noisy_endpoint: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One forward per direct bridge to noisy Y1; fit to a separate clean proxy.

    The unchanged zero-filled condition is only concatenated by the primary.
    This route has a different calibration distribution from inference ODE
    trajectories and must be validated on held-out inference trajectories.
    """
    if initial.shape != conditions.shape or noisy_endpoint.shape != initial.shape:
        raise ValueError("Direct-bridge state, endpoint, and condition shapes must match")
    t = torch.full((len(initial),), TCUT, device=initial.device, dtype=initial.dtype)
    tb = t[:, None, None, None]
    y = (1 - tb) * initial + tb * noisy_endpoint
    velocity = primary._predict(y, t, conditions)
    base, score = y + (1 - tb) * velocity, (tb * velocity - y) / (1 - tb)
    if not bool(torch.isfinite(base).all()) or not bool(torch.isfinite(score).all()):
        raise ValueError("Nonfinite stage-one direct-bridge calibration")
    return base.cpu(), score.cpu()


def load_primary(checkpoint_path: Path, device: torch.device, memory_fraction: float):
    from src.config.mri.stage1 import build_model

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(memory_fraction, device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("global_step") != 300000 or not checkpoint.get("ema_weights"):
        raise ValueError("Oracle metadata requires the frozen stage-one 300k EMA checkpoint")
    config = checkpoint.get("mri_model_config", {})
    gain = config.get("max_resample_gain")
    if gain != 1.0:
        raise ValueError("Expected repaired stage-one max_resample_gain=1.0 checkpoint")
    primary = build_model(max_resample_gain=gain)
    primary.model.load_state_dict(checkpoint["ema_weights"], strict=True)
    primary.to(device).eval().requires_grad_(False)
    del checkpoint
    gc.collect()
    return primary


def record_provenance(source: dict, slice_index: int, checkpoint: dict, settings: dict) -> dict:
    return {"source_path": source["path"], "source_size_bytes": source["size"],
            "source_mtime_ns": source["mtime_ns"], "filename": Path(source["path"]).name,
            "slice_index": slice_index, "source_checkpoint": checkpoint,
            "precompute_settings": settings}

def main():
    from scripts.utilities.precompute_mri_oracle_covariance_fast import main as run
    run()


if __name__ == "__main__":
    main()
