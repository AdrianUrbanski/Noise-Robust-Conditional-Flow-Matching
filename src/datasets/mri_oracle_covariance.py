"""Fixed fully sampled MRI metadata for an analytical Gaussian correction.

The spectrum is a nonnegative proper-complex covariance on the *cropped image*
grid, in unnormalized image units. It can be fitted using privileged full data;
this module does not claim that such a fit identifies physical scanner noise.
No retrospective undersampling mask or conditioning image enters the operator.

For centered unitary F, Sigma = F* diag(P_raw) F / scale**2 on real/imaginary
channels. P_raw is per-real-channel variance, so applying it has no factor two.
A non-even real spectrum is allowed and retains complex phase coupling.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch import Tensor

from src.datasets.corruption_modes import CorruptionMode


MRI_ORACLE_COVARIANCE_VERSION = "fully_sampled_oracle_psd_v1"


def _fft2c(value: Tensor) -> Tensor:
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(value, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def _ifft2c(value: Tensor) -> Tensor:
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(value, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def _parameters(reference: Tensor, params: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
    if (not isinstance(reference, Tensor) or reference.ndim != 4
            or reference.shape[1] != 2 or min(reference.shape) < 1
            or not reference.is_floating_point()):
        raise ValueError("Expected a nonempty floating reference with shape [B,2,H,W]")
    power, scale = params.get("raw_spectral_power"), params.get("scale")
    if (not isinstance(power, Tensor) or not power.is_floating_point()
            or power.shape != (reference.shape[0], *reference.shape[-2:])):
        raise ValueError("raw_spectral_power must be floating with shape [B,H,W]")
    if (not isinstance(scale, Tensor) or not scale.is_floating_point()
            or scale.shape != (reference.shape[0],)):
        raise ValueError("scale must be floating with shape [B]")
    dtype = torch.float64 if reference.dtype == torch.float64 else torch.float32
    power = power.to(device=reference.device, dtype=dtype)
    scale = scale.to(device=reference.device, dtype=dtype)
    if not bool(torch.isfinite(power).all()) or bool((power < 0).any()):
        raise ValueError("raw_spectral_power must be finite and nonnegative")
    if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
        raise ValueError("scale must be finite and positive")
    return power, scale[:, None, None]


def apply_oracle_covariance(score: Tensor, params: Mapping[str, Any]) -> Tensor:
    """Apply each slice's raw covariance after its own scalar normalization.

    ``score`` has shape [B,2,H,W]; params contains ``raw_spectral_power`` with
    shape [B,H,W] and positive ``scale`` with shape [B]. Extra metadata such as
    sigma or a retrospective mask is ignored. Inputs and metadata are not
    modified. Half precision inputs use float32 FFTs and retain their dtype.
    """
    power, scale = _parameters(score, params)
    if not bool(torch.isfinite(score).all()):
        raise ValueError("score must be finite")
    channels = score.to(dtype=power.dtype)
    value = torch.complex(channels[:, 0], channels[:, 1])
    result = _ifft2c(_fft2c(value) * (power / scale.square()))
    output = torch.stack((result.real, result.imag), dim=1).to(dtype=score.dtype)
    if not bool(torch.isfinite(output).all()):
        raise ValueError("Covariance application overflowed in the requested dtype")
    return output


class MRIOracleCovarianceCorruption(CorruptionMode):
    """Fresh Gaussian perturbations matched to precomputed raw cropped PSDs."""

    version = MRI_ORACLE_COVARIANCE_VERSION

    def corrupt_with_params(self, image: Tensor, seed: int | None = None):
        raise RuntimeError(
            "MRI acquisitions already contain noise; provide fully sampled per-slice "
            "covariance metadata through the dataset instead of corrupting the image"
        )

    def sample_matched_noise(self, reference: Tensor, params: dict) -> Tensor:
        """Return F* sqrt(P_raw) epsilon / scale with independent N(0,1) channels.

        Fourier epsilon is proper complex with E|epsilon|**2=2. Unitary inverse
        FFT therefore yields real covariance Sigma, not 2*Sigma. The reference
        provides shape/device/dtype only, so its signal cannot affect this draw.
        """
        power, scale = _parameters(reference, params)
        latent = torch.randn(reference.shape, device=reference.device, dtype=power.dtype)
        latent_complex = torch.complex(latent[:, 0], latent[:, 1])
        value = _ifft2c(latent_complex * power.sqrt()) / scale
        output = torch.stack((value.real, value.imag), dim=1).to(dtype=reference.dtype)
        if not bool(torch.isfinite(output).all()):
            raise ValueError("Matched noise overflowed in the requested dtype")
        return output


def make_oracle_covariance_metadata(
    raw_spectral_power: Tensor, *, provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create immutable-by-convention, serializable metadata for one full slice.

    The returned tensor is a detached CPU clone, so callers cannot accidentally
    change cached raw metadata while normalizing a training datum. Provenance
    must be JSON serializable; it should identify source slice, target/proxy,
    primary checkpoint, fitter settings and calibration protocol.
    """
    if (not isinstance(raw_spectral_power, Tensor) or raw_spectral_power.ndim != 2
            or min(raw_spectral_power.shape) < 1
            or not raw_spectral_power.is_floating_point()):
        raise ValueError("Single-slice raw_spectral_power must be floating with shape [H,W]")
    dtype = torch.float64 if raw_spectral_power.dtype == torch.float64 else torch.float32
    power = raw_spectral_power.detach().to(device="cpu", dtype=dtype).clone().contiguous()
    if not bool(torch.isfinite(power).all()) or bool((power < 0).any()):
        raise ValueError("raw_spectral_power must be finite and nonnegative")
    # Round-trip validates plain serializable provenance and copies nested data.
    source = json.loads(json.dumps(dict(provenance or {}), allow_nan=False))
    return {
        "version": MRI_ORACLE_COVARIANCE_VERSION,
        "raw_spectral_power": power,
        "sigma_image_raw": float(power.double().mean().sqrt()),
        "spatial_shape": list(power.shape),
        "fft": "centered_orthonormal",
        "variance_units": "unnormalized cropped image; per real channel",
        "interpretation": "privileged correction covariance; not identified physical acquisition noise",
        "provenance": source,
    }


def save_oracle_covariance_metadata(path: str | Path, metadata: Mapping[str, Any]) -> None:
    """Atomically save one version-checked PSD without changing its raw units."""
    record = _validate_metadata(metadata)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            torch.save(record, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise ValueError("MRI oracle covariance metadata must be a mapping")
    if metadata.get("version") != MRI_ORACLE_COVARIANCE_VERSION:
        raise ValueError("Unsupported MRI oracle covariance metadata version")
    result = make_oracle_covariance_metadata(metadata["raw_spectral_power"],
                                             provenance=metadata.get("provenance"))
    for key in ("spatial_shape", "fft", "variance_units"):
        if metadata.get(key) != result[key]:
            raise ValueError(f"Inconsistent MRI oracle covariance metadata: {key}")
    stored_sigma = metadata.get("sigma_image_raw")
    if (not isinstance(stored_sigma, (int, float))
            or not math.isclose(stored_sigma, result["sigma_image_raw"],
                                rel_tol=1e-12, abs_tol=0.0)):
        raise ValueError("Inconsistent MRI oracle covariance metadata: sigma_image_raw")
    return result


def load_oracle_covariance_metadata(
    path: str | Path, *, expected_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load CPU metadata, rejecting stale requested provenance fields."""
    record = _validate_metadata(torch.load(path, map_location="cpu", weights_only=True))
    for key, expected in (expected_provenance or {}).items():
        if record["provenance"].get(key) != expected:
            raise ValueError(f"MRI oracle covariance provenance mismatch: {key}")
    return record
