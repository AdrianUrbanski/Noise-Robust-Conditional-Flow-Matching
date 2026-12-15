"""Privileged full-image calibration of a fixed per-slice PSD covariance.

The offline pipeline fits a correction surrogate from stage-one direct bridges
to acquired Y1, using a native complex NLM proxy as its target. This does not
identify scanner noise. Masks and normalization scales may differ; the fitted covariance
always describes one full slice in raw cropped-image units.
"""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F

from src.datasets.mri_oracle_covariance import _fft2c


def _fit_statistics(
    base: Tensor, score: Tensor, times: Tensor | float, scales: Tensor,
    target_raw: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    if (not isinstance(base, Tensor) or base.ndim != 4 or base.shape[1] != 2
            or min(base.shape) < 1 or not base.is_floating_point()):
        raise ValueError("base must be a nonempty floating tensor [N,2,H,W]")
    if (not isinstance(score, Tensor) or score.shape != base.shape
            or not score.is_floating_point()):
        raise ValueError("score must be floating with the same [N,2,H,W] shape as base")
    if (not isinstance(target_raw, Tensor) or target_raw.shape != base.shape[1:]
            or not target_raw.is_floating_point()):
        raise ValueError("target_raw must be floating with shape [2,H,W]")
    if (not isinstance(scales, Tensor) or scales.shape != (base.shape[0],)
            or not scales.is_floating_point()):
        raise ValueError("scales must be floating with shape [N]")
    device = base.device
    converted = [x.detach().to(device=device, dtype=torch.float64)
                 for x in (base, score, target_raw, scales)]
    if not all(bool(torch.isfinite(x).all()) for x in converted):
        raise ValueError("All calibration inputs must be finite")
    b, s, target, scale = converted
    if bool((scale <= 0).any()):
        raise ValueError("scales must be positive")
    t = torch.as_tensor(times, dtype=torch.float64, device=device).detach()
    if t.ndim == 0:
        t = t.expand(base.shape[0])
    if t.shape != (base.shape[0],) or not bool(torch.isfinite(t).all()):
        raise ValueError("times must be a finite scalar or tensor [N]")
    if bool(((t <= 0) | (t >= 1)).any()):
        raise ValueError("Calibration times must be strictly between zero and one")
    # Solve in units of a common reference scale. This cancels from the final
    # raw covariance and avoids dividing tiny MRI raw powers by tiny numbers.
    reference_scale = scale[0]
    complex_score = torch.complex(s[:, 0], s[:, 1])
    raw_residual = target[None] - b * scale[:, None, None, None]
    complex_residual = torch.complex(raw_residual[:, 0], raw_residual[:, 1])
    design = _fft2c(complex_score) * (t * reference_scale / scale)[:, None, None]
    response = _fft2c(complex_residual / reference_scale)
    numerator = (design.conj() * response).real.sum(dim=0)
    denominator = design.abs().square().sum(dim=0)
    return numerator, denominator, reference_scale.square()


def _circular_average(value: Tensor, width: int) -> Tensor:
    if isinstance(width, bool) or not isinstance(width, int) or width < 1 or width % 2 != 1:
        raise ValueError("smoothing_width must be a positive odd integer")
    if width > min(value.shape):
        raise ValueError("smoothing_width cannot exceed the smaller image dimension")
    if width == 1:
        return value
    padding = (width // 2,) * 4
    return F.avg_pool2d(F.pad(value[None, None], padding, mode="circular"),
                        kernel_size=width, stride=1)[0, 0]


def _spectral_from_statistics(
    numerator: Tensor, denominator: Tensor, raw_factor: Tensor,
    dtype: torch.dtype, smoothing_width: int,
) -> Tensor:
    numerator = _circular_average(numerator, smoothing_width)
    denominator = _circular_average(denominator, smoothing_width)
    active = denominator > 0
    safe_denominator = torch.where(active, denominator, torch.ones_like(denominator))
    power = torch.where(active, (numerator / safe_denominator).clamp_min(0), 0) * raw_factor
    power = power.to(dtype=dtype)
    if not bool(torch.isfinite(power).all()):
        raise ValueError("Fitted spectral covariance overflowed")
    return power


def _scalar_from_statistics(
    numerator: Tensor, denominator: Tensor, raw_factor: Tensor,
    dtype: torch.dtype,
) -> Tensor:
    total = denominator.sum()
    value = (numerator.sum() / total).clamp_min(0) * raw_factor if bool(total > 0) else total
    value = value.to(dtype=dtype)
    if not bool(torch.isfinite(value)):
        raise ValueError("Fitted scalar variance overflowed")
    return value


@torch.no_grad()
def fit_raw_spectral_covariance(
    base: Tensor, score: Tensor, times: Tensor | float, scales: Tensor,
    target_raw: Tensor, smoothing_width: int = 5,
) -> Tensor:
    """Fit one nonnegative raw spectrum to privileged fully sampled data.

    Minimize ``sum ||scale*base + t*F*(P_raw*F(score)/scale)-target_raw||²``
    over nonnegative P_raw. A centered orthonormal FFT acts on complex real/imag
    channels. Numerator and denominator sufficient statistics are pooled over
    every supplied draw/mask before circular smoothing and positive division.
    ``smoothing_width=1`` gives the exact constrained frequency-wise optimum.
    Returned [H,W] powers are *raw per-real-channel variances*, with no factor
    two. The runtime covariance divides these powers by the new scale squared.

    Use disjoint query draws and masks to evaluate fitted metadata. Directly
    sampled bridges to noisy Y1 are a different calibration distribution:
    the residual-score cross moment vanishes when averaged over Y1 for an
    exact stage-one model. Per-fixed-image fits need not vanish, but require
    independent inference-trajectory validation before they replace this fit.
    """
    numerator, denominator, raw_factor = _fit_statistics(base, score, times, scales, target_raw)
    dtype = torch.float64 if base.dtype == torch.float64 else torch.float32
    return _spectral_from_statistics(numerator, denominator, raw_factor, dtype, smoothing_width)


@torch.no_grad()
def fit_raw_scalar_variance(
    base: Tensor, score: Tensor, times: Tensor | float, scales: Tensor,
    target_raw: Tensor,
) -> Tensor:
    """Fit the nonnegative isotropic raw variance under the same pooled loss."""
    numerator, denominator, raw_factor = _fit_statistics(base, score, times, scales, target_raw)
    dtype = torch.float64 if base.dtype == torch.float64 else torch.float32
    return _scalar_from_statistics(numerator, denominator, raw_factor, dtype)


@torch.no_grad()
def fit_raw_covariance_and_scalar(
    base: Tensor, score: Tensor, times: Tensor | float, scales: Tensor,
    target_raw: Tensor, smoothing_width: int = 5,
) -> tuple[Tensor, Tensor]:
    """Fit raw spectral and scalar covariance from one set of statistics.

    Returns ``(raw_spectral_power[H,W], raw_scalar_variance[])``. The float64
    statistics and both solutions are identical to calling the standalone
    fitters separately. Only the spectrum uses circular smoothing; the scalar
    comparator uses the original, unsmoothed pooled statistics.
    """
    numerator, denominator, raw_factor = _fit_statistics(base, score, times, scales, target_raw)
    dtype = torch.float64 if base.dtype == torch.float64 else torch.float32
    power = _spectral_from_statistics(numerator, denominator, raw_factor, dtype, smoothing_width)
    scalar = _scalar_from_statistics(numerator, denominator, raw_factor, dtype)
    return power, scalar
