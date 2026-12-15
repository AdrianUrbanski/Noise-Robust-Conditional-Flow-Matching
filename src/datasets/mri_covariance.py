"""Offline native covariance guide used only to weight the complex NLM proxy.

This is not a training corruption model or a selectable stage-two estimator.
The guide preserves the validated proxy math: finite-lag corner covariance,
nonnegative spectrum projection, and propagation through acquisition support.
Only its marginal variance map weights the offline NLM patch distances.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch



MRI_COVARIANCE_VERSION = "native_kspace_covariance_v1"
_KERNEL_SHAPE = (15, 7)


def _independent_lags(readout_lag, phase_lag):
    return [(0, p) for p in range(1, phase_lag + 1)] + [
        (r, p) for r in range(1, readout_lag + 1)
        for p in range(-phase_lag, phase_lag + 1)]


def _paired_slices(shape, lag):
    first, second = [], []
    for size, shift in zip(shape, lag):
        first.append(slice(max(shift, 0), min(size, size + shift)))
        second.append(slice(max(-shift, 0), min(size, size - shift)))
    return tuple(first), tuple(second)


@lru_cache(maxsize=16)
def _mean_removal_inverse(patch_size, readout_lag, phase_lag):
    """Exact inverse within the restricted stationary signed-lag model.

    For a patch of N pixels, centering sends covariance C to P C P, with
    P=I-11'/N. This response computes every measured lag of P C P for each
    Hermitian basis covariance. Covariances outside the fitted lag rectangle
    are assumed zero; this is not a correction for arbitrary long-range noise.
    """
    p = patch_size
    lags = _independent_lags(readout_lag, phase_lag)
    size, count = 1 + 2 * len(lags), p * p
    response = np.empty((size, size), dtype=np.float64)
    for column in range(size):
        if column == 0:
            entries = {(0, 0): 1.0}
        else:
            lag = lags[(column - 1) // 2]
            value = 1.0 if column % 2 else 1.0j
            entries = {lag: value, (-lag[0], -lag[1]): np.conj(value)}
        row_sum = np.zeros((p, p), dtype=np.complex128)
        for lag, value in entries.items():
            first, _ = _paired_slices((p, p), lag)
            row_sum[first] += value
        grand = row_sum.sum() / count**2
        moments = []
        for lag in [(0, 0)] + lags:
            first, second = _paired_slices((p, p), lag)
            value = (entries.get(lag, 0) - row_sum[first].mean() / count
                     - row_sum[second].mean().conjugate() / count + grand)
            moments.extend([value.real] if lag == (0, 0) else [value.real, value.imag])
        response[:, column] = moments
    return np.linalg.inv(response)


def _patch_covariances(patches, readout_lag, phase_lag):
    centered = patches.astype(np.complex128)
    centered -= centered.mean(axis=(-2, -1), keepdims=True)
    lags = _independent_lags(readout_lag, phase_lag)
    moments = [(np.abs(centered)**2).mean(axis=(-2, -1)) / 2]
    for lag in lags:
        first, second = _paired_slices(centered.shape[-2:], lag)
        value = (centered[(slice(None),) + first]
                 * centered[(slice(None),) + second].conj()).mean(axis=(-2, -1)) / 2
        moments.extend([value.real, value.imag])
    corrected = np.stack(moments, axis=1) @ _mean_removal_inverse(
        centered.shape[-1], readout_lag, phase_lag).T
    return corrected[:, :1].astype(np.complex128), corrected[:, 1::2] + 1j * corrected[:, 2::2]


def covariance_profile(kernel: torch.Tensor, native_shape):
    """Return centered native-image per-channel variance profile and diagnostics.

    Kernel stores E[k(r+h) conj(k(r))]/(2 sigma_kspace**2), as real/imaginary
    channels on signed lags. Projection preserves positive semidefiniteness;
    normalization preserves the estimated native k-space marginal variance.
    """
    height, width = (int(v) for v in native_shape)
    if tuple(kernel.shape) != (2, *_KERNEL_SHAPE):
        raise ValueError("MRI covariance kernel must have shape [2, 15, 7]")
    if height < _KERNEL_SHAPE[0] or width < _KERNEL_SHAPE[1]:
        raise ValueError("Native shape is smaller than the covariance kernel")
    kernel = kernel.to(dtype=torch.float32)
    if not bool(torch.isfinite(kernel).all()):
        raise ValueError("MRI covariance kernel contains non-finite values")
    value = torch.complex(kernel[0], kernel[1])
    if not torch.allclose(value, value.flip((0, 1)).conj(), atol=2e-6, rtol=2e-5):
        raise ValueError("MRI covariance kernel must be Hermitian across signed lags")
    if not torch.isclose(value[7, 3].real, value.real.new_tensor(1.0), atol=2e-5, rtol=2e-5):
        raise ValueError("MRI covariance kernel must have unit zero-lag variance")
    embedded = torch.zeros((height, width), device=kernel.device, dtype=torch.complex64)
    rows = torch.arange(-7, 8, device=kernel.device) % height
    columns = torch.arange(-3, 4, device=kernel.device) % width
    embedded[rows[:, None], columns[None, :]] = value
    raw = torch.fft.fftshift(torch.fft.ifft2(embedded).real) * (height * width)
    negative_mass = (-raw.clamp_max(0)).mean()
    clipped_fraction = (raw < 0).float().mean()
    projected = raw.clamp_min(0)
    mean = projected.mean()
    if not bool(torch.isfinite(mean)) or not bool(mean > 0):
        raise ValueError("MRI covariance spectrum has no finite positive mass")
    return projected / mean, {
        "negative_spectral_mass": negative_mass,
        "clipped_spectral_fraction": clipped_fraction,
        "projection_normalization": mean,
    }


def _support_mask(shape, support_bounds, device):
    height, width = (int(v) for v in shape)
    top, bottom, left, right = (int(v) for v in support_bounds)
    if not (0 <= top < bottom <= height and 0 <= left < right <= width):
        raise ValueError("Invalid native acquired-support bounds")
    mask = torch.zeros((height, width), dtype=torch.float32, device=device)
    mask[top:bottom, left:right] = 1
    return mask


def propagated_variance_profile(profile, support_bounds):
    """Exact per-channel variance after FFT -> native support -> IFFT.

    The support operator is circular convolution in image space. Independent
    native-image coefficients with variance profile P therefore have output
    variance P convolved with |IFFT_backward(support)|**2. The output itself
    is correlated: this variance summary does not replace the sampler.
    """
    mask = _support_mask(profile.shape, support_bounds, profile.device)
    impulse = torch.fft.ifft2(torch.fft.ifftshift(mask))
    variance = torch.fft.ifft2(torch.fft.fft2(profile) * torch.fft.fft2(impulse.abs().square())).real
    return variance.clamp_min(0)


def _crop_slices(shape, crop_shape):
    if len(crop_shape) != 2 or any(int(c) != c or c <= 0 or c > n for c, n in zip(crop_shape, shape)):
        raise ValueError("Invalid crop shape for native MRI image")
    return tuple(slice((n - int(c)) // 2, (n - int(c)) // 2 + int(c))
                 for n, c in zip(shape, crop_shape))


def estimate_mri_covariance(kspace, acquired_columns=None, crop_size=320,
                            patch_size=32, readout_lag=7, phase_lag=3,
                            off_readout_shrink=None):
    """Fit per-slice amplitude and a regularized 2-D proper-complex covariance.

    Four acquired corner patches are centered independently. Patch std above
    1.5 times the smallest is excluded as a contamination heuristic; individual
    samples are never amplitude-clipped. The exact finite-patch correction
    assumes covariance vanishes beyond the requested lag rectangle.

    With off_readout_shrink=None, phase/mixed lags use one reliability weight
    max(0, 1 - estimated sampling variance / squared mean), based on agreement
    between accepted corners. Readout-only lags are retained. A supplied
    scalar in [0,1] overrides that shrinkage. The fixed output kernel is 15x7;
    smaller fitted lag ranges are zero-padded, never silently enlarged.
    """
    if isinstance(kspace, torch.Tensor):
        kspace = kspace.detach().cpu().numpy()
    raw = np.asarray(kspace)
    if raw.ndim != 2 or not np.iscomplexobj(raw) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite two-dimensional complex native k-space slice")
    if not isinstance(patch_size, int) or patch_size < 2:
        raise ValueError("Noise patch size must be an integer >= 2")
    if (not isinstance(readout_lag, int) or not 0 <= readout_lag <= 7
            or not isinstance(phase_lag, int) or not 0 <= phase_lag <= 3
            or max(readout_lag, phase_lag) >= patch_size):
        raise ValueError("Covariance lags must fit the patch and the 15x7 output kernel")
    if off_readout_shrink is not None and not 0 <= off_readout_shrink <= 1:
        raise ValueError("Off-readout shrinkage must be in [0,1]")
    height, width = raw.shape
    crop_shape = (crop_size, crop_size) if isinstance(crop_size, int) else tuple(crop_size)
    _crop_slices(raw.shape, crop_shape)
    left, right = (0, width) if acquired_columns is None else map(int, acquired_columns)
    if not 0 <= left < right <= width:
        raise ValueError("Invalid acquired column bounds")
    candidate = raw[:, left:right]
    rows = np.flatnonzero(np.any(candidate != 0, axis=1))
    columns = np.flatnonzero(np.any(candidate != 0, axis=0))
    if not len(rows) or not len(columns):
        raise ValueError("Cannot estimate covariance from empty native k-space")
    if np.any(np.diff(rows) != 1) or np.any(np.diff(columns) != 1):
        raise ValueError("Covariance requires fully sampled native support, not internal zero lines")
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = left + int(columns[0]), left + int(columns[-1]) + 1
    support = raw[top:bottom, left:right]
    p = patch_size
    if min(support.shape) < 2 * p:
        raise ValueError("Acquired support is too small for four non-overlapping noise patches")
    patches = np.stack([support[:p, :p], support[:p, -p:], support[-p:, :p], support[-p:, -p:]])
    channels = np.stack([patches.real, patches.imag], axis=1).astype(np.float64)
    patch_sigmas = np.sqrt(channels.var(axis=(-2, -1), ddof=1).mean(axis=1))
    if (patch_sigmas == 0).any() and not (patch_sigmas == 0).all():
        raise ValueError("Degenerate zero-variance corner within acquired support")
    accepted = patch_sigmas <= 1.5 * patch_sigmas.min()
    zero, covariances = _patch_covariances(patches[accepted], readout_lag, phase_lag)
    c0 = float(zero.real.mean())
    if not np.isfinite(c0) or c0 < 0:
        raise ValueError("Finite-patch correction returned invalid noise variance")
    lags = _independent_lags(readout_lag, phase_lag)
    pooled = covariances.mean(axis=0) / c0 if c0 > 0 else np.zeros(len(lags), complex)
    off = np.array([phase != 0 for _, phase in lags], dtype=bool)
    if off_readout_shrink is None:
        energy = float(np.sum(np.abs(pooled[off])**2))
        if accepted.sum() > 1 and energy > 0 and c0 > 0:
            samples = covariances[:, off] / c0
            sampling_variance = float(np.sum(np.var(samples, axis=0, ddof=1)) / len(samples))
            shrink = float(np.clip(1 - sampling_variance / energy, 0, 1))
        else:
            shrink = 0.0
    else:
        shrink = float(off_readout_shrink)
    pooled[off] *= shrink
    kernel = np.zeros(_KERNEL_SHAPE, dtype=np.complex64)
    kernel[7, 3] = 1
    for lag, value in zip(lags, pooled):
        r, phase = lag
        kernel[7 + r, 3 + phase] = value
        kernel[7 - r, 3 - phase] = value.conjugate()
    tensor_kernel = torch.from_numpy(np.stack([kernel.real, kernel.imag]))
    bounds = torch.tensor([top, bottom, left, right], dtype=torch.int64)
    sigma_kspace = float(np.sqrt(c0))
    scalar = lambda value: torch.tensor(value, dtype=torch.float32)
    params = {
        "covariance_kernel": tensor_kernel,
        "native_shape": torch.tensor(raw.shape, dtype=torch.int64),
        "support_bounds": bounds,
        "sigma_kspace": scalar(sigma_kspace),
    }
    # The proxy computes the native variance map once from these parameters.
    # Crop/global scalar diagnostics and training corruption metadata are not
    # needed by the offline guide and deliberately are not produced here.
    return {"noise_estimator": MRI_COVARIANCE_VERSION, "corruption_params": params}
