"""Reference-free diagnostics for MRI endpoint estimates (no clean ground truth exists).

Both work from the noisy fully sampled image Y1 = X + xi, where the oracle covariance models
xi as stationary and proper, so its centered orthonormal Fourier coefficients are independent
with E|F xi|^2 = 2 P / a^2 (P: ``raw_spectral_power``, a: ``scale``; see the MRI README, 3.3).
"""

import math

import numpy as np
import torch

from src.datasets.mri_dataset import fft2c


def _complex(image: torch.Tensor) -> torch.Tensor:
    image = image.double()
    return torch.complex(image[:, 0], image[:, 1])


def heldout_kspace_sums(y1, estimate, mask, raw_power, scale) -> dict[str, torch.Tensor]:
    """Per-slice sums over the k-space columns the model never saw (mask == 0).

    The estimate depends only on the sampled columns (plus its own sampler randomness), so the
    noise of Y1 on the unsampled columns is independent of it. Hence, for a clean estimate X_hat,
    E|Y1_k - X_hat_k|^2 = |X_k - X_hat_k|^2 + 2P_k/a^2 there, and E|Y1_k|^2 = |X_k|^2 + 2P_k/a^2.

    ``y1``/``estimate``: [B,2,H,W] normalized images; ``mask``: [B,...,W] column mask (1 = sampled);
    ``raw_power``: [B,H,W]; ``scale``: [B]. Returns ``error`` (sum |Y1 - X_hat|^2), ``noise``
    (sum of the noise power) and ``signal`` (sum |Y1|^2) over unsampled coefficients, plus their
    ``count``, all float64 of shape [B].
    """
    batch = y1.shape[0]
    observed, fitted = fft2c(_complex(y1)), fft2c(_complex(estimate))
    held = (mask.reshape(batch, -1).to(observed.device) < 0.5)[:, None, :]  # [B,1,W]
    noise = 2.0 * raw_power.double() / scale.double().reshape(batch, 1, 1).square()
    held = held.expand_as(observed)
    return {
        "error": ((observed - fitted).abs().square() * held).sum((1, 2)),
        "noise": (noise * held).sum((1, 2)),
        "signal": (observed.abs().square() * held).sum((1, 2)),
        "count": held.sum((1, 2)).double(),
    }


def corrected_nmse(error, noise, signal, noise_multiple=1.0):
    """Noise-corrected NMSE (sum of `error` - m*`noise`) / (sum of `signal` - `noise`).

    ``noise_multiple`` is 1 for a clean estimate. A noisy endpoint sample carries its own
    independent noise draw, so its expected error includes it as well: use 2. The inputs may be
    per-slice tensors or sums over slices (pooling slices before dividing is the stable choice).
    """
    return (error - noise_multiple * noise) / (signal - noise)


def fastmri_slice_terms(target, estimate, data_range):
    """Terms of the fastMRI metrics for one slice of a volume.

    ``target``/``estimate``: 2D float32 magnitude images in raw units; ``data_range``: the maximum of
    the *whole target volume*. The fastMRI evaluation (``fastmri/evaluate.py``) scores each volume as
    one 3D array: NMSE = ||gt-pred||^2/||gt||^2, MSE and PSNR (``data_range`` = volume maximum) over
    all of its pixels, and SSIM as the mean over slices of skimage's ``structural_similarity`` with
    default settings and ``data_range`` = volume maximum. Slices are summed so that volumes can be
    assembled from batches.
    """
    from skimage.metrics import structural_similarity  # only the evaluation needs scikit-image

    difference = target.astype(np.float64) - estimate.astype(np.float64)
    return {"ssim": float(structural_similarity(target, estimate, data_range=data_range)),
            "sq_error": float((difference ** 2).sum()),
            "sq_target": float((target.astype(np.float64) ** 2).sum()),
            "pixels": int(target.size)}


def fastmri_volume_metrics(terms, data_range):
    """fastMRI MSE, NMSE, PSNR and SSIM of one volume from its per-slice terms."""
    error = sum(t["sq_error"] for t in terms)
    mse = error / sum(t["pixels"] for t in terms)
    return {"MSE": mse,
            "NMSE": error / sum(t["sq_target"] for t in terms),
            "PSNR": 10 * math.log10(data_range ** 2 / mse) if mse > 0 else math.inf,
            "SSIM": sum(t["ssim"] for t in terms) / len(terms)}

