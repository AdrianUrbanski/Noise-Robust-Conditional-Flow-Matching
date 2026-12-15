"""Privileged complex MRI denoising proxy for offline metadata calibration.

Uses the entire native fully sampled acquisition before crop or retrospective
masking. This is a deterministic NLM proxy, not independently clean ground
truth. It is not called by the production data loader or training objective.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter
import torch

from src.datasets.mri_covariance import (
    covariance_profile, estimate_mri_covariance, propagated_variance_profile,
)


FULL_REFERENCE_PROXY_VERSION = 'native_complex_nlm_proxy_v1'


def complex_nlm(image, sigma_map, *, h=.5, patch_size=5, search_radius=5):
    """Shared complex weights, approximate heteroscedastic noise correction.

    Patch distance is mean |z_i-z_j|². Subtract 2*(var_i+var_j), averaged
    over the same patch, clamp to zero, and exponentiate with denominator
    h² times that expected complex noise distance. This approximation omits
    spatial cross-covariance in patch-distance calibration. It is retained
    explicitly to reproduce the validated privileged proxy candidate.

    The search is (2*radius+1)²; the center weight is the maximum noncenter
    weight. Patch averaging reflects at boundaries. Candidate matches that
    wrap around native image boundaries receive zero weight.
    """
    image, sigma_map = np.asarray(image), np.asarray(sigma_map)
    if image.ndim != 2 or not np.iscomplexobj(image) or sigma_map.shape != image.shape:
        raise ValueError('Require native complex image and matching sigma map')
    if not np.isfinite(image).all() or not np.isfinite(sigma_map).all() or np.any(sigma_map < 0):
        raise ValueError('Image/sigma must be finite and sigma nonnegative')
    if not np.isfinite(h) or h <= 0 or patch_size < 1 or patch_size % 2 != 1 or search_radius < 1:
        raise ValueError('Require h>0, odd positive patch size, and search radius>=1')
    variance = np.square(sigma_map)
    denominator = np.zeros(image.shape, np.float64)
    numerator = np.zeros(image.shape, np.complex128)
    max_weight = np.zeros(image.shape, np.float64)
    for di in range(-search_radius, search_radius+1):
        for dj in range(-search_radius, search_radius+1):
            if di == dj == 0:
                continue
            neighbor = np.roll(image, (di,dj), (0,1))
            pair_variance = variance + np.roll(variance, (di,dj), (0,1))
            distance = uniform_filter(np.abs(image-neighbor)**2, patch_size, mode='reflect')
            noise_gain = uniform_filter(2*pair_variance, patch_size, mode='reflect')
            weight = np.exp(-np.maximum(distance-noise_gain, 0)/(h*h*noise_gain+1e-30))
            if di > 0: weight[:di] = 0
            elif di < 0: weight[di:] = 0
            if dj > 0: weight[:,:dj] = 0
            elif dj < 0: weight[:,dj:] = 0
            denominator += weight
            numerator += weight*neighbor
            max_weight = np.maximum(max_weight, weight)
    numerator += max_weight*image
    denominator += max_weight
    return np.where(denominator > 1e-12, numerator/np.maximum(denominator,1e-12), image)


def estimate_full_reference_proxy(native_kspace, acquired_columns=None, *,
                                  crop_size=320, noise_metadata=None,
                                  noise_patch_size=32, h=.5,
                                  patch_size=5, search_radius=5):
    """Return raw-unit [real,imag] crop proxy and complete estimator settings.

    ``noise_metadata`` may supply the already cached output of
    ``estimate_mri_covariance``. It controls only NLM distance weighting;
    the covariance eventually fitted from bridge scores is a different object.
    No ZF, mask, normalization scale, stage-one sample, or reference mean enters
    this function. Normalizing the result requires dividing by the fresh ZF
    scale (not by its square).
    """
    raw = np.asarray(native_kspace)
    if raw.ndim != 2 or not np.iscomplexobj(raw) or not np.isfinite(raw).all():
        raise ValueError('Require finite native two-dimensional complex k-space')
    if not isinstance(crop_size,int) or crop_size < 1 or crop_size > min(raw.shape):
        raise ValueError('Invalid crop size')
    if noise_metadata is None:
        noise_metadata = estimate_mri_covariance(raw, acquired_columns=acquired_columns,
            crop_size=crop_size, patch_size=noise_patch_size)
    params = noise_metadata['corruption_params']
    if tuple(int(x) for x in params['native_shape']) != raw.shape:
        raise ValueError('Noise metadata geometry differs from acquisition')
    profile, _ = covariance_profile(params['covariance_kernel'], raw.shape)
    variance = propagated_variance_profile(profile, params['support_bounds'].tolist()).numpy()
    variance *= float(params['sigma_kspace'])**2
    image = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(raw), norm='ortho'))
    proxy = complex_nlm(image, np.sqrt(variance), h=h, patch_size=patch_size,
                        search_radius=search_radius)
    top,left = ((n-crop_size)//2 for n in raw.shape)
    crop = proxy[top:top+crop_size, left:left+crop_size]
    value = torch.from_numpy(np.stack((crop.real,crop.imag)).astype(np.float32))
    if not torch.isfinite(value).all():
        raise ValueError('Nonfinite proxy')
    return {
        'version': FULL_REFERENCE_PROXY_VERSION,
        'denoised_proxy': value,
        'native_shape': list(raw.shape), 'crop_size': crop_size,
        'h': float(h), 'patch_size': patch_size, 'search_radius': search_radius,
        'search_window_size': 2*search_radius+1, 'noise_patch_size': noise_patch_size,
        'noise_weighting_estimator': str(noise_metadata['noise_estimator']),
        'normalization': 'raw complex acquisition units; divide proxy by current ZF scale',
        'interpretation': 'privileged full-image deterministic denoised proxy, not clean ground truth',
    }
