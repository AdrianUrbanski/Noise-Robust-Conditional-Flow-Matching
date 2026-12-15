from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F


class CorruptionMode(ABC):
    def __call__(self, image: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        return self.corrupt_with_params(image, seed)[0]

    @abstractmethod
    def corrupt_with_params(self, image: torch.Tensor, seed: int | None) -> tuple[torch.Tensor, dict]:
        """Corrupt a single (C, H, W) image deterministically via seed.

        Returns (corrupted, params) where params holds the per-sample random
        draws (e.g. sigma, mask, alpha) needed to reproduce matched auxiliary
        noise for DSM training.  Scalar params are 0-dim tensors so the
        dataloader can stack them into (B,) tensors automatically.
        """
        ...

    @abstractmethod
    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        """Sample fresh noise whose distribution matches this corruption mode.

        reference is a batched (B, C, H, W) tensor.  params contains the
        batched per-sample draws from corrupt_with_params (scalars as (B,),
        masks as (B, C, H, W)).  For signal-dependent modes, reference is
        used as the signal proxy.

        Returns noise of shape (B, C, H, W) with fresh randomness but the
        same covariance structure as the corruption that produced the batch.
        """
        ...

    def noise_variance(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        """Per-element noise variance diag Σ(reference); diagnostics only.

        Defined for the diagonal Gaussian modes.  Pass the *clean* image to get
        the true Σ(x), or the observation to get the proxy used by
        ``sample_matched_noise`` during Stage 2 training.
        """
        raise NotImplementedError(f"{type(self).__name__} does not expose noise_variance.")

    def apply_covariance(self, x: torch.Tensor, reference: torch.Tensor, params: dict) -> torch.Tensor:
        """Σ(reference)·x, with the covariance itself, not its square root.

        The default covers diagonal covariances; spatially correlated modes
        override it. ``reference`` is the signal proxy, as in ``sample_matched_noise``.
        """
        return self.noise_variance(reference, params) * x


def _gaussian_kernel2d(kernel_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError('brown_kernel_size must be a positive odd integer.')
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2.0
    g1 = torch.exp(-0.5 * (coords / max(float(sigma), 1e-6)) ** 2)
    kernel = torch.outer(g1, g1)
    return kernel / kernel.pow(2).sum().sqrt().clamp_min(1e-8)


def _depthwise_filter(x: torch.Tensor, kernel2d: torch.Tensor) -> torch.Tensor:
    # Accepts (C, H, W) or (B, C, H, W)
    squeeze = x.ndim == 3
    if squeeze:
        x = x.unsqueeze(0)
    channels = x.shape[1]
    k = kernel2d.to(device=x.device, dtype=x.dtype).view(1, 1, *kernel2d.shape)
    k = k.expand(channels, 1, k.shape[-2], k.shape[-1]).contiguous()
    pad = kernel2d.shape[-1] // 2
    out = F.conv2d(F.pad(x, (pad, pad, pad, pad), mode='reflect'), k, groups=channels)
    return out.squeeze(0) if squeeze else out


def _param_or_default(params: dict, key: str, default: float, reference: torch.Tensor) -> torch.Tensor:
    """Broadcastable (B, 1, 1, 1) view of a collated param, or the instance default.

    Only safe for corruption modes whose parameter is fixed at construction: the
    batch value and the instance value agree, so a missing key costs nothing.
    The per-sample ``*Variable*`` modes must NOT use this — there the draw only
    exists in ``corruption_params``, and silently substituting a default would
    fabricate a different noise level. They keep indexing ``params`` directly so
    the KeyError is loud.
    """
    value = params.get(key)
    if value is None:
        return torch.as_tensor(default, device=reference.device, dtype=reference.dtype)
    return value.to(reference).view(-1, 1, 1, 1)


def _blur_covariance(x: torch.Tensor, kernel2d: torch.Tensor) -> torch.Tensor:
    """K·Kᵀ·x for the blur K = ``_depthwise_filter``.

    Reflect padding makes K non-symmetric, so Kᵀ is taken as the vector-Jacobian
    product of the (linear) filter rather than as another blur.
    """
    _, adjoint = torch.func.vjp(lambda u: _depthwise_filter(u, kernel2d), torch.zeros_like(x))
    return _depthwise_filter(adjoint(x)[0], kernel2d)


def _unit_intensity(x: torch.Tensor) -> torch.Tensor:
    """u = (clip(x, -1, 1) + 1) / 2: pixel brightness in [0, 1]."""
    return (x.clamp(-1.0, 1.0) + 1.0) * 0.5


class AWGNCorruption(CorruptionMode):
    """Additive white Gaussian noise with fixed standard deviation."""

    def __init__(self, std: float = math.sqrt(0.1)):
        self.std = std

    def corrupt_with_params(self, image: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        corrupted = image + self.std * torch.empty_like(image).normal_(generator=rng)
        return corrupted, {'sigma': torch.tensor(self.std)}

    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        return self.std * torch.randn_like(reference)

    def noise_variance(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        return torch.full_like(reference, self.std ** 2)


class AWGNVariableCorruption(CorruptionMode):
    """AWGN with per-sample sigma drawn uniformly from [std_min, std_max]."""

    def __init__(self, std_min: float = 0.05, std_max: float = math.sqrt(0.1)):
        self.std_min = std_min
        self.std_max = std_max

    def corrupt_with_params(self, image: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        sigma = torch.empty(()).uniform_(self.std_min, self.std_max, generator=rng)
        corrupted = image + sigma.item() * torch.empty_like(image).normal_(generator=rng)
        return corrupted, {'sigma': sigma}

    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        # params['sigma'] is (B,) after dataloader collation
        sigma = params['sigma'].to(reference).view(-1, 1, 1, 1)
        return sigma * torch.randn_like(reference)

    def noise_variance(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        sigma = params['sigma'].to(reference).view(-1, 1, 1, 1)
        return (sigma ** 2).expand_as(reference)


class LocalGaussianCorruption(CorruptionMode):
    """Gaussian noise confined to a fixed-size rectangular patch."""

    def __init__(self, std: float = math.sqrt(0.1), patch_size: int | None = None):
        self.std = std
        self.patch_size = patch_size  # None -> min(H, W) // 4 at call time

    def corrupt_with_params(self, image: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
        if image.ndim != 3:
            raise ValueError('LocalGaussianCorruption requires a (C, H, W) tensor.')
        _, H, W = image.shape
        patch = self.patch_size if self.patch_size is not None else min(H, W) // 4
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        top = int(torch.randint(0, max(H - patch + 1, 1), (), generator=rng).item())
        left = int(torch.randint(0, max(W - patch + 1, 1), (), generator=rng).item())
        noise = self.std * torch.empty_like(image).normal_(generator=rng)
        mask = torch.zeros_like(image)
        mask[:, top:top + patch, left:left + patch] = 1.0
        return image + mask * noise, {'sigma': torch.tensor(self.std), 'mask': mask}

    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        # params['sigma'] is (B,), params['mask'] is (B, C, H, W)
        sigma = params['sigma'].to(reference).view(-1, 1, 1, 1)
        return params['mask'].to(reference) * sigma * torch.randn_like(reference)

    def noise_variance(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        sigma = params['sigma'].to(reference).view(-1, 1, 1, 1)
        return params['mask'].to(reference) * sigma ** 2


class LocalGaussianVariableCorruption(CorruptionMode):
    """Gaussian noise in a patch with per-sample random size and sigma."""

    def __init__(
        self,
        std_min: float = 0.05,
        std_max: float = math.sqrt(0.1),
        patch_size_min: int = 8,
        patch_size_max: int = 16,
    ):
        self.std_min = std_min
        self.std_max = std_max
        self.patch_size_min = patch_size_min
        self.patch_size_max = patch_size_max

    def corrupt_with_params(self, image: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
        if image.ndim != 3:
            raise ValueError('LocalGaussianVariableCorruption requires a (C, H, W) tensor.')
        _, H, W = image.shape
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        patch = int(torch.randint(self.patch_size_min, self.patch_size_max + 1, (), generator=rng).item())
        sigma = torch.empty(()).uniform_(self.std_min, self.std_max, generator=rng)
        top = int(torch.randint(0, max(H - patch + 1, 1), (), generator=rng).item())
        left = int(torch.randint(0, max(W - patch + 1, 1), (), generator=rng).item())
        noise = sigma.item() * torch.empty_like(image).normal_(generator=rng)
        mask = torch.zeros_like(image)
        mask[:, top:top + patch, left:left + patch] = 1.0
        return image + mask * noise, {'sigma': sigma, 'mask': mask}

    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        sigma = params['sigma'].to(reference).view(-1, 1, 1, 1)
        return params['mask'].to(reference) * sigma * torch.randn_like(reference)

    def noise_variance(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        sigma = params['sigma'].to(reference).view(-1, 1, 1, 1)
        return params['mask'].to(reference) * sigma ** 2


class BrownCorruption(CorruptionMode):
    """Spatially correlated (brown) Gaussian noise via Gaussian blur."""

    def __init__(self, std: float = math.sqrt(0.1), brown_kernel_size: int = 5, brown_blur_sigma: float = 1.0):
        self.std = std
        self.kernel_size = brown_kernel_size
        self.blur_sigma = brown_blur_sigma

    def corrupt_with_params(self, image: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        white = torch.empty_like(image).normal_(generator=rng)
        kernel = _gaussian_kernel2d(self.kernel_size, self.blur_sigma, image.device, image.dtype)
        return image + self.std * _depthwise_filter(white, kernel), {}

    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        kernel = _gaussian_kernel2d(self.kernel_size, self.blur_sigma, reference.device, reference.dtype)
        return self.std * _depthwise_filter(torch.randn_like(reference), kernel)

    def apply_covariance(self, x: torch.Tensor, reference: torch.Tensor, params: dict) -> torch.Tensor:
        kernel = _gaussian_kernel2d(self.kernel_size, self.blur_sigma, x.device, x.dtype)
        return self.std ** 2 * _blur_covariance(x, kernel)


class AdditiveBrownCorruption(CorruptionMode):
    """White + spatially correlated Gaussian noise."""

    def __init__(
        self,
        white_std: float = math.sqrt(0.05),
        brown_std: float = math.sqrt(0.05),
        brown_kernel_size: int = 5,
        brown_blur_sigma: float = 1.0,
    ):
        self.white_std = white_std
        self.brown_std = brown_std
        self.kernel_size = brown_kernel_size
        self.blur_sigma = brown_blur_sigma

    def corrupt_with_params(self, image: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        white = torch.empty_like(image).normal_(generator=rng)
        brown_white = torch.empty_like(image).normal_(generator=rng)
        kernel = _gaussian_kernel2d(self.kernel_size, self.blur_sigma, image.device, image.dtype)
        return image + self.white_std * white + self.brown_std * _depthwise_filter(brown_white, kernel), {}

    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        kernel = _gaussian_kernel2d(self.kernel_size, self.blur_sigma, reference.device, reference.dtype)
        return self.white_std * torch.randn_like(reference) + self.brown_std * _depthwise_filter(torch.randn_like(reference), kernel)

    def apply_covariance(self, x: torch.Tensor, reference: torch.Tensor, params: dict) -> torch.Tensor:
        kernel = _gaussian_kernel2d(self.kernel_size, self.blur_sigma, x.device, x.dtype)
        return self.white_std ** 2 * x + self.brown_std ** 2 * _blur_covariance(x, kernel)


class MultiplicativeGaussianCorruption(CorruptionMode):
    """Signal-dependent multiplicative Gaussian noise, the NR-GAN benchmark law.

    Var = alpha^2 * u^2 with u = (clip(x, -1, 1) + 1) / 2 in [0, 1] (Kaneko & Harada
    2020, Eq. 4, applied on [0, 1] in their code).
    """

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha

    def corrupt_with_params(self, image: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        corrupted = image + self.alpha * _unit_intensity(image) * torch.empty_like(image).normal_(generator=rng)
        return corrupted, {'alpha': torch.tensor(self.alpha)}

    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        # Fall back to the instance alpha when params are absent: a dataset of
        # *generated* noisy images is loaded with corruption=None and therefore
        # carries no corruption_params, but alpha is fixed here anyway.
        alpha = _param_or_default(params, 'alpha', self.alpha, reference)
        return alpha * _unit_intensity(reference) * torch.randn_like(reference)

    def noise_variance(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        alpha = _param_or_default(params, 'alpha', self.alpha, reference)
        return (alpha * _unit_intensity(reference)) ** 2


class MultiplicativeGaussianVariableCorruption(CorruptionMode):
    """Multiplicative Gaussian noise with per-sample alpha in [alpha_min, alpha_max]."""

    def __init__(self, alpha_min: float = 0.05, alpha_max: float = 0.3):
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max

    def corrupt_with_params(self, image: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        alpha = torch.empty(()).uniform_(self.alpha_min, self.alpha_max, generator=rng)
        corrupted = image + alpha.item() * _unit_intensity(image) * torch.empty_like(image).normal_(generator=rng)
        return corrupted, {'alpha': alpha}

    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        alpha = params['alpha'].to(reference).view(-1, 1, 1, 1)
        return alpha * _unit_intensity(reference) * torch.randn_like(reference)

    def noise_variance(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        alpha = params['alpha'].to(reference).view(-1, 1, 1, 1)
        return (alpha * _unit_intensity(reference)) ** 2


class AdditiveMulitiplicativeGaussianCorruption(CorruptionMode):
    """Independent additive plus multiplicative Gaussian noise.

    Var = additive_std^2 + alpha^2 * u^2 with u = (clip(x, -1, 1) + 1) / 2, the NR-GAN
    benchmark law.
    """

    def __init__(self, additive_std: float = math.sqrt(0.05), alpha: float = 0.2):
        self.additive_std = additive_std
        self.alpha = alpha

    def corrupt_with_params(self, image: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        eps_add = torch.empty_like(image).normal_(generator=rng)
        eps_mul = torch.empty_like(image).normal_(generator=rng)
        corrupted = image + self.additive_std * eps_add + self.alpha * _unit_intensity(image) * eps_mul
        return corrupted, {'alpha': torch.tensor(self.alpha)}

    def sample_matched_noise(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        alpha = _param_or_default(params, 'alpha', self.alpha, reference)
        return self.additive_std * torch.randn_like(reference) + alpha * _unit_intensity(reference) * torch.randn_like(reference)

    def noise_variance(self, reference: torch.Tensor, params: dict) -> torch.Tensor:
        alpha = _param_or_default(params, 'alpha', self.alpha, reference)
        return self.additive_std ** 2 + (alpha * _unit_intensity(reference)) ** 2
