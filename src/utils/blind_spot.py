"""Blind-spot masking primitives for Noise2Self-style self-supervised denoising.

Noise2Self (Batson & Royer 2019) trains a denoiser without clean targets by
making the prediction at a pixel independent of that pixel's own value: the
input is masked at a subset J and the loss is taken on J only, against the
*noisy* observation there. The network cannot copy the input through, so it can
only learn the signal that the neighbourhood predicts — and under conditionally
independent, zero-mean noise that is exactly the clean signal.

The partition here is a stratified grid: exactly one pixel per ``stride×stride``
cell, chosen by a shared ``offset``. Sweeping ``offset`` over all ``stride**2``
values partitions the image exactly (see ``iter_offsets``), which is what makes
the ensemble readout in :class:`~src.models.denoiser.SelfSupervisedDenoiser`
genuinely J-invariant rather than approximately so.

The J-invariance argument needs the noise to be independent *across pixels*.
That holds for the AWGN, local-Gaussian and multiplicative-Gaussian
modes in :mod:`src.datasets.corruption_modes`, but **not** for
``BrownCorruption`` / ``AdditiveBrownCorruption``, whose Gaussian blur
correlates neighbours — there a blind-spot network can read a pixel's noise off
its neighbours and N2S degenerates toward the identity.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F

# Donut kernel: neighbourhood mean excluding the centre pixel. The centre is the
# blind spot, so it must not leak into its own replacement value.
_DONUT = torch.tensor(
    [[1.0, 1.0, 1.0],
     [1.0, 0.0, 1.0],
     [1.0, 1.0, 1.0]]
)


def iter_offsets(stride: int) -> Iterator[tuple[int, int]]:
    """Yield the ``stride**2`` (row, col) offsets whose masks partition the image."""
    for i in range(stride):
        for j in range(stride):
            yield i, j


def stratified_mask(
    shape: tuple[int, ...],
    stride: int,
    offset: tuple[int, int],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """1.0 at one pixel per ``stride×stride`` cell, 0.0 elsewhere.

    ``shape`` is (B, C, H, W); the mask is identical across batch and channels,
    so a masked pixel is blind in every channel at once. Anything less would let
    the network read the noise off the other channels of the same pixel, and the
    corruption modes here draw noise per-channel.
    """
    if stride < 2:
        raise ValueError(f"stride must be >= 2 (a stride of 1 masks everything), got {stride}")
    B, C, H, W = shape
    row, col = offset[0] % stride, offset[1] % stride
    mask = torch.zeros((1, 1, H, W), device=device, dtype=dtype)
    mask[..., row::stride, col::stride] = 1.0
    return mask.expand(B, C, H, W)


def random_offset(stride: int, generator: torch.Generator | None = None) -> tuple[int, int]:
    """Draw a uniform (row, col) offset in ``[0, stride)**2``."""
    draw = torch.randint(0, stride, (2,), generator=generator)
    return int(draw[0]), int(draw[1])


def donut_replace(y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Replace masked pixels with the mean of their 8 neighbours (Noise2Self).

    Reflect padding keeps border pixels well-defined. The divisor is the same
    donut convolution applied to a field of ones, so edge pixels are normalised
    by however many neighbours they actually have rather than by a constant 8.
    """
    kernel = _DONUT.to(device=y.device, dtype=y.dtype).view(1, 1, 3, 3)
    channels = y.shape[1]
    k = kernel.expand(channels, 1, 3, 3).contiguous()
    padded = F.pad(y, (1, 1, 1, 1), mode="reflect")
    neighbour_sum = F.conv2d(padded, k, groups=channels)
    counts = F.conv2d(F.pad(torch.ones_like(y), (1, 1, 1, 1), mode="reflect"), k, groups=channels)
    return torch.where(mask > 0, neighbour_sum / counts.clamp_min(1.0), y)


def neighbor_replace(
    y: torch.Tensor,
    mask: torch.Tensor,
    window: int = 5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace masked pixels with a random *other* pixel from a ``window×window`` box.

    The paper's deep-net recipe: masked pixels get random values rather than a
    local average, so masked and unmasked inputs share the same marginal
    statistics and the network cannot tell where the blind spots are.

    Two properties are deliberate, both for exact J-invariance:

    * The centre offset (0, 0) is excluded. Noise2Void's UPS keeps it, which
      lets a masked pixel be replaced by itself with probability 1/window²; the
      Noise2Self paper calls that out as "not quite J-invariant".
    * One offset per *pixel*, shared across channels, so the replacement is a
      real RGB pixel from the image rather than a per-channel mosaic.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError(f"window must be an odd integer >= 3, got {window}")
    B, C, H, W = y.shape
    if min(H, W) <= window:
        raise ValueError(f"window {window} must be smaller than the image ({H}x{W})")
    radius = window // 2

    rows = torch.arange(H, device=y.device).view(1, H, 1).expand(B, H, W)
    cols = torch.arange(W, device=y.device).view(1, 1, W).expand(B, H, W)
    # Draw from window**2 - 1 slots and step over the centre slot.
    slot = torch.randint(0, window * window - 1, (B, H, W), device=y.device, generator=generator)
    slot = slot + (slot >= (window * window) // 2).long()
    d_row = slot // window - radius
    d_col = slot % window - radius
    # An out-of-bounds pick is mirrored by flipping the sign of its offset
    # (row r, offset d < -r  ->  r - d, in bounds whenever the window is smaller
    # than the image). Reflecting the *coordinate* instead would map e.g. row 1,
    # offset -2 onto row 1 itself — the centre this function is meant to exclude.
    # Flipping keeps every offset non-zero.
    d_row = torch.where((rows + d_row < 0) | (rows + d_row >= H), -d_row, d_row)
    d_col = torch.where((cols + d_col < 0) | (cols + d_col >= W), -d_col, d_col)
    src_row = rows + d_row
    src_col = cols + d_col

    flat = y.reshape(B, C, H * W)
    idx = (src_row * W + src_col).reshape(B, 1, H * W).expand(B, C, H * W)
    picked = flat.gather(2, idx).reshape(B, C, H, W)
    return torch.where(mask > 0, picked, y)


def apply_replacement(
    y: torch.Tensor,
    mask: torch.Tensor,
    replacement: str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Dispatch to the configured masked-pixel replacement strategy."""
    if replacement == "donut":
        return donut_replace(y, mask)
    if replacement == "neighbor":
        return neighbor_replace(y, mask, generator=generator)
    raise ValueError(f"Unknown replacement {replacement!r}; expected 'donut' or 'neighbor'.")
