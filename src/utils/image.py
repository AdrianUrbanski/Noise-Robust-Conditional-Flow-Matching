import torch
from torchvision.utils import make_grid


def normalize_to_uint8(images: torch.Tensor) -> torch.Tensor:
    """Map a batch of images (B, C, H, W) in [-1, 1] (clamped) to uint8 in [0, 255]."""
    return images.clamp(-1, 1).add(1).div(2).mul(255).round().to(torch.uint8)


def to_grid(images: torch.Tensor, nrow: int) -> torch.Tensor:
    """Convert a batch of images to a uint8 grid tensor (C, H, W)."""
    return make_grid(normalize_to_uint8(images), nrow=nrow)
