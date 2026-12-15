"""Noisier2Noise denoiser trained on real noisy CIFAR-10 (multiplicative Gaussian).

Identical to ``awgn_0_2/denoiser_n2n.py`` (see there for the arm's rationale) except
for the noise: everything noise-specific comes from ``mult_gauss/_arm.py``.

Usage:
    python scripts/train_model.py src/config/cifar_10/baselines/mult_gauss/denoiser_n2n.py
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.mult_gauss import _arm


def build_config() -> fdl.Config:
    return _common.denoiser_arm(_arm, "n2n", name="denoiser_cifar10_mult_gauss_n2n")
