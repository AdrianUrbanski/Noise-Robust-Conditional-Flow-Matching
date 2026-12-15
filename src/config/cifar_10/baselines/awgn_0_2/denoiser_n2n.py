"""Noisier2Noise denoiser on real noisy CIFAR-10 (AWGN sigma=0.2).

Feeds the ``pre`` and ``post`` modes. Trained only on ``batch['noisy']``: the
extra noise draw comes from ``AWGNCorruption.sample_matched_noise``, which is
the same corruption knowledge NR-CFM's analytic correction uses.

Usage:
    python scripts/train_model.py src/config/cifar_10/baselines/awgn_0_2/denoiser_n2n.py
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.awgn_0_2 import _arm


def build_config() -> fdl.Config:
    return _common.denoiser_arm(_arm, "n2n", name="denoiser_cifar10_awgn_0_2_n2n")
