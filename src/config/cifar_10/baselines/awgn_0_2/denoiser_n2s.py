"""Noise2Self denoiser on real noisy CIFAR-10 (AWGN sigma=0.2).

The blind control: identical in every respect to ``denoiser_n2n.py`` except that
it uses *no* corruption information, only the assumption that the noise is
independent across pixels. The n2n-vs-n2s gap is what the noise model is worth.

Usage:
    python scripts/train_model.py src/config/cifar_10/baselines/awgn_0_2/denoiser_n2s.py
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.awgn_0_2 import _arm


def build_config() -> fdl.Config:
    return _common.denoiser_arm(_arm, "n2s", name="denoiser_cifar10_awgn_0_2_n2s")
