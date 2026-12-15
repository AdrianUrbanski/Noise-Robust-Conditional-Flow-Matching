"""SCSI restoration map on real noisy CIFAR-10 (AWGN sigma=0.2).

Feeds the ``pre`` and ``post`` modes. Self-Consistent Stochastic Interpolants
(Modi et al., ICLR 2026; ``src/models/scsi.py``): trained only on
``batch['noisy']``, with ``AWGNCorruption.sample_matched_noise`` as the
black-box forward model -- the same corruption knowledge NR-CFM's analytic
correction uses. Paper protocol: 50k steps, 64-step transport, p = 0.9.

Usage:
    python scripts/train_model.py src/config/cifar_10/baselines/awgn_0_2/denoiser_scsi.py
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.awgn_0_2 import _arm


def build_config() -> fdl.Config:
    return _common.denoiser_arm(_arm, "scsi", name="scsi_cifar10_awgn_0_2")
