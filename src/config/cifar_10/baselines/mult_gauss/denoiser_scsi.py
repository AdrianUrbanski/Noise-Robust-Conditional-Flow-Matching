"""SCSI restoration map trained on real noisy CIFAR-10 (multiplicative Gaussian).

Identical to ``awgn_0_2/denoiser_scsi.py`` (see there for the arm's rationale) except
for the noise: everything noise-specific comes from ``mult_gauss/_arm.py``.

Usage:
    python scripts/train_model.py src/config/cifar_10/baselines/mult_gauss/denoiser_scsi.py
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.mult_gauss import _arm


def build_config() -> fdl.Config:
    return _common.denoiser_arm(_arm, "scsi", name="scsi_cifar10_mult_gauss")
