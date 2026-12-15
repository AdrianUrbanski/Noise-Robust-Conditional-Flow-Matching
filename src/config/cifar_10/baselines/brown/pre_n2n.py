"""Plain clean CFM trained on a Noisier2Noise-restored CIFAR-10 set (brown Gaussian).

Identical to ``awgn_0_2/pre_n2n.py`` (see there for the arm's rationale) except
for the noise: everything noise-specific comes from ``brown/_arm.py``.

Usage:
    python scripts/train_model.py src/config/cifar_10/baselines/brown/pre_n2n.py
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.brown import _arm


def build_config() -> fdl.Config:
    return _common.pre_arm(_arm, "n2n", name="cfm_cifar10_brown_pre_n2n")
