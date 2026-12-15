"""Plain clean CFM trained on a Noisier2Noise-denoised CIFAR-10 set (AWGN σ=0.2).

The "pre" arm: a Noisier2Noise denoiser trained on real noisy CIFAR-10
(``denoiser_n2n.py``) is run once, offline, over the whole dataset
(``scripts/utilities/build_denoised_zip.py``), and an ordinary clean-data CFM
is trained on the result — identical recipe to ``clean_adm_small.py``. The only
variable under test is where the "clean" training images came from.

Build the denoised zip first:

    python scripts/utilities/build_denoised_zip.py \\
        <DENOISER_N2N_RUN> data/cifar_10/cifar10-32x32-denoised-n2n-0_2.zip

then fill ``_arm.DENOISED_N2N_ZIP`` / point it at the produced path, and train:

    python scripts/train_model.py src/config/cifar_10/baselines/awgn_0_2/pre_n2n.py
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.awgn_0_2 import _arm


def build_config() -> fdl.Config:
    return _common.pre_arm(_arm, "n2n", name="cfm_cifar10_awgn_0_2_pre_n2n")
