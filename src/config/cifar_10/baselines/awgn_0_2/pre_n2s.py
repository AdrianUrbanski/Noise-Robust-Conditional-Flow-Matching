"""Plain clean CFM trained on a Noise2Self-denoised CIFAR-10 set (AWGN σ=0.2).

The "pre" arm, blind control: a Noise2Self denoiser trained on real noisy
CIFAR-10 (``denoiser_n2s.py``, no corruption knowledge) is run once, offline,
over the whole dataset (``scripts/utilities/build_denoised_zip.py``), and an
ordinary clean-data CFM is trained on the result. Identical in every other
respect to ``pre_n2n.py``; the n2n-vs-n2s FID gap here is what the noise model
is worth in the pre-processing application mode.

Build the denoised zip first:

    python scripts/utilities/build_denoised_zip.py \\
        <DENOISER_N2S_RUN> data/cifar_10/cifar10-32x32-denoised-n2s-0_2.zip

then fill ``_arm.DENOISED_N2S_ZIP`` / point it at the produced path, and train:

    python scripts/train_model.py src/config/cifar_10/baselines/awgn_0_2/pre_n2s.py
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.awgn_0_2 import _arm


def build_config() -> fdl.Config:
    return _common.pre_arm(_arm, "n2s", name="cfm_cifar10_awgn_0_2_pre_n2s")
