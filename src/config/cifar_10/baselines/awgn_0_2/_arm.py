"""Arm constants — CIFAR-10 AWGN σ=0.2 denoiser baselines.

Everything here mirrors ``src/config/cifar_10/awgn/awgn_0_2.py``, the NR-CFM run
these baselines are compared against: same ~55M ADM U-Net, same corruption. The
restorer optimizer recipe is shared across noise types and lives in
``_common.py``. The only thing that varies across the baseline table is *how*
the corruption knowledge is spent.

The frozen generator for the post-processing modes is that same run. It was
trained by ``AnalyticCorrectionCFMModel``, which does not override
``training_step`` — the network is a plain noisy-bridge CFM, and its checkpoint
loads into a plain ``CFMModel``.

Fill in the ``_RUN`` placeholders once the denoisers are trained.
"""

from __future__ import annotations

import fiddle as fdl

from src.config.cifar_10.awgn.awgn_0_2 import build_config as build_generator_config
from src.config.cifar_10.clean_adm_small import build_config as build_clean_config
from src.datasets.corruption_modes import AWGNCorruption

SIGMA = 0.2

# --- Filled in as the pipeline progresses: names of your runs under logs/ ---
# Stage 1 output: the denoiser runs trained on the real noisy dataset.
DENOISER_N2N_RUN = None
DENOISER_N2S_RUN = None
DENOISER_SCSI_RUN = None
# Stage 2b output: build_denoised_zip.py over the real dataset.
DENOISED_N2N_ZIP = "data/cifar_10/cifar10-32x32-denoised-n2n-0_2.zip"
DENOISED_N2S_ZIP = "data/cifar_10/cifar10-32x32-denoised-n2s-0_2.zip"
DENOISED_SCSI_ZIP = "data/cifar_10/cifar10-32x32-denoised-scsi-0_2.zip"
# ----------------------------------------------------------------------------


def backbone() -> fdl.Config:
    """A fresh copy of the generator's ~55M ADM U-Net node.

    Taken from the generator config itself rather than restated, so the post
    modes' strict checkpoint load and the denoisers' capacity match cannot drift.
    """
    return build_generator_config().model.model


def pre_base_config() -> fdl.Config:
    """The backbone-matched clean baseline the pre arms retrain on denoised zips."""
    return build_clean_config()


def corruption() -> fdl.Config:
    return fdl.Config(AWGNCorruption, std=SIGMA)
