"""Arm constants — CIFAR-10 multiplicative Gaussian denoiser baselines.

Mirrors ``src/config/cifar_10/stage1/multiplicative_gaussian.py`` and its Stage 2
NR-CFM run (``stage2/multiplicative_gaussian.py``): same corruption (α=0.2,
the NR-GAN law), and the same DDPM++ backbone as the frozen
Stage 1 generator. The restorer optimizer recipe is shared across noise types
and lives in ``_common.py``.

The noise is signal-dependent, so Noisier2Noise's matched draw evaluates the
variance at the noisy observation and its readout is only approximate (see
``src/models/denoiser.py``); SCSI evaluates it at the clean estimate, where the
true forward model does. Noise2Self's independence assumption still holds.

Fill in the ``_RUN`` placeholders once the denoisers are trained.
"""

from __future__ import annotations

import fiddle as fdl

from src.config.cifar_10.clean import build_config as build_clean_config
from src.config.cifar_10.stage1.multiplicative_gaussian import build_config as build_generator_config

# --- Filled in as the pipeline progresses: names of your runs under logs/ ---
# Stage 1 output: the denoiser runs trained on the real noisy dataset.
DENOISER_N2N_RUN = None
DENOISER_N2S_RUN = None
DENOISER_SCSI_RUN = None
# Stage 2b output: build_denoised_zip.py over the real dataset.
DENOISED_N2N_ZIP = "data/cifar_10/cifar10-32x32-denoised-n2n-mult_gauss.zip"
DENOISED_N2S_ZIP = "data/cifar_10/cifar10-32x32-denoised-n2s-mult_gauss.zip"
DENOISED_SCSI_ZIP = "data/cifar_10/cifar10-32x32-denoised-scsi-mult_gauss.zip"
# ----------------------------------------------------------------------------


def backbone() -> fdl.Config:
    """A fresh copy of the generator's DDPM++ node (see ``awgn_0_2/_arm.py``)."""
    return build_generator_config().model.model


def pre_base_config() -> fdl.Config:
    """The generator's recipe on clean data, scored against clean stats."""
    return build_clean_config()


def corruption() -> fdl.Config:
    return build_generator_config().data_module.corruption
