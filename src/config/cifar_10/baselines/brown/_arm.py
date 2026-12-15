"""Arm constants — CIFAR-10 brown (spatially correlated) Gaussian denoiser baselines.

Mirrors ``src/config/cifar_10/stage1/brown.py`` and its Stage 2 NR-CFM run
(``stage2/brown.py``): same corruption (σ=0.2, 5×5 kernel, blur σ=1.1), and the
same DDPM++ backbone as the frozen Stage 1 generator. The restorer optimizer
recipe is shared across noise types and lives in ``_common.py``.

The frozen generator for the post-processing modes is the Stage 1 run that
``stage2/brown.py`` corrects — a plain noisy-data ``CFMModel``, so it is the
direct analogue of the AWGN generator.

Brown noise is correlated across neighbouring pixels, which breaks Noise2Self's
J-invariance assumption: the blind spot's replacement neighbour carries the
masked pixel's noise. There are therefore no n2s arms here.

Fill in the ``_RUN`` placeholders once the denoisers are trained.
"""

from __future__ import annotations

import fiddle as fdl

from src.config.cifar_10.clean import build_config as build_clean_config
from src.config.cifar_10.stage1.brown import build_config as build_generator_config

# --- Filled in as the pipeline progresses: names of your runs under logs/ ---
# Stage 1 output: the denoiser runs trained on the real noisy dataset.
DENOISER_N2N_RUN = None
DENOISER_SCSI_RUN = None
# Stage 2b output: build_denoised_zip.py over the real dataset.
DENOISED_N2N_ZIP = "data/cifar_10/cifar10-32x32-denoised-n2n-brown.zip"
DENOISED_SCSI_ZIP = "data/cifar_10/cifar10-32x32-denoised-scsi-brown.zip"
# ----------------------------------------------------------------------------


def backbone() -> fdl.Config:
    """A fresh copy of the generator's DDPM++ node (see ``awgn_0_2/_arm.py``)."""
    return build_generator_config().model.model


def pre_base_config() -> fdl.Config:
    """The generator's recipe on clean data, scored against clean stats."""
    return build_clean_config()


def corruption() -> fdl.Config:
    return build_generator_config().data_module.corruption
