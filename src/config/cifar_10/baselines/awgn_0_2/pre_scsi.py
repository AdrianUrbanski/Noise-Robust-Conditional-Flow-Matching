"""Plain clean CFM trained on an SCSI-restored CIFAR-10 set (AWGN σ=0.2).

The "pre" arm for SCSI, and the paper's own pipeline (Modi et al. 2026, §5.2):
restore the dataset with the trained transport map (``denoiser_scsi.py``), then
train an ordinary generative model on the result -- identical recipe to
``clean_adm_small.py``, mirroring ``pre_n2n.py``.

Build the restored zip first:

    python scripts/utilities/build_denoised_zip.py \\
        <DENOISER_SCSI_RUN> data/cifar_10/cifar10-32x32-denoised-scsi-0_2.zip \\
        --config_file src/config/cifar_10/baselines/awgn_0_2/denoiser_scsi.py

then check ``_arm.DENOISED_SCSI_ZIP`` points at the produced path, and train:

    python scripts/train_model.py src/config/cifar_10/baselines/awgn_0_2/pre_scsi.py
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.awgn_0_2 import _arm


def build_config() -> fdl.Config:
    return _common.pre_arm(_arm, "scsi", name="cfm_cifar10_awgn_0_2_pre_scsi")
