"""SCSI restoration map applied post-hoc to the frozen NR-CFM generator (AWGN σ=0.2).

The "post" arm for SCSI: the transport map trained on real noisy CIFAR-10
(``denoiser_scsi.py``) is composed with the frozen noisy-data generator
via ``DenoisedPostprocessCFMModel``. Nothing trains
here — evaluate directly with the generator's own checkpoint:

    python scripts/evaluation/compute_fid.py \\
        <generator_run> cifar10 \\
        --config_file src/config/cifar_10/baselines/awgn_0_2/post_scsi.py \\
        --num_images 50000 --use_ema --solver dopri5

Restoration integrates the same 64-step transport ODE used in training, so each
image costs 64 extra NFEs on top of the generator's dopri5 solve.
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.awgn_0_2 import _arm


def build_config() -> fdl.Config:
    return _common.post_arm(_arm, "scsi", name="cfm_cifar10_awgn_0_2_post_scsi")
