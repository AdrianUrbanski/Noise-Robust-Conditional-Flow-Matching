"""SCSI restoration map (real-data) applied post-hoc to the frozen generator (multiplicative Gaussian).

Identical to ``awgn_0_2/post_scsi.py`` (see there for the arm's rationale) except
for the noise: everything noise-specific comes from ``mult_gauss/_arm.py``.

Usage:
    python scripts/evaluation/compute_fid.py \\
        <generator_run> cifar10 \\
        --config_file src/config/cifar_10/baselines/mult_gauss/post_scsi.py \\
        --num_images 50000 --use_ema --solver dopri5
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.mult_gauss import _arm


def build_config() -> fdl.Config:
    return _common.post_arm(_arm, "scsi", name="cfm_cifar10_mult_gauss_post_scsi")
