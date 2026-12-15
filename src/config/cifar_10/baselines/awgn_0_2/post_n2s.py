"""Noise2Self denoiser applied post-hoc to the frozen NR-CFM generator (AWGN σ=0.2).

The "post" arm, blind control: a Noise2Self denoiser trained on real noisy
CIFAR-10 (``denoiser_n2s.py``, no corruption knowledge) is composed with the
frozen noisy-data generator via
``DenoisedPostprocessCFMModel``. Nothing trains here — evaluate directly with
the generator's own checkpoint:

    python scripts/evaluation/compute_fid.py \\
        <generator_run> cifar10 \\
        --config_file src/config/cifar_10/baselines/awgn_0_2/post_n2s.py \\
        --num_images 50000 --use_ema --solver dopri5

``n2s_inference="direct"`` (the single-pass approximation to J-invariance)
rather than ``"masked_ensemble"`` — cheapest, and consistent with how the
Stage-1 PSNR callback already monitors this denoiser during training.
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.awgn_0_2 import _arm


def build_config() -> fdl.Config:
    return _common.post_arm(_arm, "n2s", name="cfm_cifar10_awgn_0_2_post_n2s")
