"""Noisier2Noise denoiser applied post-hoc to the frozen NR-CFM generator (AWGN σ=0.2).

The "post" arm: a Noisier2Noise denoiser trained on real noisy CIFAR-10
(``denoiser_n2n.py``) is composed with the frozen noisy-data generator
via ``DenoisedPostprocessCFMModel``. Nothing trains
here — evaluate directly with the generator's own checkpoint:

    python scripts/evaluation/compute_fid.py \\
        <generator_run> cifar10 \\
        --config_file src/config/cifar_10/baselines/awgn_0_2/post_n2n.py \\
        --num_images 50000 --use_ema --solver dopri5

``n2n_inference_draws=8`` averages 8 independent matched-noise draws per image
at inference, reducing the Noisier2Noise estimator's variance beyond what the
K=1 training-time estimator gives — standard practice for final quality
numbers, at 8x the denoiser's per-image inference cost.
"""

import fiddle as fdl

from src.config.cifar_10.baselines import _common
from src.config.cifar_10.baselines.awgn_0_2 import _arm


def build_config() -> fdl.Config:
    return _common.post_arm(_arm, "n2n", name="cfm_cifar10_awgn_0_2_post_n2n")
