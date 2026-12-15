"""AnalyticCorrectionCFMModel wrapper for LSUN Bedroom stage-1 AWGN.

Reuses the DDPMppUNet architecture and data/callback setup from the stage-1
AWGN config, but wraps it in AnalyticCorrectionCFMModel so that the analytic
Tweedie projection sampler is used when computing FID.

Usage (NR-GAN protocol):
    python scripts/evaluation/compute_fid.py <run_name> lsun_test \\
        --config_file src/config/lsun/awgn_analytic.py \\
        --num_images 10000 --dataset_res 128 --solver dopri5
"""

import fiddle as fdl

from src.config.lsun.awgn import (
    build_config as get_awgn_config,
)
from src.models.analytic_correction_cfm import AnalyticCorrectionCFMModel


def build_config():
    config = get_awgn_config()
    base_model = config.model
    corruption = config.data_module.corruption

    config.model = fdl.Config(
        AnalyticCorrectionCFMModel,
        base_model.model,
        image_shape=(3, 128, 128),
        max_steps=base_model.max_steps,
        warmup_steps=base_model.warmup_steps,
        clip_grad_norm=base_model.clip_grad_norm,
        ema_decay=base_model.ema_decay,
        corruption=corruption,
    )
    config.name = "stage1_cfm_lsun_awgn_analytic"
    return config
