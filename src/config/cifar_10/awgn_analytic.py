"""Stage 1 — CIFAR-10 32×32, AWGN (σ = 0.2), analytic correction.

No Stage 2 is needed: the analytic correction is applied at sampling time, so
generation is clean and FID is measured against the clean CIFAR-10 stats.

Usage:
    python scripts/train_model.py src/config/cifar_10/awgn_analytic.py
"""

import fiddle as fdl

from src.callbacks.fid import FIDCallback
from src.config.cifar_10.stage_1_base_config import build_config as get_base_config
from src.datasets.corruption_modes import AWGNCorruption
from src.models.analytic_correction_cfm import AnalyticCorrectionCFMModel


def build_config():
    config = get_base_config()
    config.name = "stage1_cfm_cifar10_awgn"

    # Shared by the model (correction) and the data module (corruption).
    corruption = fdl.Config(AWGNCorruption, std=0.2)
    fdl.update_callable(config.model, AnalyticCorrectionCFMModel)
    config.model.corruption = corruption
    config.data_module.corruption = corruption

    config.training_cfg.lightning_trainer.callbacks.append(fdl.Config(FIDCallback, "cifar10", dataset_res=32))
    return config
