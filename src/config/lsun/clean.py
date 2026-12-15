"""Clean-data CFM baseline — LSUN Bedroom 128×128, no corruption.

Trains a standard CFMModel directly on the clean LSUN Bedroom images (no noise
in the training data). This is the FID lower bound for denoised generations:
the best a same-architecture CFM model can do when the training data is clean,
against which the noise-robust denoised results are compared.

Reuses the stage-1 base architecture/training setup unchanged; simply leaves
the corruption unset (so noisy == clean, ordinary flow matching) and measures
FID against the clean LSUN Bedroom reference stats ("lsun_bedroom").

Usage:
    python scripts/train_model.py src/config/lsun/clean.py
"""

import fiddle as fdl

from src.callbacks.fid import FIDCallback
from src.config.lsun.stage_1_base_config import build_config as get_base_config


def build_config():
    config = get_base_config()
    # No corruption: the dataset returns noisy == clean.
    config.name = "cfm_lsun_clean"
    # Clean generation → FID against clean LSUN Bedroom stats.
    config.training_cfg.lightning_trainer.callbacks.append(
        fdl.Config(FIDCallback, "lsun_bedroom", dataset_res=128, gen_batch_size=32)
    )
    return config
