"""Clean-data CFM — CIFAR-10 32×32, NR-GAN comparison.

The clean-data counterpart of the ``stage1/`` configs: the same shared base
(DDPM++, optimizer, schedule, 400k steps) with no corruption, so the dataset
returns noisy == clean and this is ordinary flow matching. The Ambient Diffusion
comparison uses ``clean_adm_small.py`` instead.

Evaluate with the NR-GAN protocol:

    python scripts/evaluation/compute_fid.py <run_name> cifar10_test \\
        --num_images 10000 --solver dopri5

Usage:
    python scripts/train_model.py src/config/cifar_10/clean.py
"""

import fiddle as fdl

from src.callbacks.fid import FIDCallback
from src.config.cifar_10.stage_1_base_config import build_config as get_base_config


def build_config():
    config = get_base_config()
    config.name = "cfm_cifar10_clean"
    # Clean generation → FID against clean CIFAR-10 stats.
    config.training_cfg.lightning_trainer.callbacks.append(fdl.Config(FIDCallback, "cifar10", dataset_res=32))
    return config
