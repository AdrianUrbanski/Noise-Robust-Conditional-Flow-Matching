"""Backbone-matched clean-CFM baseline — CIFAR-10 32×32, small ADM U-Net.

The recipe follows the CIFAR-10 setup of Lipman et al., *Flow Matching for
Generative Modeling* (ICLR 2023): Adam wd 0, LR 5e-4 polynomial decay, 45k
warmup, effective batch 256, ~400k steps, 32-bit precision, plain FM MSE. Two
differences: (i) the ADM U-Net is downsized to ~55M params (128ch, [1,2,2,2],
3 res-blocks, attn@16) to match the AWGN backbone in ``awgn/awgn_0_2.py``, and
(ii) dropout is 0.1 (the standard DDPM CIFAR-10 value, Ho et al. 2020; Lipman
uses 0.0), matched to the AWGN and CelebA-HQ configs. This is the clean baseline
for the NR-CFM vs Ambient Diffusion comparison: clean and noisy runs share the
~55.7M EDM DDPM++ capacity that Daras et al. 2024 ("How much is a noisy image
worth?") use for CIFAR-10, so the clean-vs-noisy gap is method, not model size.

``use_ot_coupling=False`` is faithful to Lipman et al.: their "FM w/ OT" is the
straight-line conditional OT *path* that ``CFMModel`` already uses, not
minibatch OT *coupling*.

Generation is clean, so FID is measured against the clean CIFAR-10 reference stats
("cifar10"). Report the headline FID with the paper-faithful adaptive solver:

    python scripts/evaluation/compute_fid.py cfm_cifar10_clean_adm_small cifar10 \
        --solver dopri5 --num_images 50000

Usage:
    python scripts/train_model.py src/config/cifar_10/clean_adm_small.py
"""

import fiddle as fdl
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import PolynomialLR
from torchvision.transforms import RandomHorizontalFlip

from src.callbacks.early_stopping import EarlyStoppingCallback
from src.callbacks.fid import FIDCallback
from src.callbacks.image_logger import WandbImageLoggerCallback
from src.config.schemas import ExperimentConfig, TrainingConfig
from src.datasets.image_dataset import ZipImageDataModule
from src.models.architectures.adm_unet import ADMUNet
from src.models.cfm import CFMModel


def build_config() -> fdl.Config[ExperimentConfig]:
    max_steps = 400_000
    warmup_steps = 45_000

    # Small ADM / Dhariwal-Nichol U-Net (~55M params), capacity-matched to the
    # Ambient Diffusion CIFAR-10 baseline (EDM DDPM++, ~55.7M; Daras et al. 2024).
    # Matches awgn/awgn_0_2.py so the clean and AWGN runs share a backbone.
    primary_net = fdl.Config(
        ADMUNet,
        in_channels=3,
        image_size=32,
        base_channels=128,
        channel_mults=[1, 2, 2, 2],
        num_res_blocks=3,
        # 0.1 = standard DDPM CIFAR-10 value (Ho et al. 2020; Lipman uses 0.0);
        # matches awgn/awgn_0_2.py and the CelebA-HQ configs.
        dropout=0.1,
        attn_resolutions=[16],
        num_head_channels=64,
        use_scale_shift_norm=True,
        resblock_updown=True,
        two_head=False,
        gradient_checkpointing=False,
    )

    model = fdl.Config(
        CFMModel,
        primary_net,
        image_shape=(3, 32, 32),
        # Adam (AdamW with weight_decay=0 is equivalent), LR 5e-4 (paper).
        partial_optimizer=fdl.Partial(AdamW, lr=5e-4, weight_decay=0.0),
        # Polynomial (linear, power=1) decay to ~0 over the post-warmup steps.
        partial_scheduler=fdl.Partial(PolynomialLR, total_iters=max_steps - warmup_steps, power=1.0),
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        clip_grad_norm=1.0,
        ema_decay=0.9999,
        # Plain FM MSE objective (drop clean.py's inherited exp-distance reweight).
        use_weight=False,
        eps=1e-5,
        use_ot_coupling=False,
    )

    # No corruption: the dataset returns noisy == clean.
    # batch_size is PER-GPU; 64 × 4 A100s = effective 256 (paper).
    data_module = fdl.Config(
        ZipImageDataModule,
        "data/cifar_10/cifar10-32x32.zip",
        batch_size=64,
        transform=fdl.Config(RandomHorizontalFlip),
    )

    wandb_logger = fdl.Partial(WandbLogger)

    checkpoints_callback = fdl.Config(
        ModelCheckpoint,
        monitor="fid",
        mode="min",
        every_n_train_steps=5_000,
        save_top_k=2,
        save_last=True,
    )

    image_logger_callback = fdl.Config(
        WandbImageLoggerCallback,
        every_n_steps=5_000,
        num_images=16,
    )

    # Clean generation → FID against clean CIFAR-10 stats. Heun-100 is a cheap,
    # well-correlated monitor for checkpoint selection; the headline FID is
    # computed separately with the adaptive dopri5 solver (see module docstring).
    fid_callback = fdl.Config(
        FIDCallback,
        "cifar10",
        dataset_res=32,
        num_generation_steps=100,
        solver="heun",
    )

    early_stopping_callback = fdl.Config(
        EarlyStoppingCallback,
        monitor="fid",
        patience=10,
        mode="min",
        warmup_steps=100_000,
        divergence_threshold=50.0,
    )

    return fdl.Config(
        ExperimentConfig,
        "cfm_cifar10_clean_adm_small",
        model,
        data_module,
        training_cfg=fdl.Config(
            TrainingConfig,
            wandb_logger,
            lightning_trainer=fdl.Partial(
                L.Trainer,
                callbacks=[checkpoints_callback, image_logger_callback, fid_callback, early_stopping_callback],
                max_steps=max_steps,
                precision="32-true",
                log_every_n_steps=50,
            ),
        ),
    )
