"""AWGN denoising baseline — CIFAR-10 32×32, small ADM U-Net, analytic correction.

Trains the ``AnalyticCorrectionCFMModel`` on AWGN-corrupted CIFAR-10 with a small
ADM / Dhariwal-Nichol U-Net (128ch, [1,2,2,2], 3 res-blocks, attn@16 → ~55M
params), capacity-matched to the ~55.7M EDM DDPM++ that Daras et al. 2024 ("How
much is a noisy image worth?", §5.3) use for their CIFAR-10 baselines, so the
NR-CFM vs Ambient Diffusion comparison is method-vs-method, not confounded by
model size. Mirrors the CelebA-HQ downsize (``celeba_hq/awgn/awgn_0_2.py``) and
pairs with the backbone-matched clean baseline ``clean_adm_small.py``. The
optimizer recipe follows the Lipman ADM setup (Adam wd 0, LR 5e-4 polynomial
decay, 45k warmup, effective batch 256, ~400k steps, 32-bit precision, plain FM
MSE), with dropout 0.1 — the standard DDPM CIFAR-10 value (Ho et al. 2020; Lipman
uses 0.0), matched to the CelebA-HQ configs so both datasets share the same
regularization.

The velocity field is fit on the observed noisy bridge; the analytic correction
ŝ = σ²·g_θ is applied at sampling time, so generation is clean and FID is measured
against the clean CIFAR-10 reference stats ("cifar10").

This module is the base config for the AWGN sweep: ``awgn_0_1.py`` and
``awgn_0_05.py`` derive from it and only override the corruption std and name.

Usage:
    python scripts/train_model.py src/config/cifar_10/awgn/awgn_0_2.py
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
from src.datasets.corruption_modes import AWGNCorruption
from src.datasets.image_dataset import ZipImageDataModule
from src.models.analytic_correction_cfm import AnalyticCorrectionCFMModel
from src.models.architectures.adm_unet import ADMUNet


def build_config() -> fdl.Config[ExperimentConfig]:
    max_steps = 400_000
    warmup_steps = 45_000

    # Small ADM / Dhariwal-Nichol U-Net (~55M params), capacity-matched to the
    # Ambient Diffusion CIFAR-10 baseline (EDM DDPM++, ~55.7M; Daras et al. 2024,
    # "How much is a noisy image worth?") so NR-CFM vs Ambient Diffusion is a
    # method comparison, not a model-size one. Same knob-turn as the CelebA-HQ
    # downsize (256→128 base, keep [1,2,2,2], 2→3 res-blocks); a 55M model at
    # 32×32 batch 64/GPU fits an A100 without gradient checkpointing.
    primary_net = fdl.Config(
        ADMUNet,
        in_channels=3,
        image_size=32,
        base_channels=128,
        channel_mults=[1, 2, 2, 2],
        num_res_blocks=3,
        # 0.1 = standard DDPM CIFAR-10 value (Ho et al. 2020; Lipman uses 0.0);
        # matches the CelebA-HQ configs so both datasets share regularization.
        dropout=0.1,
        attn_resolutions=[16],
        num_head_channels=64,
        use_scale_shift_norm=True,
        resblock_updown=True,
        two_head=False,
        gradient_checkpointing=False,
    )

    corruption = fdl.Config(AWGNCorruption, std=0.2)

    model = fdl.Config(
        AnalyticCorrectionCFMModel,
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
        # Plain FM MSE objective.
        use_weight=False,
        eps=1e-5,
        use_ot_coupling=False,
        corruption=corruption,
        # Adaptive Dormand-Prince (torchdiffeq) for generation. The model's
        # sample_method drives generate(); the FIDCallback solver arg is ignored.
        sample_method="dopri5",
    )

    # batch_size is PER-GPU; 64 × 4 A100s = effective 256 (paper).
    data_module = fdl.Config(
        ZipImageDataModule,
        "data/cifar_10/cifar10-32x32.zip",
        batch_size=64,
        corruption=corruption,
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

    # Analytic correction → clean generation → FID against clean CIFAR-10 stats.
    # Generation uses the model's adaptive dopri5 solver (sample_method above);
    # the callback's solver/num_generation_steps args are ignored by generate().
    fid_callback = fdl.Config(FIDCallback, "cifar10", dataset_res=32)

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
        "cfm_cifar10_awgn_0_2",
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
