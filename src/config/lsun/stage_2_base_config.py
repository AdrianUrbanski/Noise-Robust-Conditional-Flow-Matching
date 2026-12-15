"""Stage 2 base — auxiliary correction heads, LSUN Bedroom 128×128.

Shared architecture and training setup consumed by per-corruption configs in
src/config/lsun/stage2/. Each child config overrides:
  - model.primary_ckpt_path  (via primary_checkpoint)
  - model.corruption  and  data_module.corruption
  - name

Architecture fixed to the sweep winner:
  - aux_net receives cat([y_t, s_θ], dim=1)  →  in_channels=6
  - fixed_t = 0.95,  output_formula = "M*s+r"
  - δ ∈ [0.01, 0.1] log-uniform,  κ ∈ [0, 1] uniform
"""

import fiddle as fdl
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import RandomHorizontalFlip

from src.callbacks.fid import FIDCallback, ProximalFIDCallback
from src.callbacks.image_logger import WandbImageLoggerCallback
from src.config.schemas import ExperimentConfig, TrainingConfig
from src.datasets.corruption_modes import AWGNCorruption
from src.datasets.image_dataset import ZipImageDataModule
from src.models.architectures.ddpmpp import DDPMppUNet
from src.models.aux_correction_cfm import AuxCorrectionCFMModel


def build_config(noisy_stats_name: str | None = None) -> fdl.Config[ExperimentConfig]:
    """``noisy_stats_name``: clean-fid stats of the *noisy* training set. When given,
    checkpoints select on proximal FID — re-corrupted samples vs
    noisy data — and clean FID is logged as an oracle only. When None, select on clean FID.
    """
    max_steps = 150_000
    # Cosine period of the earlier 300k-step runs, kept so that the LR matches
    # theirs at every step up to max_steps.
    lr_t_max = 300_000

    corruption = fdl.Config(AWGNCorruption, std=0.2)

    # Must match the Stage 1 architecture exactly.
    primary_net = fdl.Config(
        DDPMppUNet,
        in_channels=3,
        image_size=128,
        base_channels=128,
        channel_mults=[1, 2, 2, 2],
        num_res_blocks=4,
        dropout=0.0,
        attn_resolutions=[16],
        two_head=False,
        gradient_checkpointing=True,
    )

    # in_channels=6: receives cat([y_t, s_θ], dim=1).
    aux_net = fdl.Config(
        DDPMppUNet,
        in_channels=6,
        image_size=128,
        base_channels=128,
        channel_mults=[1, 2, 2, 2],
        num_res_blocks=2,
        dropout=0.0,
        attn_resolutions=[16],
        two_head=True,
        vel_out_channels=3,
        score_out_channels=3,
        gradient_checkpointing=True,
    )

    model = fdl.Config(
        AuxCorrectionCFMModel,
        model=primary_net,
        aux_net=aux_net,
        image_shape=(3, 128, 128),
        partial_scheduler=fdl.Partial(CosineAnnealingLR, T_max=lr_t_max, eta_min=1e-6),
        max_steps=max_steps,
        warmup_steps=2_000,
        clip_grad_norm=1.0,
        ema_decay=0.9999,
        primary_vel_key="velocity",
        aux_mod_key="velocity",
        aux_res_key="score",
        output_formula="M*s+r",
        corruption=corruption,
        corruption_std=0.2,
        aux_weight=1.0,
        aux_delta_min=0.01,
        aux_delta_max=0.1,
        aux_delta_schedule="log_uniform",
        kappa_min=0.0,
        kappa_max=1.0,
        kappa_schedule="uniform",
        primary_ckpt_path=None,
        primary_ema=True,
        primary_vel_prefix="model.",
        freeze_primary_at=None,
        sample_n_steps=50,
        sample_time_rho=1.0,
        sample_t_cutoff=0.95,
        sample_method="heun",
        fixed_t=0.95,
    )

    data_module = fdl.Config(
        ZipImageDataModule,
        "data/lsun_bedroom/lsun_bedroom_train.zip",
        batch_size=64,
        corruption=corruption,
        transform=fdl.Config(RandomHorizontalFlip),
        size=128,
    )

    wandb_logger = fdl.Partial(WandbLogger)

    monitor = "prox_fid" if noisy_stats_name else "fid"

    checkpoints_callback = fdl.Config(
        ModelCheckpoint,
        monitor=monitor,
        mode="min",
        every_n_train_steps=5_000,
        save_top_k=3,
        save_last=True,
    )

    image_logger_callback = fdl.Config(
        WandbImageLoggerCallback,
        every_n_steps=5_000,
        num_images=16,
    )

    if noisy_stats_name:
        fid_callback = fdl.Config(
            ProximalFIDCallback,
            noisy_stats_name=noisy_stats_name,
            dataset_name="lsun_bedroom",
            dataset_res=128,
            gen_batch_size=16,
        )
    else:
        fid_callback = fdl.Config(
            FIDCallback,
            dataset_name="lsun_bedroom",
            dataset_res=128,
            gen_batch_size=16,
        )

    return fdl.Config(
        ExperimentConfig,
        "stage2_aux_cfm_lsun",
        model,
        data_module,
        training_cfg=fdl.Config(
            TrainingConfig,
            wandb_logger,
            lightning_trainer=fdl.Partial(
                L.Trainer,
                callbacks=[checkpoints_callback, image_logger_callback, fid_callback],
                max_steps=max_steps,
                precision="32-true",
                log_every_n_steps=50,
            ),
        ),
    )
