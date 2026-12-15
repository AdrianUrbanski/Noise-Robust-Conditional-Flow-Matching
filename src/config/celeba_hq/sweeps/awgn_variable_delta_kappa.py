"""δ/κ ablation sweep — CelebA-HQ 32×32, AWGN variable noise, Stage 2.

Grid search over 24 variants: aux_delta_min × aux_delta_max × kappa_min × kappa_max

    aux_delta_min:  [0.001, 0.005, 0.01]   (below current baseline of 0.01)
    aux_delta_max:  [0.1,   0.3]            (0.3 is current baseline)
    kappa_min:      [0.0,   0.5]            (0.0 = current; 0.5 = avoid near-zero κ)
    kappa_max:      [1.0,   2.0]            (1.0 = current; 2.0 = wider range)

    3 × 2 × 2 × 2 = 24 trials

Architecture fixed to the arch-sweep winner (xt_st_t input, full M, "M*s+r").
t fixed at 0.95 (fixed_t=0.95).

Fill in _PRIMARY_RUN_NAME before running Stage 2.

Usage:
    python scripts/sweeps/run_training_sweep.py \\
        src/config/celeba_hq/sweeps/awgn_variable_delta_kappa.py \\
        --n_trials 1
"""

import copy

import fiddle as fdl
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from optuna.samplers import GridSampler
from torchvision.transforms import RandomHorizontalFlip

from src.callbacks.fid import FIDCallback
from src.callbacks.early_stopping import EarlyStoppingCallback
from src.callbacks.image_logger import WandbImageLoggerCallback
from src.config.schemas import ExperimentConfig, SweepConfig, TrainingConfig
from src.datasets.corruption_modes import AWGNVariableCorruption
from src.datasets.image_dataset import ZipImageDataModule
from src.models.architectures.ddpmpp import DDPMppUNet
from src.models.flex_aux_correction_cfm import FlexAuxCorrectionCFMModel
from src.utils.checkpoint import primary_checkpoint

# ---------------------------------------------------------------------------
# Set to the Stage 1 run name before launching the sweep.
# ---------------------------------------------------------------------------
_PRIMARY_RUN_NAME: str | None = None

_STUDY_NAME = "delta_kappa_sweep_celeba_hq_32_awgn_var"

_GRID = {
    "aux_delta_min": [0.001, 0.005, 0.01],
    "aux_delta_max": [0.1,   0.3],
    "kappa_min":     [0.0,   0.5],
    "kappa_max":     [1.0,   2.0],
}


def _build_experiment_config() -> fdl.Config[ExperimentConfig]:
    max_steps = 200_000

    _primary_ckpt = primary_checkpoint(_PRIMARY_RUN_NAME, "_PRIMARY_RUN_NAME in src/config/celeba_hq/sweeps/awgn_variable_delta_kappa.py")

    corruption = fdl.Config(AWGNVariableCorruption, std_min=0.04, std_max=0.4)

    # Must match the Stage 1 architecture exactly.
    primary_net = fdl.Config(
        DDPMppUNet,
        in_channels=3,
        image_size=32,
        base_channels=128,
        channel_mults=[1, 2, 2, 2],
        num_res_blocks=4,
        dropout=0.0,
        attn_resolutions=[16],
        two_head=False,
        gradient_checkpointing=True,
    )

    # in_channels=6: receives cat([y_t, s_θ], dim=1) — arch-sweep winner.
    aux_net = fdl.Config(
        DDPMppUNet,
        in_channels=6,
        image_size=32,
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
        FlexAuxCorrectionCFMModel,
        model=primary_net,
        aux_net=aux_net,
        image_shape=(3, 32, 32),
        max_steps=max_steps,
        warmup_steps=2_000,
        clip_grad_norm=1.0,
        ema_decay=0.9999,
        primary_vel_key="velocity",
        aux_mod_key="velocity",
        aux_res_key="score",
        output_formula="M*s+r",
        corruption=corruption,
        aux_weight=1.0,
        # δ/κ defaults — overridden per-trial by _suggest.
        aux_delta_min=0.01,
        aux_delta_max=0.3,
        aux_delta_schedule="log_uniform",
        kappa_min=0.0,
        kappa_max=1.0,
        kappa_schedule="uniform",
        primary_ckpt_path=_primary_ckpt,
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
        "data/celeba_hq/celeba_hq-32x32.zip",
        batch_size=128,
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

    fid_callback = fdl.Config(FIDCallback, "celeba_hq_32", dataset_res=32)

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
        _STUDY_NAME,
        model,
        data_module,
        training_cfg=fdl.Config(
            TrainingConfig,
            wandb_logger,
            lightning_trainer=fdl.Partial(
                L.Trainer,
                callbacks=[checkpoints_callback, image_logger_callback, fid_callback, early_stopping_callback],
                max_steps=max_steps,
                strategy=fdl.Config(DDPStrategy, find_unused_parameters=True),
                precision="32-true",
                log_every_n_steps=50,
            ),
        ),
    )


def _suggest(trial, cfg: fdl.Config[ExperimentConfig]) -> fdl.Config[ExperimentConfig]:
    cfg = copy.deepcopy(cfg)

    cfg.model.aux_delta_min = trial.suggest_categorical("aux_delta_min", _GRID["aux_delta_min"])
    cfg.model.aux_delta_max = trial.suggest_categorical("aux_delta_max", _GRID["aux_delta_max"])
    cfg.model.kappa_min     = trial.suggest_categorical("kappa_min",     _GRID["kappa_min"])
    cfg.model.kappa_max     = trial.suggest_categorical("kappa_max",     _GRID["kappa_max"])

    return cfg


def build_config() -> fdl.Config[SweepConfig]:
    return fdl.Config(
        SweepConfig,
        name=_STUDY_NAME,
        build_experiment_config=_build_experiment_config,
        suggest=_suggest,
        sampler=fdl.Config(GridSampler, search_space=_GRID),
    )
