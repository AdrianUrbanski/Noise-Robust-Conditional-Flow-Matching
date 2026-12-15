"""Stage 2: learn the correction with cached per-slice Fourier covariance."""

import fiddle as fdl
from lightning.pytorch.callbacks import ModelCheckpoint

from src.callbacks.mri_numerics import MRINumericsCallback
from src.callbacks.mri_progress import MRIProgress
from src.callbacks.mri_runtime import MRIRuntime
from src.callbacks.mri_stage2_montage import MRIStage2MontageCallback
from src.callbacks.preserve_checkpoints import PreserveCheckpoints
from src.config.mri.base_config import (
    ORACLE_COVARIANCE_CACHE,
    SEED,
    backbone,
    data_module,
    training_config,
)
from src.config.schemas import ExperimentConfig
from src.datasets.mri_oracle_covariance import (
    MRI_ORACLE_COVARIANCE_VERSION,
    MRIOracleCovarianceCorruption,
)
from src.models.mri_aux_cfm import MRIAuxCorrectionCFMModel

# Set to the stage-1 run (logs/<name>) whose 300k milestone is the frozen primary. Stage 2 also
# needs the covariance cache built from that primary (README step C).
_PRIMARY_RUN_NAME = "stage1_mri"
_PRIMARY_STEP = 300_000
_PRIMARY_CKPT = f"logs/{_PRIMARY_RUN_NAME}/milestones/stage1-step={_PRIMARY_STEP:08d}.ckpt"
# Stage-1's fixed validation batch, so the same held-out PD example is shown.
_STAGE1_INPUTS = f"logs/{_PRIMARY_RUN_NAME}/montages/fixed_inputs.pt"


def _model_config(primary_ckpt_path=_PRIMARY_CKPT, max_steps=300_000, base_channels=128,
                  gradient_checkpointing=False, max_resample_gain=1.0,
                  expected_primary_step=_PRIMARY_STEP, noise_model=MRI_ORACLE_COVARIANCE_VERSION,
                  oracle_covariance_cache_dir=None) -> fdl.Config[MRIAuxCorrectionCFMModel]:
    if noise_model != MRI_ORACLE_COVARIANCE_VERSION:
        raise ValueError(f"Unknown MRI stage-two noise model {noise_model!r}")
    shared = dict(base_channels=base_channels, gradient_checkpointing=gradient_checkpointing,
                  max_resample_gain=max_resample_gain)
    return fdl.Config(
        MRIAuxCorrectionCFMModel,
        backbone(in_channels=4, vel_out_channels=2, dropout=0.1, two_head=False, **shared),
        backbone(in_channels=6, vel_out_channels=2, score_out_channels=2, dropout=0.0, two_head=True,
                 **shared),
        primary_ckpt_path=primary_ckpt_path,
        oracle_covariance_cache_dir=oracle_covariance_cache_dir,
        corruption=fdl.Config(MRIOracleCovarianceCorruption),
        expected_primary_step=expected_primary_step,
        primary_ema=True,
        image_shape=(2, 320, 320),
        max_steps=max_steps,
        warmup_steps=2_000,
        clip_grad_norm=1.0,
        ema_decay=0.9999,
        output_formula="M*s+r",
        aux_weight=1.0,
        aux_delta_min=0.01,
        aux_delta_max=0.1,
        aux_delta_schedule="log_uniform",
        kappa_min=0.0,
        kappa_max=1.0,
        kappa_schedule="uniform",
        fixed_t=0.95,
        sample_t_cutoff=0.95,
        sample_n_steps=50,
        sample_time_rho=1.0,
        # Adaptive Dormand-Prince to the cutoff; tol 1e-4 was the best setting in the CIFAR-10
        # solver ablation (scripts/evaluation/solver_ablation.py). sample_n_steps is unused by it.
        sample_method="dopri5",
        sample_atol=1e-4,
        sample_rtol=1e-4,
    )


def build_model(primary_ckpt_path, max_steps=300_000, base_channels=128, gradient_checkpointing=False,
                max_resample_gain=1.0, expected_primary_step=_PRIMARY_STEP,
                noise_model=MRI_ORACLE_COVARIANCE_VERSION) -> MRIAuxCorrectionCFMModel:
    """Build the bare model (used by the montage script)."""
    return fdl.build(_model_config(primary_ckpt_path, max_steps, base_channels, gradient_checkpointing,
                                   max_resample_gain, expected_primary_step, noise_model))


def build_config() -> fdl.Config[ExperimentConfig]:
    max_steps = 300_000

    callbacks = [
        # Stage 2 trains in fp32 without TF32 matmuls.
        fdl.Config(MRIRuntime, num_threads=4, allow_tf32_matmul=False),
        fdl.Config(MRINumericsCallback, output_dir="", max_hidden_rms=1000.0, model_attribute="aux_net"),
        fdl.Config(MRIProgress, output_dir="", stage=2),
        fdl.Config(MRIStage2MontageCallback, output_dir="montages", stage1_inputs_path=_STAGE1_INPUTS,
                   first_step=100, every_n_steps=1000, num_steps=50, seed=SEED, weights="both"),
        fdl.Config(ModelCheckpoint, every_n_train_steps=1000, filename="stage2-{step:08d}",
                   save_top_k=2, monitor="step", mode="max", save_last=True,
                   save_on_train_epoch_end=False, save_on_exception=True),
        fdl.Config(ModelCheckpoint, dirpath="milestones", every_n_train_steps=10_000,
                   filename="stage2-{step:08d}", save_top_k=-1, save_last=False,
                   save_on_train_epoch_end=False),
        # 72k is the historical reference result (README section 8). The checkpoint selected by the
        # sweep of README section 11, 120k EMA, is a regular 10k milestone and needs no entry here.
        fdl.Config(PreserveCheckpoints, output_dir="milestones", steps=[72_000], prefix="stage2"),
    ]

    return fdl.Config(
        ExperimentConfig,
        "stage2_mri",
        _model_config(max_steps=max_steps, gradient_checkpointing=True,
                      oracle_covariance_cache_dir=ORACLE_COVARIANCE_CACHE),
        data_module(
            batch_size=4,
            noise_model=MRI_ORACLE_COVARIANCE_VERSION,
            oracle_covariance_cache_dir=ORACLE_COVARIANCE_CACHE,
            primary_checkpoint_path=_PRIMARY_CKPT,
        ),
        training_cfg=training_config(callbacks=callbacks, max_steps=max_steps, precision="32-true"),
    )
