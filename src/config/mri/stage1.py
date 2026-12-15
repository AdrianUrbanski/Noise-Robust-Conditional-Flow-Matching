"""Stage 1: learn fully sampled noisy complex MRI conditioned on a ZF image."""

import fiddle as fdl
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.callbacks.mri_montage import MRIMontageCallback
from src.callbacks.mri_numerics import MRINumericsCallback
from src.callbacks.mri_progress import MRIProgress
from src.callbacks.mri_runtime import MRIRuntime
from src.config.mri.base_config import (
    SEED, backbone, data_module, training_config,
)
from src.config.schemas import ExperimentConfig
from src.models.mri_cfm import MRICFMModel


def _model_config(max_steps=300_000, base_channels=128, gradient_checkpointing=False,
                  max_resample_gain=1.0) -> fdl.Config[MRICFMModel]:
    return fdl.Config(
        MRICFMModel,
        backbone(
            in_channels=4,
            vel_out_channels=2,
            dropout=0.1,
            two_head=False,
            base_channels=base_channels,
            gradient_checkpointing=gradient_checkpointing,
            max_resample_gain=max_resample_gain,
        ),
        image_shape=(2, 320, 320),
        partial_optimizer=fdl.Partial(AdamW, lr=3e-4, weight_decay=0.01),
        partial_scheduler=fdl.Partial(CosineAnnealingLR, T_max=max_steps, eta_min=1e-4),
        max_steps=max_steps,
        warmup_steps=5_000,
        clip_grad_norm=1.0,
        ema_decay=0.9999,
        eps=1e-5,
        use_weight=True,
        use_ot_coupling=False,
    )


def build_model(max_steps=300_000, base_channels=128, gradient_checkpointing=False,
                max_resample_gain=1.0) -> MRICFMModel:
    """Build the bare model (used by the montage and precompute scripts)."""
    return fdl.build(_model_config(max_steps, base_channels, gradient_checkpointing, max_resample_gain))


def build_config() -> fdl.Config[ExperimentConfig]:
    max_steps = 300_000

    callbacks = [
        fdl.Config(MRIRuntime, num_threads=4, allow_tf32_matmul=True),
        fdl.Config(MRINumericsCallback, output_dir="", max_hidden_rms=1000.0),
        fdl.Config(MRIProgress, output_dir="", stage=1),
        # Current weights are displayed throughout stage 1 (the EMA is saved regardless).
        fdl.Config(MRIMontageCallback, output_dir="montages", first_step=100, every_n_steps=1000,
                   num_steps=30, seed=SEED, ema_start_step=max_steps + 1),
        # Rotating checkpoints sit in the run directory so `find_latest_ckpt` can resume from them.
        fdl.Config(ModelCheckpoint, every_n_train_steps=1000, filename="stage1-{step:08d}",
                   save_top_k=2, monitor="step", mode="max", save_last=True,
                   save_on_train_epoch_end=False, save_on_exception=True),
        fdl.Config(ModelCheckpoint, dirpath="milestones", every_n_train_steps=10_000,
                   filename="stage1-{step:08d}", save_top_k=-1, save_last=False,
                   save_on_train_epoch_end=False),
    ]

    return fdl.Config(
        ExperimentConfig,
        "stage1_mri",
        _model_config(max_steps),
        data_module(batch_size=5),
        training_cfg=training_config(callbacks=callbacks, max_steps=max_steps, precision="bf16-mixed"),
    )
