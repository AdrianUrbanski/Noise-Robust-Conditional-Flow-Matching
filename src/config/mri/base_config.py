"""Base config pieces shared by the MRI stage-1 and stage-2 configs."""

import fiddle as fdl
import lightning as L
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy

from src.config.schemas import TrainingConfig
from src.datasets.mri_dataset import MRIDataModule
from src.models.architectures.ddpmpp import DDPMppUNet

# Relative to the repo root. Preprocessing artifacts (the shared
# dataset manifest and the stage-2 covariance cache) live next to the volumes; run outputs go to
# logs/{run_name}.
FASTMRI_DIR = "data/fastmri"
DATA_ROOT = f"{FASTMRI_DIR}/singlecoil_train"
ORACLE_COVARIANCE_CACHE = f"{FASTMRI_DIR}/oracle_covariance_cache/bridge_proxy_v1"

SEED = 42


def backbone(*, in_channels, dropout, two_head, base_channels=128, gradient_checkpointing=False,
             max_resample_gain=1.0, **heads):
    """DDPM++ U-Net for 320x320 complex MRI (state channels [re, im] plus conditioning channels)."""
    return fdl.Config(
        DDPMppUNet,
        in_channels=in_channels,
        image_size=320,
        base_channels=base_channels,
        channel_mults=(1, 2, 2, 2, 2),
        num_res_blocks=2,
        dropout=dropout,
        attn_resolutions=(20,),
        two_head=two_head,
        gradient_checkpointing=gradient_checkpointing,
        max_resample_gain=max_resample_gain,
        **heads,
    )


def data_module(*, batch_size, **kwargs):
    return fdl.Config(
        MRIDataModule,
        root=DATA_ROOT,
        output_dir=FASTMRI_DIR,
        batch_size=batch_size,
        num_workers=6,
        seed=SEED,
        persistent_workers=False,  # avoid pinned-loader handle leaks when reloading epochs
        **kwargs,
    )


def training_config(*, callbacks, max_steps, precision) -> fdl.Config[TrainingConfig]:
    """W&B + CSV logging and the 2-GPU DDP Trainer recipe the experiment was run with."""
    return fdl.Config(
        TrainingConfig,
        fdl.Partial(WandbLogger),
        lightning_trainer=fdl.Partial(
            L.Trainer,
            callbacks=callbacks,
            max_steps=max_steps,
            precision=precision,
            strategy=fdl.Config(DDPStrategy, find_unused_parameters=False,
                                gradient_as_bucket_view=True, broadcast_buffers=False),
            accelerator="gpu",
            devices=2,
            log_every_n_steps=25,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            limit_val_batches=0,
            reload_dataloaders_every_n_epochs=1,
            benchmark=True,
        ),
        csv_logger=fdl.Partial(CSVLogger, name="metrics", version="train"),
    )
