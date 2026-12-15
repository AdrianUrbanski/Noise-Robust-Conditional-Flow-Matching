"""Stage 1 base — primary velocity network, LSUN Bedroom 128×128.

Shared architecture and training setup consumed by per-corruption configs in
src/config/lsun/stage1/. Each child config overrides:
  - data_module.corruption
  - name
  - training_cfg.lightning_trainer.callbacks  (appends a FIDCallback for the corruption)

The checkpoint produced here is loaded by src/config/lsun/stage_2_base_config.py.

Usage:
    python scripts/train_model.py src/config/lsun/stage1/<corruption>.py
"""

import fiddle as fdl
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import RandomHorizontalFlip

from src.callbacks.image_logger import WandbImageLoggerCallback
from src.config.schemas import ExperimentConfig, TrainingConfig
from src.datasets.image_dataset import ZipImageDataModule
from src.models.architectures.ddpmpp import DDPMppUNet
from src.models.cfm import CFMModel


def build_config(
    max_steps: int = 200_000,
    eta_min: float = 5e-5,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
) -> fdl.Config[ExperimentConfig]:
    """The defaults approximate, over 200k steps, the LR of the earlier runs
    (AdamW 1e-4, cosine to 1e-6 over 500k, stopped manually at about 200k).
    """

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

    model = fdl.Config(
        CFMModel,
        primary_net,
        image_shape=(3, 128, 128),
        partial_optimizer=fdl.Partial(AdamW, lr=lr, weight_decay=weight_decay),
        partial_scheduler=fdl.Partial(CosineAnnealingLR, T_max=max_steps, eta_min=eta_min),
        max_steps=max_steps,
        warmup_steps=5_000,
        clip_grad_norm=1.0,
        ema_decay=0.9999,
    )

    data_module = fdl.Config(
        ZipImageDataModule,
        "data/lsun_bedroom/lsun_bedroom_train.zip",
        batch_size=64,
        transform=fdl.Config(RandomHorizontalFlip),
        size=128,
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

    return fdl.Config(
        ExperimentConfig,
        "stage1_cfm_lsun",
        model,
        data_module,
        training_cfg=fdl.Config(
            TrainingConfig,
            wandb_logger,
            lightning_trainer=fdl.Partial(
                L.Trainer,
                callbacks=[checkpoints_callback, image_logger_callback],
                max_steps=max_steps,
                precision="bf16-mixed",
                log_every_n_steps=50,
            ),
        ),
    )
