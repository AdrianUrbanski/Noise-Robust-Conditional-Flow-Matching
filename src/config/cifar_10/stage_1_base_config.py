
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


def build_config() -> fdl.Config[ExperimentConfig]:
    max_steps = 400_000

    primary_net = fdl.Config(
        DDPMppUNet,
        in_channels=3,
        image_size=32,
        base_channels=128,
        channel_mults=[1, 2, 2, 2],
        num_res_blocks=2,
        dropout=0.1,
        attn_resolutions=[16],
        two_head=False,
        gradient_checkpointing=True,
    )

    model = fdl.Config(
        CFMModel,
        primary_net,
        image_shape=(3, 32, 32),
        partial_optimizer=fdl.Partial(AdamW, lr=3e-4, weight_decay=0.01),
        partial_scheduler=fdl.Partial(CosineAnnealingLR, T_max=max_steps, eta_min=1e-4),
        max_steps=max_steps,
        warmup_steps=5_000,
        clip_grad_norm=1.0,
        ema_decay=0.9999,
        eps=1e-5,
        use_ot_coupling=False,
    )

    data_module = fdl.Config(
        ZipImageDataModule,
        "data/cifar_10/cifar10-32x32.zip",
        batch_size=128,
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

    return fdl.Config(
        ExperimentConfig,
        "stage1_cfm_cifar10",
        model,
        data_module,
        training_cfg=fdl.Config(
            TrainingConfig,
            wandb_logger,
            lightning_trainer=fdl.Partial(
                L.Trainer,
                callbacks=[checkpoints_callback, image_logger_callback],
                max_steps=max_steps,
                precision="32-true",
                log_every_n_steps=50,
            ),
        ),
    )
