import fiddle as fdl
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import ConstantLR
from torchvision.transforms import RandomHorizontalFlip

from src.callbacks.fid import FIDCallback
from src.callbacks.image_logger import WandbImageLoggerCallback
from src.config.schemas import ExperimentConfig, TrainingConfig
from src.datasets.corruption_modes import AWGNCorruption
from src.datasets.image_dataset import ZipImageDataModule
from src.models.analytic_correction_cfm import AnalyticCorrectionCFMModel
from src.models.architectures.adm_unet import ADMUNet


def build_config() -> fdl.Config[ExperimentConfig]:
    max_steps = 400_000

    # Small ADM / Dhariwal-Nichol U-Net (57M params), capacity-matched to the
    # Ambient Diffusion CelebA-HQ baseline (EDM DDPM++, ~60M; Daras et al. 2024,
    # "How much is a noisy image worth?") so the NR-CFM vs Ambient Diffusion
    # comparison is method-vs-method, not confounded by model size. Matches
    # clean_adm_small.py so the AWGN experiments share the clean baseline's
    # backbone. Dropping the 32×32 attention level and gradient checkpointing
    # makes this ~3-5× faster per step than the 192ch ImageNet-64 model;
    # Daras et al. reach 2.40 clean FID at this capacity on the
    # same 30k images, so the dataset does not need more.
    primary_net = fdl.Config(
        ADMUNet,
        in_channels=3,
        image_size=64,
        base_channels=128,
        channel_mults=[1, 2, 2, 2],
        num_res_blocks=3,
        # 0.1 for CelebA-HQ (~30k images) regularization; matches
        # clean_adm_small.py and the repo's DDPM++ CelebA configs.
        dropout=0.1,
        attn_resolutions=[16, 8],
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
        image_shape=(3, 64, 64),
        # Optimizer recipe matches clean_adm_small.py (Lipman
        # ImageNet-64, Table 3):
        # Adam (AdamW wd=0 is equivalent), LR 1e-4, constant schedule, no warmup.
        # ConstantLR(factor=1.0) is required because leaving partial_scheduler=None
        # would silently fall back to CosineAnnealingLR.
        partial_optimizer=fdl.Partial(AdamW, lr=1e-4, weight_decay=0.0),
        partial_scheduler=fdl.Partial(ConstantLR, factor=1.0, total_iters=1),
        max_steps=max_steps,
        warmup_steps=0,
        clip_grad_norm=1.0,
        # 0.999 EMA (shorter than the usual 0.9999): the requeue-EMA-reset bug
        # on run 362999 showed shorter averaging samples noticeably better here
        # (FID 11.4 vs 12.9).
        ema_decay=0.999,
        # Plain FM MSE objective — matches clean_adm_small.py and the CIFAR-10 AWGN
        # configs (the default True would apply the exp-distance reweight).
        use_weight=False,
        eps=1e-5,
        use_ot_coupling=False,
        corruption=corruption,
    )

    # batch_size PER-GPU; 128 × 4 A100s = effective 512 (matches the Ambient
    # Diffusion baseline's batch). The 57M backbone fits comfortably without
    # gradient checkpointing.
    data_module = fdl.Config(
        ZipImageDataModule,
        "data/celeba_hq/celeba_hq-64x64.zip",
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

    fid_callback = fdl.Config(FIDCallback, "celeba_hq_64", dataset_res=64)

    return fdl.Config(
        ExperimentConfig,
        "cfm_celeba_hq_64_awgn_0_2",
        model,
        data_module,
        training_cfg=fdl.Config(
            TrainingConfig,
            wandb_logger,
            lightning_trainer=fdl.Partial(
                L.Trainer,
                callbacks=[checkpoints_callback, image_logger_callback, fid_callback],
                max_steps=max_steps,
                # bf16: A100-native, fp32 dynamic range. fp16 ("16-mixed") overflowed
                # after ~27k steps under the previous 3e-4 recipe.
                precision="bf16-mixed",
                log_every_n_steps=50,
            ),
        ),
    )
