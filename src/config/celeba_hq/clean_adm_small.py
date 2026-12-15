"""Clean-CFM baseline — CelebA-HQ 64×64, small ADM U-Net (57M params).

The capacity-matched counterpart to the AWGN configs (``awgn/awgn_0_2.py`` and
its σ variants): same 128ch/[1,2,2,2] ADM backbone, so the clean-vs-noisy
comparison is controlled. The size (57M) is deliberately matched to the Ambient
Diffusion CelebA-HQ baseline (EDM DDPM++, ~60M; Daras et al. 2024, "How much is
a noisy image worth?", which reports clean FID 2.40 at this capacity on the
same 30k images) so NR-CFM vs Ambient Diffusion is a method-vs-method
comparison, not a capacity one.

The recipe follows the ImageNet-64 column of Table 3 in Lipman et al., *Flow
Matching for Generative Modeling* (ICLR 2023), chosen by resolution: Adam wd 0,
LR 1e-4 on a constant schedule with no warmup, plain FM MSE, bf16-mixed
precision (fp16 overflowed on the AWGN runs).

On the constant LR: ``CFMModel.configure_optimizers`` falls back to
``CosineAnnealingLR`` when ``partial_scheduler is None`` and ``max_steps > 0``, so
a constant LR must be requested explicitly with ``ConstantLR(factor=1.0)`` plus
``warmup_steps=0``.

``use_ot_coupling=False`` is faithful to Lipman et al.: their "FM w/ OT" is the
straight-line conditional OT *path* that ``CFMModel`` already uses, not
minibatch OT *coupling*.

Generation is clean, so FID is measured against the clean CelebA-HQ reference
stats ("celeba_hq_64"). Report the headline FID with the adaptive solver:

    python scripts/evaluation/compute_fid.py cfm_celeba_hq_64_clean_adm_small celeba_hq \
        --solver dopri5 --num_images 50000 --dataset_res 64

Usage:
    python scripts/train_model.py src/config/celeba_hq/clean_adm_small.py
"""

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
from src.datasets.image_dataset import ZipImageDataModule
from src.models.architectures.adm_unet import ADMUNet
from src.models.cfm import CFMModel


def build_config() -> fdl.Config[ExperimentConfig]:
    max_steps = 400_000

    # Small ADM backbone; must stay in sync with awgn/awgn_0_2.py.
    primary_net = fdl.Config(
        ADMUNet,
        in_channels=3,
        image_size=64,
        base_channels=128,
        channel_mults=[1, 2, 2, 2],
        num_res_blocks=3,
        # 0.1 for CelebA-HQ (~30k images) regularization.
        dropout=0.1,
        attn_resolutions=[16, 8],
        num_head_channels=64,
        use_scale_shift_norm=True,
        resblock_updown=True,
        two_head=False,
        gradient_checkpointing=False,
    )

    model = fdl.Config(
        CFMModel,
        primary_net,
        image_shape=(3, 64, 64),
        # Adam (AdamW with weight_decay=0 is equivalent), LR 1e-4 constant, no
        # warmup — Lipman's ImageNet-64 recipe. ConstantLR must be set
        # explicitly (see the module docstring).
        partial_optimizer=fdl.Partial(AdamW, lr=1e-4, weight_decay=0.0),
        partial_scheduler=fdl.Partial(ConstantLR, factor=1.0, total_iters=1),
        max_steps=max_steps,
        warmup_steps=0,
        clip_grad_norm=1.0,
        # 0.999 EMA (shorter than the usual 0.9999); see awgn/awgn_0_2.py.
        ema_decay=0.999,
        # Plain FM MSE objective (drop the inherited exp-distance reweight).
        use_weight=False,
        eps=1e-5,
        use_ot_coupling=False,
    )

    # No corruption: the dataset returns noisy == clean.
    # batch_size PER-GPU; 128 × 4 A100s = effective 512.
    data_module = fdl.Config(
        ZipImageDataModule,
        "data/celeba_hq/celeba_hq-64x64.zip",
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

    # Clean generation → FID against clean CelebA-HQ stats (Heun-100 monitor;
    # headline FID via dopri5, see module docstring).
    fid_callback = fdl.Config(
        FIDCallback,
        "celeba_hq_64",
        dataset_res=64,
        num_generation_steps=100,
        solver="heun",
        gen_batch_size=64,
    )

    return fdl.Config(
        ExperimentConfig,
        "cfm_celeba_hq_64_clean_adm_small",
        model,
        data_module,
        training_cfg=fdl.Config(
            TrainingConfig,
            wandb_logger,
            lightning_trainer=fdl.Partial(
                L.Trainer,
                callbacks=[checkpoints_callback, image_logger_callback, fid_callback],
                max_steps=max_steps,
                precision="bf16-mixed",
                log_every_n_steps=50,
            ),
        ),
    )
