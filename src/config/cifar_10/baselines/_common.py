"""Shared builders for the matched denoiser baselines — CIFAR-10.

These configs answer "why not just denoise?" with a like-for-like pipeline: the
same corruption knowledge NR-CFM uses, spent on a conventional self-supervised
denoiser instead of a correction on the observed bridge. See
:mod:`src.models.denoiser` for the objectives and
:mod:`src.models.postprocess_denoised_cfm` for the post-processing wrapper.

Two application modes, each with a Noisier2Noise (``n2n``), a Noise2Self
(``n2s``) and a Self-Consistent Stochastic Interpolant (``scsi``,
:mod:`src.models.scsi`) arm. SCSI uses the corruption the way NR-CFM does — as a
noise model to simulate from — but spends it on a learned transport map
y → x rather than a one-shot denoiser:

``pre``
    Denoiser trained on the real noisy dataset, run over that dataset offline
    (``scripts/utilities/build_denoised_zip.py``), and an ordinary clean-data CFM
    trained on the result. Built by overriding ``data_module.zip_file`` on the
    clean baseline.
``post``
    Denoiser trained on the real noisy dataset, applied to the samples of a
    frozen noisy-data CFM. Evaluation only — :func:`build_post_config`.

Backbone choice is per arm, not global: each denoiser uses the same network as
the NR-CFM run it is compared against, so no one can attribute the gap to
capacity.

FID reference stats: every mode here ultimately
generates **clean** images, so all of them score against the real clean CIFAR-10
stats (``"cifar10"``). The denoiser runs themselves get no ``FIDCallback`` at
all — a denoiser has nothing to generate. That is the *training-time* reference
(checkpointing / early stopping); the reported numbers use the clean test
stats (``"cifar10_test"``) for the NR-GAN protocol (non-AWGN noise types).

Noise types
-----------
Each noise type is one subpackage (``awgn_0_2/``, ``brown/``, ``mult_gauss/``).
Everything noise-specific lives in its ``_arm.py``; the per-arm files there are
one-line calls to :func:`denoiser_arm` / :func:`post_arm` / :func:`pre_arm`,
identical across noise types except for the ``_arm`` import and the run name.
An ``_arm`` module must define:

``corruption()``
    Fresh corruption node — the same one the generator was trained under.
``backbone()``
    Fresh backbone node, identical to the generator's (the post modes load the
    generator's checkpoint into it, and the denoisers reuse it so they are
    capacity-matched).
``pre_base_config()``
    The clean-data CFM the *pre* arms train on the denoised zip: the generator's
    recipe with no corruption, scored against the clean stats.
``DENOISER_{N2N,N2S,SCSI}_RUN``,
``DENOISED_{N2N,N2S,SCSI}_ZIP``
    Pipeline outputs, filled in as stages finish.

``brown/`` has no ``n2s`` arms: its spatially correlated noise violates
Noise2Self's pixel-independence assumption.

To add a noise type: copy ``mult_gauss/``, edit its ``_arm.py``, and rename the
``name=`` / ``_arm`` import in the arm files (``sed s/mult_gauss/<tag>/g`` does both).
"""

from __future__ import annotations

from types import ModuleType

import fiddle as fdl
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import PolynomialLR

from src.callbacks.denoiser_metrics import DenoiserImageLoggerCallback, DenoiserPSNRCallback
from src.callbacks.early_stopping import EarlyStoppingCallback
from src.callbacks.fid import FIDCallback
from src.config.schemas import ExperimentConfig, TrainingConfig
from src.datasets.image_dataset import ZipImageDataModule
from src.models.denoiser import SelfSupervisedDenoiser
from src.models.postprocess_denoised_cfm import DenoisedPostprocessCFMModel
from src.models.scsi import SCSIRestorer

CLEAN_ZIP = "data/cifar_10/cifar10-32x32.zip"
CLEAN_FID_STATS = "cifar10"

# --- Restorer training recipe, shared by every noise type --------------------
# Lipman optimizer recipe of awgn/awgn_0_2.py (Adam wd 0, LR 5e-4, polynomial
# decay, effective batch 256, 32-bit). Held fixed across noise types so the only
# thing that varies within a noise type's table is *how* the corruption knowledge
# is spent, and across tables only the corruption.
#
# Denoising converges far faster than generation, so the denoiser runs are half
# the length of the 400k-step generative runs and lean on early stopping. The
# patience below is 10 checks x 5k steps = 50k steps without a PSNR improvement,
# which is generous — an under-trained baseline would be a fair objection.
DENOISER_MAX_STEPS = 200_000
# 45k/400k in awgn_0_2.py, held proportional at the shorter denoiser length.
DENOISER_WARMUP_STEPS = 22_500
# Per-GPU; 64 x 4 A100s = effective 256, matching awgn_0_2.py.
BATCH_SIZE = 64

# SCSI follows its paper's protocol (Modi et al. 2026, App. D.2): 50k steps with
# a 64-step transport ODE per step, which makes each step ~20x a denoiser step.
# LR 5e-4 already matches the paper. Warmup held proportional, as above.
SCSI_MAX_STEPS = 50_000
SCSI_WARMUP_STEPS = 5_625
SCSI_TRANSPORT_STEPS = 64

# Short arm tag -> SelfSupervisedDenoiser/SCSIRestorer method name.
METHODS = {"n2n": "noisier2noise", "n2s": "noise2self", "scsi": "scsi"}


def optimizer() -> fdl.Partial:
    return fdl.Partial(AdamW, lr=5e-4, weight_decay=0.0)


def scheduler(max_steps: int, warmup_steps: int) -> fdl.Partial:
    return fdl.Partial(PolynomialLR, total_iters=max_steps - warmup_steps, power=1.0)


# --- Per-arm entry points (called by the <noise>/*.py arm files) -------------


def denoiser_arm(arm: ModuleType, method: str, *, name: str) -> fdl.Config[ExperimentConfig]:
    """``denoiser_{method}.py``: a restorer trained on the real noisy dataset."""
    if method == "scsi":
        return build_scsi_config(
            name=name,
            backbone=arm.backbone(),
            corruption=arm.corruption(),
            partial_optimizer=optimizer(),
            partial_scheduler=scheduler(SCSI_MAX_STEPS, SCSI_WARMUP_STEPS),
            batch_size=BATCH_SIZE,
            warmup_steps=SCSI_WARMUP_STEPS,
            max_steps=SCSI_MAX_STEPS,
            transport_steps=SCSI_TRANSPORT_STEPS,
        )
    return build_denoiser_config(
        name=name,
        backbone=arm.backbone(),
        method=METHODS[method],
        # Also for Noise2Self: the data module needs it to produce batch['noisy'].
        corruption=arm.corruption(),
        partial_optimizer=optimizer(),
        partial_scheduler=scheduler(DENOISER_MAX_STEPS, DENOISER_WARMUP_STEPS),
        batch_size=BATCH_SIZE,
        warmup_steps=DENOISER_WARMUP_STEPS,
        max_steps=DENOISER_MAX_STEPS,
    )


def post_arm(arm: ModuleType, method: str, *, name: str) -> fdl.Config[ExperimentConfig]:
    """Evaluation-only ``post_{method}.py``: frozen generator + frozen restorer.

    ``n2n_inference_draws=8`` averages 8 independent matched-noise draws per
    image, reducing the Noisier2Noise estimator's variance beyond the K=1
    training-time estimator — standard practice for final quality numbers.
    ``n2s_inference="direct"`` is the single-pass approximation to J-invariance,
    consistent with how the PSNR callback monitors Noise2Self during training.
    """
    method_kwargs = {
        "n2n": dict(n2n_inference_draws=8),
        "n2s": dict(n2s_inference="direct"),
        "scsi": dict(scsi_transport_steps=SCSI_TRANSPORT_STEPS),
    }[method]
    return build_post_config(
        name=name,
        generator_backbone=arm.backbone(),
        denoiser_backbone=arm.backbone(),
        method=METHODS[method],
        corruption=arm.corruption(),
        denoiser_run_name=getattr(arm, f"DENOISER_{method.upper()}_RUN"),
        **method_kwargs,
    )


def pre_arm(arm: ModuleType, method: str, *, name: str) -> fdl.Config[ExperimentConfig]:
    """``pre_{method}.py``: the generator's clean-data recipe on a denoised zip."""
    return build_pre_config(
        base_config=arm.pre_base_config(),
        name=name,
        denoised_zip=getattr(arm, f"DENOISED_{method.upper()}_ZIP"),
    )


def build_denoiser_config(
    *,
    name: str,
    backbone: fdl.Config,
    method: str,
    corruption: fdl.Config | None,
    zip_file: str = CLEAN_ZIP,
    partial_optimizer: fdl.Partial,
    partial_scheduler: fdl.Partial,
    batch_size: int,
    warmup_steps: int,
    max_steps: int = DENOISER_MAX_STEPS,
    image_shape: tuple[int, int, int] = (3, 32, 32),
    n2n_alpha: float = 1.0,
    n2s_mask_stride: int = 5,
    precision: str = "32-true",
) -> fdl.Config[ExperimentConfig]:
    """A self-supervised denoiser run."""
    model = fdl.Config(
        SelfSupervisedDenoiser,
        backbone,
        image_shape=image_shape,
        partial_optimizer=partial_optimizer,
        partial_scheduler=partial_scheduler,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        clip_grad_norm=1.0,
        ema_decay=0.9999,
        method=method,
        # Noise2Self needs no corruption; passing it anyway would be harmless but
        # misleading about what the arm is allowed to know.
        corruption=corruption if method == "noisier2noise" else None,
        n2n_alpha=n2n_alpha,
        n2s_mask_stride=n2s_mask_stride,
        n2s_replacement="neighbor",
        # Residual only for Noisier2Noise; see SelfSupervisedDenoiser's ``residual``.
        residual=method == "noisier2noise",
    )
    return _build_restorer_experiment(
        name=name,
        model=model,
        corruption=corruption,
        zip_file=zip_file,
        batch_size=batch_size,
        max_steps=max_steps,
        precision=precision,
    )


def build_scsi_config(
    *,
    name: str,
    backbone: fdl.Config,
    corruption: fdl.Config,
    zip_file: str = CLEAN_ZIP,
    partial_optimizer: fdl.Partial,
    partial_scheduler: fdl.Partial,
    batch_size: int,
    warmup_steps: int,
    max_steps: int,
    transport_steps: int = 64,
    mixture_p: float = 0.9,
    interpolants_per_transport: int = 2,
    image_shape: tuple[int, int, int] = (3, 32, 32),
    precision: str = "32-true",
) -> fdl.Config[ExperimentConfig]:
    """A Self-Consistent Stochastic Interpolant restoration run (Modi et al. 2026).

    Same data, monitoring and checkpoint selection as :func:`build_denoiser_config`
    — only the model differs. Defaults follow the paper's App. D.2: 64 transport
    steps, mixture p = 0.9, two interpolants per transported batch. The model
    carries the corruption too: it is SCSI's black-box forward model.
    """
    model = fdl.Config(
        SCSIRestorer,
        backbone,
        image_shape=image_shape,
        partial_optimizer=partial_optimizer,
        partial_scheduler=partial_scheduler,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        clip_grad_norm=1.0,
        ema_decay=0.9999,
        corruption=corruption,
        transport_steps=transport_steps,
        mixture_p=mixture_p,
        interpolants_per_transport=interpolants_per_transport,
    )
    return _build_restorer_experiment(
        name=name,
        model=model,
        corruption=corruption,
        zip_file=zip_file,
        batch_size=batch_size,
        max_steps=max_steps,
        precision=precision,
    )


def _build_restorer_experiment(
    *,
    name: str,
    model: fdl.Config,
    corruption: fdl.Config | None,
    zip_file: str,
    batch_size: int,
    max_steps: int,
    precision: str,
) -> fdl.Config[ExperimentConfig]:
    """Data module, monitoring callbacks and trainer config shared by every
    restoration run (Noisier2Noise, Noise2Self, SCSI)."""
    # No RandomHorizontalFlip: the corruption is seeded by sample index while the
    # transform draws from the global RNG, so flipping would pair a fixed noise
    # field with a changing image. Harmless for the generative runs, but a
    # denoiser is trained to invert exactly that pairing.
    data_module = fdl.Config(
        ZipImageDataModule,
        zip_file,
        batch_size=batch_size,
        corruption=corruption,
    )

    callbacks = [
        fdl.Config(
            ModelCheckpoint,
            monitor="psnr",
            mode="max",
            every_n_train_steps=5_000,
            save_top_k=2,
            save_last=True,
        ),
        fdl.Config(DenoiserImageLoggerCallback, every_n_steps=5_000, num_images=8),
        # PSNR against batch['clean'] is a MONITORING signal only; the loss never
        # sees a clean image. See src/callbacks/denoiser_metrics.py.
        fdl.Config(DenoiserPSNRCallback, every_n_steps=5_000),
        fdl.Config(
            EarlyStoppingCallback,
            monitor="psnr",
            patience=10,
            mode="max",
            warmup_steps=25_000,
        ),
    ]
    return fdl.Config(
        ExperimentConfig,
        name,
        model,
        data_module,
        training_cfg=fdl.Config(
            TrainingConfig,
            fdl.Partial(WandbLogger),
            lightning_trainer=fdl.Partial(
                L.Trainer,
                callbacks=callbacks,
                max_steps=max_steps,
                precision=precision,
                log_every_n_steps=50,
            ),
        ),
    )


def build_post_config(
    *,
    name: str,
    generator_backbone: fdl.Config,
    denoiser_backbone: fdl.Config,
    method: str,
    corruption: fdl.Config,
    denoiser_run_name: str,
    image_shape: tuple[int, int, int] = (3, 32, 32),
    sample_method: str = "dopri5",
    sample_n_steps: int = 50,
    n2n_alpha: float = 1.0,
    n2n_inference_draws: int = 1,
    n2s_mask_stride: int = 5,
    n2s_inference: str = "direct",
    scsi_transport_steps: int = 64,
) -> fdl.Config[ExperimentConfig]:
    """An evaluation-only wrapper: frozen noisy-data CFM + frozen denoiser.

    ``method`` is ``"noisier2noise"``, ``"noise2self"`` or ``"scsi"``; the n2n /
    n2s kwargs are ignored for SCSI and vice versa. Nothing here trains. ``max_steps`` and the data module are placeholders that
    keep ``ExperimentConfig`` well-formed; only ``cfg.model`` is ever built, by
    ``scripts/evaluation/compute_fid.py``. Evaluate with the **generator's** run
    name as the positional argument, so its checkpoint is the one loaded:

        python scripts/evaluation/compute_fid.py <generator_run> cifar10 \\
            --config_file <this file> --num_images 50000
    """
    if method == "scsi":
        partial_denoiser = fdl.Partial(
            SCSIRestorer,
            denoiser_backbone,
            image_shape=image_shape,
            corruption=corruption,
            transport_steps=scsi_transport_steps,
        )
    else:
        partial_denoiser = fdl.Partial(
            SelfSupervisedDenoiser,
            denoiser_backbone,
            image_shape=image_shape,
            method=method,
            corruption=corruption if method == "noisier2noise" else None,
            n2n_alpha=n2n_alpha,
            n2n_inference_draws=n2n_inference_draws,
            n2s_mask_stride=n2s_mask_stride,
            n2s_replacement="neighbor",
            n2s_inference=n2s_inference,
            residual=method == "noisier2noise",
        )
    model = fdl.Config(
        DenoisedPostprocessCFMModel,
        generator_backbone,
        image_shape=image_shape,
        partial_denoiser=partial_denoiser,
        denoiser_run_name=denoiser_run_name,
        denoiser_ema=True,
        sample_method=sample_method,
        sample_n_steps=sample_n_steps,
    )

    data_module = fdl.Config(ZipImageDataModule, CLEAN_ZIP, batch_size=64)

    return fdl.Config(
        ExperimentConfig,
        name,
        model,
        data_module,
        training_cfg=fdl.Config(
            TrainingConfig,
            fdl.Partial(WandbLogger),
            lightning_trainer=fdl.Partial(
                L.Trainer,
                callbacks=[],
                max_steps=0,
                precision="32-true",
                log_every_n_steps=50,
            ),
        ),
    )


def build_pre_config(
    *,
    base_config: fdl.Config[ExperimentConfig],
    name: str,
    denoised_zip: str,
) -> fdl.Config[ExperimentConfig]:
    """A plain clean-data CFM trained on a denoised zip.

    A five-line delta on the clean baseline. Two invariants:
    ``corruption`` stays unset (the denoised images *are* the targets), and FID
    is scored against the **real** clean CIFAR-10 stats — never against the
    denoiser's own output distribution, which would only measure how well the
    student copied the denoiser.
    """
    config = base_config
    config.data_module.zip_file = denoised_zip
    config.name = name
    for callback in config.training_cfg.lightning_trainer.callbacks:
        if fdl.get_callable(callback) is FIDCallback:
            assert callback.dataset_name == CLEAN_FID_STATS, (
                f"pre-processing baselines must score against the real clean stats "
                f"{CLEAN_FID_STATS!r}, got {callback.dataset_name!r}"
            )
    return config
