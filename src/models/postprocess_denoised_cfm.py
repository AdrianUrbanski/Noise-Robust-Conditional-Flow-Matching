"""Post-processing baseline — a noisy-data CFM whose samples are denoised afterwards.

The *post* application mode of the matched denoiser baseline (see
:mod:`src.models.denoiser`). A plain :class:`~src.models.cfm.CFMModel` trained on
the observed noisy data generates *noisy* samples; a frozen self-supervised
denoiser is then applied to each generation. Nothing here trains — both halves
come from existing runs — so this module is an evaluation wrapper only.

The point of the comparison: NR-CFM applies its correction *inside* the ODE, on
the observed bridge, where the score anchor is available. This baseline applies
an equally-informed correction *after* the fact, to the finished sample. Same
corruption knowledge, conventional plumbing.

Loading works without a checkpoint of its own. ``on_save_checkpoint`` strips the
``denoiser.*`` keys and ``on_load_checkpoint`` re-injects them, so the
**generator's own checkpoint** loads strictly into this wrapper:

    python scripts/evaluation/compute_fid.py <generator_run> cifar10 \\
        --config_file src/config/cifar_10/baselines/awgn_0_2/post_n2n.py

where the positional run name resolves ``logs/<generator_run>/`` and the config
file supplies this wrapper. Note that overriding ``generate`` puts this class on
the correction-model branch of ``compute_fid.py``, which passes no sampler
kwargs — hence the ``sample_*`` attributes below, mirroring
``AnalyticCorrectionCFMModel``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import partial
from typing import Literal

import numpy as np
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.models.cfm import CFMModel
from src.models.denoiser import SelfSupervisedDenoiser
from src.models.scsi import SCSIRestorer


class DenoisedPostprocessCFMModel(CFMModel):
    """Frozen noisy-data CFM + frozen denoiser applied to its samples.

    Args:
        model: The generator's velocity network. Its weights arrive from the
            generator run's checkpoint via the normal ``load_state_dict`` path.
        partial_denoiser: ``fdl.Partial[SelfSupervisedDenoiser]`` or
            ``fdl.Partial[SCSIRestorer]`` — anything with ``denoise``,
            ``bake_ema`` and ``method``. Built in :meth:`setup`, not
            ``__init__``, since a nested ``fdl.build`` inside a ``fdl.build``
            is illegal.
        denoiser_run_name: Resolve the denoiser checkpoint from ``logs/<run>/``
            via ``find_latest_ckpt``. Mutually exclusive with the explicit path.
        denoiser_ckpt_path: Explicit denoiser checkpoint path.
        denoiser_ema: Load the denoiser's EMA weights (the default) rather than
            its raw weights.
        sample_n_steps: ODE steps for the generator, when ``timesteps`` is not
            given explicitly.
        sample_method: ``"euler"``, ``"heun"`` or ``"dopri5"``.
        sample_atol, sample_rtol: tolerances for ``dopri5``.
    """

    def __init__(
        self,
        model,
        partial_optimizer: partial[Optimizer] = None,
        image_shape: tuple[int] = (3, 32, 32),
        partial_scheduler: partial[LRScheduler] = None,
        max_steps: int = 400_000,
        warmup_steps: int = 5_000,
        clip_grad_norm: float = 1.0,
        ema_decay: float | Sequence[float] = 0.9999,
        *,
        partial_denoiser: partial[SelfSupervisedDenoiser | SCSIRestorer] = None,
        denoiser_run_name: str | None = None,
        denoiser_ckpt_path: str | None = None,
        denoiser_ema: bool = True,
        sample_n_steps: int = 50,
        sample_method: Literal["euler", "heun", "dopri5"] = "dopri5",
        sample_atol: float = 1e-5,
        sample_rtol: float = 1e-5,
    ):
        if partial_denoiser is None:
            raise ValueError("partial_denoiser is required (an fdl.Partial[SelfSupervisedDenoiser]).")
        if (denoiser_run_name is None) == (denoiser_ckpt_path is None):
            raise ValueError(
                "Set exactly one of denoiser_run_name or denoiser_ckpt_path, "
                f"got run_name={denoiser_run_name!r}, ckpt_path={denoiser_ckpt_path!r}."
            )
        if sample_method not in ("euler", "heun", "dopri5"):
            raise ValueError(
                f"sample_method must be 'euler', 'heun' or 'dopri5', got {sample_method!r}"
            )

        super().__init__(
            model,
            partial_optimizer=partial_optimizer,
            image_shape=image_shape,
            partial_scheduler=partial_scheduler,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
            clip_grad_norm=clip_grad_norm,
            ema_decay=ema_decay,
            use_weight=False,
            use_ot_coupling=False,
        )

        self.partial_denoiser = partial_denoiser
        self.denoiser_run_name = denoiser_run_name
        self.denoiser_ckpt_path = denoiser_ckpt_path
        self.denoiser_ema = bool(denoiser_ema)

        self.sample_n_steps = sample_n_steps
        self.sample_method = sample_method
        self.sample_atol = sample_atol
        self.sample_rtol = sample_rtol

        self.denoiser: SelfSupervisedDenoiser | SCSIRestorer | None = None
        self._denoiser_frozen = False

    # --- Denoiser: build, load, freeze ---

    def setup(self, stage: str) -> None:
        """Build and freeze the denoiser.

        Deliberately not gated on ``stage == "fit"`` — this wrapper only ever
        runs at evaluation, and ``compute_fid.py`` calls ``setup("test")``.
        """
        if self._denoiser_frozen:
            return

        ckpt_path = self.denoiser_ckpt_path
        if ckpt_path is None:
            from src.utils.checkpoint import find_latest_ckpt

            ckpt_path = find_latest_ckpt(self.denoiser_run_name)
            if ckpt_path is None:
                raise FileNotFoundError(
                    f"No checkpoint found for denoiser run: {self.denoiser_run_name}"
                )

        denoiser = self.partial_denoiser()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        denoiser.load_state_dict(ckpt["state_dict"])
        if self.denoiser_ema:
            denoiser.on_load_checkpoint(ckpt)
            if denoiser._ema_weights is None:
                raise KeyError(
                    f"denoiser_ema=True but {ckpt_path} carries no 'ema_weights'. "
                    "Pass denoiser_ema=False to use the raw weights."
                )
            # Fold EMA in once instead of deep-copying the state dict per batch.
            denoiser.bake_ema()

        denoiser.requires_grad_(False)
        denoiser.eval()
        self.denoiser = denoiser
        self._denoiser_frozen = True
        print(
            f"[postprocess] denoiser frozen from {ckpt_path} "
            f"(method={denoiser.method}, ema={self.denoiser_ema})"
        )

    def train(self, mode: bool = True):
        """Keep the denoiser in eval mode whatever the wrapper does.

        The backbone carries dropout; ``requires_grad_(False)`` alone would
        leave it active and randomise every denoised sample.
        """
        super().train(mode)
        if self.denoiser is not None:
            self.denoiser.eval()
        return self

    # --- Checkpoint plumbing ---

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        state = checkpoint.get("state_dict")
        if state is not None:
            for key in [k for k in state if k.startswith("denoiser.")]:
                del state[key]

    def on_load_checkpoint(self, checkpoint):
        """Re-inject the denoiser's weights so a generator-only checkpoint loads strictly.

        This is what lets the wrapper be evaluated against the generator run's
        own checkpoint without any changes to ``compute_fid.py``. ``setup`` has
        already run by then, so ``self.state_dict()`` holds the loaded denoiser.
        """
        super().on_load_checkpoint(checkpoint)
        state = checkpoint.get("state_dict")
        if state is None:
            return
        for key, value in self.state_dict().items():
            if key.startswith("denoiser.") and key not in state:
                state[key] = value

    # --- Sampling ---

    @torch.no_grad()
    def generate(
        self,
        batch_size: int = 64,
        timesteps: Iterable[float] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Generate noisy samples with the frozen CFM, then denoise them.

        ``**kwargs`` absorbs the ``solver``/``sampler`` that ``FIDCallback`` and
        ``compute_fid`` pass unconditionally; the integrator is taken from
        ``sample_method`` instead, as for the other correction models.
        """
        if self.denoiser is None:
            raise RuntimeError("setup() has not run — the denoiser is not loaded.")

        if timesteps is None and self.sample_method != "dopri5":
            timesteps = np.linspace(0, 0.9999, self.sample_n_steps + 1)

        with self._use_ema_weights():
            noisy = self._generate_impl(
                batch_size,
                timesteps,
                solver=self.sample_method,
                sampler="default_sampler",
                atol=self.sample_atol,
                rtol=self.sample_rtol,
            )
        return self.denoiser.denoise(noisy)

    def training_step(self, batch, _batch_idx):
        raise NotImplementedError(
            "DenoisedPostprocessCFMModel is an evaluation wrapper — both halves are "
            "frozen. Train the generator and the denoiser as separate runs."
        )
