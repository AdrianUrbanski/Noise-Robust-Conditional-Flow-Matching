"""Auxiliary-correction CFM — joint primary + learned-correction training.

Generalises AnalyticCorrectionCFMModel by replacing the fixed analytic
correction g_t = σ²·s_θ with a learned correction field

    g_φ(y, t) = M_φ ⊙ s_θ + r_φ   or   M_φ ⊙ (s_θ + r_φ)

where the score anchor s_θ = (t·v_θ − y) / (1−t) is stop-gradiented during
auxiliary training (§8.3 of the no-score technical note).  M_φ and r_φ are
the two output heads of a single DDPMppUNet backbone (``two_head=True``).

The aux_net always receives ``cat([y_t, s_θ], dim=1)`` as input (the
architecture-sweep winner), so it must be configured with
``in_channels = 2 * image_channels`` (e.g. 6 for RGB 3-channel images).

Training objective (paper eq. 19–20):

    L(θ, φ) = L_v(θ) + λ_aux · L_aux(θ_sg, φ)

    L_v   = E[‖v_θ(Y_t, t) − (Z − X₀)‖²]      primary noisy-bridge loss
    L_aux = E[‖ν(H, t, δ, κ) − Δ‖²]            auxiliary regression loss
    Δ     = √δ · t · ξ,  ξ ~ N(0, Σ_ω)          further-corruption increment
    H     = Y_t + κ·Δ                             auxiliary interpolant
    ν     = −κδt² g_φ(H, t)                      asymptotic prediction (δ→0)

With ``aux_loss_type="direct"`` the κ/δ objective is replaced by a regression on
the noise draw that built Y_t, with a single-output aux_net F and g_φ = c·F:

    L_aux = E[‖((1−t) g_φ(Y_t, t) + Σ(Z) X₀) / c‖²]

Its minimiser is g* = −E[Σ(Z) X₀ | Y_t]/(1−t), which by Stein's identity in X₀ is
∇·(M p_t)/p_t with M(y) = E[Σ(Z) | Y_t = y] — the same target as above, without
the δ → 0 limit.

κ (kappa) and δ (delta) are sampled per-batch from configurable ranges; κ ≠ 0
ensures a non-degenerate population minimiser (paper §A.7).

After ``freeze_primary_at`` gradient steps the primary network is frozen and
only the correction heads continue to update.

Inference uses a Heun (or Euler) ODE and returns x1_proposed from the final step,
using the rho-warped schedule with t_cutoff from AnalyticCorrectionCFMModel.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)

from src.datasets.corruption_modes import CorruptionMode
from src.models.analytic_correction_cfm import AnalyticCorrectionCFMModel
from src.models.cfm import CFMModel


class AuxCorrectionCFMModel(AnalyticCorrectionCFMModel):
    """Primary velocity + learned auxiliary correction, trained jointly.

    The aux_net always receives ``cat([y_t, s_θ], dim=1)`` as input and must
    be built with ``in_channels = 2 * image_channels`` (e.g. 6 for RGB) and
    ``two_head=True`` so that both M_φ and r_φ heads are available.

    Args:
        model: Primary velocity network v̄_θ.  May return a plain tensor or a
            dict; ``primary_vel_key`` selects the tensor when a dict is returned.
        aux_net: Correction network; must have ``in_channels = 2 * image_channels``
            and ``two_head=True``.  Returns a dict with ``aux_mod_key`` / ``aux_res_key``
            or a plain tensor (2·C channels, split via chunk).
        primary_vel_key: Dict key to extract v_θ when ``model`` returns a dict.
        aux_mod_key: Dict key for M_φ (pointwise score modulation).
        aux_res_key: Dict key for r_φ (residual correction field).
        output_formula: How M, s, and r are combined.  ``"M*s+r"`` (default) or
            ``"M*(s+r)"``.
        corruption: Optional CorruptionMode for drawing matched-noise samples
            ξ ~ N(0, Σ_ω).  When None, uses isotropic Gaussian with
            ``corruption_std``.
        corruption_std: σ for the fallback isotropic noise.
        aux_weight: Loss weight λ_aux in L = L_v + λ_aux·L_aux.
        aux_delta_min / aux_delta_max: Range for δ (further-corruption scale).
        aux_delta_schedule: ``"log_uniform"`` (default) or ``"uniform"``.
        kappa_min / kappa_max: Range for κ (perturbation-level weight in the
            auxiliary loss).  Defaults [0.0, 1.0] reproduce the original
            U[0, 1] behaviour.  Set kappa_min > 0 to exclude near-zero κ.
        kappa_schedule: ``"uniform"`` (default) or ``"log_uniform"``.
            ``"log_uniform"`` requires ``kappa_min > 0``.
        primary_ckpt_path: Optional path to a stage-1 checkpoint.  When set,
            primary weights are loaded and immediately frozen; only ``aux_net``
            is optimized.
        primary_ema: Use EMA weights from the stage-1 checkpoint (recommended).
        primary_vel_prefix: Key prefix to strip from the checkpoint state-dict
            when loading non-EMA weights (default ``"model."``).
        freeze_primary_at: Freeze the primary network after this many gradient
            steps.  Not needed when ``primary_ckpt_path`` is set.
        sample_n_steps: Default ODE steps for generation.
        sample_time_rho: Power applied to the uniform time grid.
        sample_t_cutoff: Dense steps cover [0, t_cutoff]; one final step to 1.0.
        sample_method: ``"heun"`` (default), ``"euler"``, or ``"dopri5"``
            (adaptive Dormand-Prince via torchdiffeq).
        sample_atol, sample_rtol: Absolute/relative tolerances for ``"dopri5"``.
        fixed_t: t value used for every training step (default 0.95).
        aux_oracle_signal: Diagnostic only.  Evaluate the signal-dependent
            covariance of ξ at the *clean* image (``batch["clean"]``) instead of
            the noisy observation z.  Unavailable in the real setting; it
            isolates the bias from using z as the signal proxy.  No effect for
            signal-independent corruptions.
        aux_loss_type: ``"perturbation"`` (default, κ/δ objective) or
            ``"direct"`` (regression on Σ·X₀; aux_net has a single output read
            from ``aux_mod_key``, and the κ, δ and ``output_formula`` settings
            are unused).
        direct_scale: c in g_φ = c·F for ``"direct"``; also divides the residual.
            A fixed constant of about the RMS noise variance.  It does not move
            the minimiser, only the magnitude F and the loss have to represent.
    """

    def __init__(
        self,
        model,
        aux_net,
        *,
        partial_optimizer: partial[Optimizer] | None = None,
        image_shape: tuple[int, ...] = (3, 32, 32),
        partial_scheduler=None,
        max_steps: int = 200_000,
        warmup_steps: int = 5_000,
        clip_grad_norm: float = 1.0,
        ema_decay: float = 0.9999,
        # Network interface
        primary_vel_key: str = "velocity",
        aux_mod_key: str = "velocity",
        aux_res_key: str = "score",
        output_formula: str = "M*s+r",
        # Corruption / aux-increment sampling
        corruption: CorruptionMode | None = None,
        corruption_std: float = 0.2,
        # Auxiliary further-corruption loss
        aux_weight: float = 1.0,
        aux_delta_min: float = 0.01,
        aux_delta_max: float = 0.1,
        aux_delta_schedule: str = "log_uniform",
        kappa_min: float = 0.0,
        kappa_max: float = 1.0,
        kappa_schedule: str = "uniform",
        # Primary checkpoint (stage-2 / aux-only training)
        primary_run_name: str | None = None,
        primary_ckpt_path: str | None = None,
        primary_ema: bool = True,
        primary_vel_prefix: str = "model.",
        # Phase / freeze
        freeze_primary_at: int | None = None,
        # Sampling
        sample_n_steps: int = 50,
        sample_time_rho: float = 1.0,
        sample_t_cutoff: float = 0.95,
        sample_method: str = "heun",
        sample_atol: float = 1e-5,
        sample_rtol: float = 1e-5,
        # Training t
        fixed_t: float = 0.95,
        aux_oracle_signal: bool = False,
        aux_loss_type: str = "perturbation",
        direct_scale: float = 1.0,
    ):
        if output_formula not in ("M*s+r", "M*(s+r)"):
            raise ValueError(f"output_formula must be 'M*s+r' or 'M*(s+r)', got {output_formula!r}")
        if sample_method not in ("heun", "euler", "dopri5"):
            raise ValueError(
                f"sample_method must be 'heun', 'euler', or 'dopri5', got {sample_method!r}"
            )
        if kappa_schedule not in ("uniform", "log_uniform"):
            raise ValueError(f"kappa_schedule must be 'uniform' or 'log_uniform', got {kappa_schedule!r}")
        if kappa_schedule == "log_uniform" and kappa_min <= 0:
            raise ValueError("kappa_schedule='log_uniform' requires kappa_min > 0")
        if aux_loss_type not in ("perturbation", "direct"):
            raise ValueError(f"aux_loss_type must be 'perturbation' or 'direct', got {aux_loss_type!r}")
        if direct_scale <= 0:
            raise ValueError(f"direct_scale must be positive, got {direct_scale}")
        if aux_loss_type == "direct" and corruption is None:
            raise ValueError("aux_loss_type='direct' requires a corruption mode")
        CFMModel.__init__(
            self,
            model,
            partial_optimizer=partial_optimizer,
            image_shape=image_shape,
            partial_scheduler=partial_scheduler,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
            clip_grad_norm=clip_grad_norm,
            ema_decay=ema_decay,
            use_weight=False,
            loss_norm=2,
        )
        self.aux_net = aux_net
        self.primary_vel_key = primary_vel_key
        self.aux_mod_key = aux_mod_key
        self.aux_res_key = aux_res_key
        self.output_formula = output_formula
        self.corruption = corruption
        self.corruption_std = corruption_std
        self.aux_weight = aux_weight
        self.aux_delta_min = aux_delta_min
        self.aux_delta_max = aux_delta_max
        self.aux_delta_schedule = aux_delta_schedule
        self.kappa_min = kappa_min
        self.kappa_max = kappa_max
        self.kappa_schedule = kappa_schedule
        self.freeze_primary_at = freeze_primary_at
        self.sample_n_steps = sample_n_steps
        self.sample_time_rho = sample_time_rho
        self.sample_t_cutoff = sample_t_cutoff
        self.sample_method = sample_method
        self.sample_atol = sample_atol
        self.sample_rtol = sample_rtol
        self.fixed_t = fixed_t
        self.aux_oracle_signal = aux_oracle_signal
        self.aux_loss_type = aux_loss_type
        self.direct_scale = direct_scale

        self._primary_frozen = False
        self._aux_ema_weights: dict | None = None
        # Training weights held aside while _use_ema_weights() has EMA swapped in,
        # keyed by submodule name. See on_save_checkpoint.
        self._ema_swap_originals: dict[str, dict] = {}

        # Deferred: resolved in setup() to avoid nested fdl.build calls
        self._primary_run_name = primary_run_name
        self._primary_ema = primary_ema
        self._primary_vel_prefix = primary_vel_prefix

        if primary_run_name is None and primary_ckpt_path is not None:
            self._load_and_freeze_primary(primary_ckpt_path, primary_ema, primary_vel_prefix)

    # ------------------------------------------------------------------
    # Setup — resolve primary model from its run name (deferred from __init__)
    # ------------------------------------------------------------------

    def setup(self, stage: str) -> None:
        if self._primary_run_name is not None and not self._primary_frozen:
            self._load_primary_from_run(self._primary_run_name, self._primary_ema, self._primary_vel_prefix)

    # ------------------------------------------------------------------
    # EMA — extend parent to also cover aux_net
    # ------------------------------------------------------------------

    def on_fit_start(self):
        # None-guards keep EMA state restored from a resumed checkpoint instead
        # of resetting it to the current weights.
        if self.ema_decay > 0:
            if not self._primary_frozen and self._ema_weights is None:
                self._ema_weights = {k: v.clone() for k, v in self.model.state_dict().items()}
            if self._aux_ema_weights is None:
                self._aux_ema_weights = {k: v.clone() for k, v in self.aux_net.state_dict().items()}
            # Normalise device here (post-placement); EMA restored in
            # on_load_checkpoint lands on CPU. See CFMModel.on_fit_start.
            self._ema_weights = self._ema_to_device(self._ema_weights, self.device)
            self._aux_ema_weights = self._ema_to_device(self._aux_ema_weights, self.device)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.ema_decay <= 0:
            return
        d = self.ema_decay
        with torch.no_grad():
            if not self._primary_frozen and self._ema_weights is not None:
                for name, param in self.model.named_parameters():
                    self._ema_weights[name].mul_(d).add_(param.data, alpha=1 - d)
                for name, buf in self.model.named_buffers():
                    if name in self._ema_weights:
                        self._ema_weights[name].copy_(buf)
            if self._aux_ema_weights is not None:
                for name, param in self.aux_net.named_parameters():
                    self._aux_ema_weights[name].mul_(d).add_(param.data, alpha=1 - d)
                for name, buf in self.aux_net.named_buffers():
                    if name in self._aux_ema_weights:
                        self._aux_ema_weights[name].copy_(buf)

    def on_save_checkpoint(self, checkpoint):
        if self._ema_weights is not None:
            checkpoint["ema_weights"] = self._ema_weights
        if self._aux_ema_weights is not None:
            checkpoint["aux_ema_weights"] = self._aux_ema_weights
        # A checkpoint can be written while EMA weights are swapped in: the SLURM
        # auto-requeue handler (SIGUSR1) runs between any two bytecodes, e.g. in the
        # middle of an FID evaluation. state_dict() would then hold the EMA weights as
        # the training weights and the resumed run would continue from EMA. Write the
        # held-aside training weights back.
        state_dict = checkpoint["state_dict"]
        for prefix, original in self._ema_swap_originals.items():
            for k, v in original.items():
                state_dict[f"{prefix}.{k}"] = v

    def on_load_checkpoint(self, checkpoint):
        if self.ema_decay <= 0:
            return
        # Restore as-is; device is normalised in on_fit_start (this hook runs
        # before the model is moved to the GPU). See CFMModel.on_load_checkpoint.
        if not self._primary_frozen and "ema_weights" in checkpoint:
            self._ema_weights = checkpoint["ema_weights"]
        if "aux_ema_weights" in checkpoint:
            self._aux_ema_weights = checkpoint["aux_ema_weights"]

    @contextmanager
    def _use_ema_weights(self):
        swap_primary = self._ema_weights is not None
        swap_aux = self._aux_ema_weights is not None
        if (not swap_primary and not swap_aux) or self._ema_swap_originals:
            # Nothing to swap, or already swapped (nested call): EMA is in place.
            yield
            return
        orig_model = deepcopy(self.model.state_dict()) if swap_primary else None
        orig_aux = deepcopy(self.aux_net.state_dict()) if swap_aux else None
        # Register the originals before loading EMA so a checkpoint saved at any
        # point inside the swap still records the training weights.
        if swap_primary:
            self._ema_swap_originals["model"] = orig_model
        if swap_aux:
            self._ema_swap_originals["aux_net"] = orig_aux
        try:
            if swap_primary:
                self.model.load_state_dict(self._ema_weights)
            if swap_aux:
                self.aux_net.load_state_dict(self._aux_ema_weights)
            yield
        finally:
            if swap_primary:
                self.model.load_state_dict(orig_model)
            if swap_aux:
                self.aux_net.load_state_dict(orig_aux)
            self._ema_swap_originals.clear()

    # ------------------------------------------------------------------
    # Primary checkpoint loading (stage-2 / aux-only mode)
    # ------------------------------------------------------------------

    def _load_primary_from_run(self, run_name: str, use_ema: bool, vel_prefix: str) -> None:
        """Build the primary model from the Stage 1 run's saved config, then load its weights."""
        import fiddle as fdl

        from src.utils.checkpoint import find_latest_ckpt
        from src.utils.config import get_run_config

        stage1_cfg = get_run_config(run_name)
        self.model = fdl.build(stage1_cfg.model.model)

        ckpt_path = find_latest_ckpt(run_name)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint found for run: {run_name}")
        self._load_and_freeze_primary(ckpt_path, use_ema, vel_prefix)

    def _load_and_freeze_primary(
        self, ckpt_path: str, use_ema: bool, vel_prefix: str
    ) -> None:
        path = Path(ckpt_path)
        if not path.exists():
            raise FileNotFoundError(f"Primary checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        if use_ema and "ema_weights" in ckpt:
            # CFMModel stores EMA as {model.state_dict() keys → tensor} — no prefix.
            state = ckpt["ema_weights"]
        else:
            full = ckpt.get("state_dict", ckpt)
            state = {
                k[len(vel_prefix):]: v
                for k, v in full.items()
                if k.startswith(vel_prefix) and not k.startswith(vel_prefix + "_")
            }

        if not state:
            available = sorted({".".join(k.split(".")[:2]) for k in ckpt.get("state_dict", ckpt) if "." in k})[:10]
            raise KeyError(
                f"No usable weights found in {ckpt_path} "
                f"(use_ema={use_ema}, prefix='{vel_prefix}'). "
                f"Available top-level keys: {available}"
            )
        missing, unexpected = self.model.load_state_dict(state, strict=True)
        if missing:
            raise RuntimeError(f"Missing keys when loading primary: {missing}")
        self.model.requires_grad_(False)
        self._primary_frozen = True

    # ------------------------------------------------------------------
    # Optimizer — only train parameters that require gradients.
    # When primary_ckpt_path is set this excludes the frozen primary.
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        opt_fn = self.partial_optimizer or partial(AdamW, lr=2e-4, weight_decay=0.0)
        optimizer = opt_fn(trainable)

        if self.partial_scheduler is not None:
            main_scheduler = self.partial_scheduler(optimizer)
        elif self.max_steps > 0:
            main_scheduler = CosineAnnealingLR(optimizer, T_max=self.max_steps, eta_min=1e-6)
        else:
            return optimizer

        if self.warmup_steps > 0:
            warmup = LinearLR(
                optimizer, start_factor=1e-8, end_factor=1.0, total_iters=self.warmup_steps
            )
            scheduler = SequentialLR(
                optimizer, [warmup, main_scheduler], milestones=[self.warmup_steps]
            )
        else:
            scheduler = main_scheduler

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }

    # ------------------------------------------------------------------
    # Freeze primary at step threshold
    # ------------------------------------------------------------------

    def on_train_batch_start(self, batch, batch_idx):
        if (
            not self._primary_frozen
            and self.freeze_primary_at is not None
            and self.global_step >= self.freeze_primary_at
        ):
            self.model.requires_grad_(False)
            self._primary_frozen = True

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    def _predict_velocity(self, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out = self.model(y, t)
        if isinstance(out, dict):
            return out[self.primary_vel_key]
        return out

    def _compute_correction(
        self, y: torch.Tensor, t: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        """Hook for inherited _sample(): inference-mode correction (no stopgrad)."""
        return self._evaluate_correction(y, t, stopgrad_anchor=False, v=v)

    def _aux_heads(
        self,
        y: torch.Tensor,
        t: torch.Tensor,
        stopgrad_anchor: bool = True,
        v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (M_φ, r_φ, s_θ) at (y, t); s_θ is the stop-gradiented score anchor."""
        out, s = self._aux_forward(y, t, stopgrad_anchor, v)
        if isinstance(out, dict):
            M = out[self.aux_mod_key]
            r = out[self.aux_res_key]
        else:
            M, r = out.chunk(2, dim=1)
        return M, r, s

    def _aux_forward(
        self,
        y: torch.Tensor,
        t: torch.Tensor,
        stopgrad_anchor: bool = True,
        v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | dict, torch.Tensor]:
        """Return (raw aux_net output, s_θ) at (y, t)."""
        t_b = t.view(-1, 1, 1, 1)
        if v is None:
            if stopgrad_anchor:
                with torch.no_grad():
                    v = self._predict_velocity(y, t)
            else:
                v = self._predict_velocity(y, t)

        s = (t_b * v - y) / (1.0 - t_b).clamp(min=1e-3)

        # aux_net always receives cat([y, s]) — xt_st_t input mode.
        aux_in = torch.cat([y, s], dim=1)
        return self.aux_net(aux_in, t), s

    def _evaluate_correction(
        self,
        y: torch.Tensor,
        t: torch.Tensor,
        stopgrad_anchor: bool = True,
        v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """g_φ = M_φ ⊙ s_θ_sg + r_φ  or  M_φ ⊙ (s_θ_sg + r_φ), per output_formula.

        With ``aux_loss_type="direct"``, g_φ = c·F for the single output F.
        """
        if self.aux_loss_type == "direct":
            out, _ = self._aux_forward(y, t, stopgrad_anchor, v)
            if isinstance(out, dict):
                out = out[self.aux_mod_key]
            return self.direct_scale * out
        M, r, s = self._aux_heads(y, t, stopgrad_anchor, v)
        if self.output_formula == "M*s+r":
            return M * s + r
        return M * (s + r)

    # ------------------------------------------------------------------
    # Training time hook — override in subclasses to change t distribution
    # ------------------------------------------------------------------

    def _sample_train_t(self, B: int) -> torch.Tensor:
        return torch.full((B,), self.fixed_t, device=self.device)

    # ------------------------------------------------------------------
    # Auxiliary further-corruption loss
    # ------------------------------------------------------------------

    def _sample_delta(self, batch_size: int) -> torch.Tensor:
        if self.aux_delta_schedule == "log_uniform":
            lo, hi = math.log(self.aux_delta_min), math.log(self.aux_delta_max)
            return torch.empty(batch_size, device=self.device).uniform_(lo, hi).exp()
        return torch.empty(batch_size, device=self.device).uniform_(
            self.aux_delta_min, self.aux_delta_max
        )

    def _sample_kappa(self, batch_size: int) -> torch.Tensor:
        if self.kappa_schedule == "log_uniform":
            lo, hi = math.log(self.kappa_min), math.log(self.kappa_max)
            return torch.empty(batch_size, device=self.device).uniform_(lo, hi).exp()
        return torch.empty(batch_size, device=self.device).uniform_(
            self.kappa_min, self.kappa_max
        )

    def _compute_aux_loss(
        self,
        y: torch.Tensor,
        t: torch.Tensor,
        tb: torch.Tensor,
        z: torch.Tensor,
        corruption_params: dict,
        dim: float,
        signal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = y.shape[0]
        if signal is None:
            signal = z
        delta = self._sample_delta(B)
        kappa = self._sample_kappa(B)
        delta_b = delta.view(-1, 1, 1, 1)
        kappa_b = kappa.view(-1, 1, 1, 1)

        if self.corruption is not None:
            xi = self.corruption.sample_matched_noise(signal, corruption_params)
        else:
            xi = self.corruption_std * torch.randn_like(y)

        delta_inc = delta_b.sqrt() * tb * xi       # Δ = √δ · t · ξ
        H = y + kappa_b * delta_inc
        g = self._evaluate_correction(H, t)        # anchor s_θ is stop-gradiented
        nu = -kappa_b * delta_b * tb**2 * g        # ν = −κδt²·g_φ

        return (nu - delta_inc).pow(2).reshape(B, -1).sum(1).mean() / dim

    # ------------------------------------------------------------------
    # Direct regression on the bridge noise (aux_loss_type="direct")
    # ------------------------------------------------------------------

    def _compute_direct_loss(
        self,
        y: torch.Tensor,
        t: torch.Tensor,
        tb: torch.Tensor,
        x0: torch.Tensor,
        corruption_params: dict,
        dim: float,
        signal: torch.Tensor,
    ) -> torch.Tensor:
        """‖((1−t)·g_φ(y, t) + Σ(signal)·x0) / c‖²; x0 must be the draw inside y.

        c is a single constant on purpose: a per-pixel weight depending on Σ(z)
        is not a function of y and would move the minimiser.
        """
        target = self.corruption.apply_covariance(x0, signal, corruption_params)
        g = self._evaluate_correction(y, t)
        residual = ((1.0 - tb) * g + target) / self.direct_scale
        return residual.pow(2).reshape(y.shape[0], -1).sum(1).mean() / dim

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch, _batch_idx):
        z = batch["noisy"]
        corruption_params = batch.get("corruption_params", {})
        B, C, H, W = z.shape
        dim = float(C * H * W)

        t = self._sample_train_t(B)
        tb = t.view(-1, 1, 1, 1)
        x0 = torch.randn_like(z)
        y = (1.0 - tb) * x0 + tb * z

        primary_loss = y.new_zeros(1)
        if not self._primary_frozen:
            v = self._predict_velocity(y, t)
            primary_loss = (v - (z - x0)).pow(2).reshape(B, -1).sum(1).mean() / dim

        signal = batch["clean"] if self.aux_oracle_signal else z
        if self.aux_loss_type == "direct":
            aux_loss = self._compute_direct_loss(y, t, tb, x0, corruption_params, dim, signal)
        else:
            aux_loss = self._compute_aux_loss(y, t, tb, z, corruption_params, dim, signal)

        total = primary_loss + self.aux_weight * aux_loss
        self.log_dict({
            "loss": total,
            "primary_loss": primary_loss,
            "aux_loss": aux_loss,
        })
        self.best_loss = torch.minimum(self.best_loss, total.detach())
        self.log("best_loss", self.best_loss, prog_bar=True)
        return total

