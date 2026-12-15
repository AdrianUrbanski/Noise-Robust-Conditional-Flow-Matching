"""Analytic-correction CFM — train and sample with Tweedie correction.

For AWGN corruption Z = X₁ + σN with N ~ N(0, I), the correction field is exact
and requires no auxiliary network:

    g_t(y) = σ² ∇log q_t(y) = σ² · s_θ(y, t),
    s_θ(y, t) = (t · v̄_θ(y, t) − y) / (1 − t).

Sampling computes x1_proposed at each ODE step:

    x_t_hat    = y + t² · g_t
    x1_proposed = x_t_hat + (1 − t) · (v + t · g_t)

and returns x1_proposed from the final step. The default schedule runs
rho-warped steps in [0, t_cutoff] followed by one jump to 1.0, keeping
the 1/(1−t) factor bounded in the dense phase.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import partial
from typing import Literal

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.datasets.corruption_modes import AWGNCorruption
from src.models.cfm import CFMModel


def _build_timesteps(n_steps: int, time_rho: float, t_cutoff: float, device) -> torch.Tensor:
    """Rho-warped grid in [0, t_cutoff] followed by one step to 1.0.

    If t_cutoff >= 1.0 the grid is the standard rho-warped [0, 1] schedule.
    """
    if t_cutoff >= 1.0:
        u = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
        return u ** time_rho if time_rho != 1.0 else u
    u = torch.linspace(0.0, 1.0, n_steps, device=device)
    ts_sub = (u ** time_rho) * t_cutoff if time_rho != 1.0 else u * t_cutoff
    return torch.cat([ts_sub, torch.tensor([1.0], device=device)])


class AnalyticCorrectionCFMModel(CFMModel):
    """CFM model with analytic Tweedie correction for AWGN-corrupted data.

    Training is standard CFM on corrupted observations (``batch['noisy']``).
    Sampling runs a Heun (or Euler) ODE and returns x1_proposed from the
    final step, using a rho-warped schedule that ends at t_cutoff before
    a single jump to t=1.

    Args:
        model: Velocity network accepting ``(x, t)`` and returning a tensor or a
            dict with a ``vel_key`` entry.
        corruption: AWGN corruption instance; ``corruption.std`` is used as σ.
        vel_key: Key used to extract velocity when ``model`` returns a dict.
        sample_n_steps: Number of ODE steps.
        sample_time_rho: Power applied to the uniform time grid (< 1 concentrates
            steps near t_cutoff).
        sample_t_cutoff: Dense steps cover [0, t_cutoff]; one final step jumps to
            1.0. Keeps 1/(1−t) bounded in the dense phase.
        sample_method: ``"heun"`` (default, 2nd-order), ``"euler"``, or
            ``"dopri5"`` (adaptive Dormand-Prince via torchdiffeq; integrates the
            observed bridge to t_cutoff, then a single correction step).
        sample_atol, sample_rtol: Absolute/relative tolerances for ``"dopri5"``.
    """

    def __init__(
        self,
        model,
        partial_optimizer: partial[Optimizer] | None = None,
        image_shape: tuple[int, ...] = (3, 32, 32),
        partial_scheduler: partial[LRScheduler] | None = None,
        max_steps: int = 0,
        warmup_steps: int = 0,
        clip_grad_norm: float = 1.0,
        ema_decay: float | Sequence[float] = 0.9999,
        use_weight: bool = True,
        weight_k: float = 1.0,
        loss_norm: int = 2,
        eps: float = 1e-3,
        use_ot_coupling: bool = False,
        time_sampling: Literal["uniform", "logit_normal"] = "uniform",
        # --- Correction ---
        corruption: AWGNCorruption = None,
        vel_key: str = "velocity",
        # --- Sampling ---
        sample_n_steps: int = 50,
        sample_time_rho: float = 1.,
        sample_t_cutoff: float = 0.95,
        sample_method: str = "heun",
        sample_atol: float = 1e-5,
        sample_rtol: float = 1e-5,
    ):
        if sample_method not in ("heun", "euler", "dopri5"):
            raise ValueError(
                f"sample_method must be 'heun', 'euler', or 'dopri5', got {sample_method!r}"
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
            use_weight=use_weight,
            weight_k=weight_k,
            loss_norm=loss_norm,
            eps=eps,
            use_ot_coupling=use_ot_coupling,
            time_sampling=time_sampling,
        )
        self.corruption_std = corruption.std if corruption is not None else 0.0
        self.vel_key = vel_key
        self.sample_n_steps = sample_n_steps
        self.sample_time_rho = sample_time_rho
        self.sample_t_cutoff = sample_t_cutoff
        self.sample_method = sample_method
        self.sample_atol = sample_atol
        self.sample_rtol = sample_rtol

    def _predict_velocity(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out = self.model(xt, t)
        return out[self.vel_key] if isinstance(out, dict) else out

    def _score_anchor(self, y: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """s_θ(y, t) = (t·v − y)/(1 − t) ≈ ∇log q_t(y), the score of the bridge."""
        t_b = t.view(-1, 1, 1, 1)
        return (t_b * v - y) / (1.0 - t_b)

    def _compute_correction(
        self, y: torch.Tensor, t: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        """g_t = σ²·s_θ — overridden by subclasses for learned corrections."""
        return (self.corruption_std ** 2) * self._score_anchor(y, t, v)

    def _x1_proposal(self, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """One-step clean-endpoint proposal from the bridge point (y, t).

            x_t_hat     = y + t²·g_t
            x1_proposed = x_t_hat + (1 − t)·(v + t·g_t)
        """
        tb = t.view(-1, 1, 1, 1)
        v = self._predict_velocity(y, t)
        g = self._compute_correction(y, t, v)
        x_t_hat = y + (tb ** 2) * g
        return x_t_hat + (1.0 - tb) * (v + tb * g)

    def _sample_dopri5(
        self, batch_size: int, return_noisy: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Adaptive Dormand-Prince integration of the observed bridge to
        t_cutoff, then a single correction step to the clean endpoint.

        Mirrors the fixed-step schedule (dense phase in [0, t_cutoff], then a
        jump to the clean proposal) but integrates the bridge with torchdiffeq
        instead of a uniform/rho-warped grid. ``timesteps``/``sample_n_steps``
        are unused in this mode.

        When ``return_noisy`` is set, the bridge is additionally carried to
        t≈1 and ``(x1_proposed, y_noisy)`` is returned; ``y_noisy`` is the
        observed (noisy) sample. This is opt-in and off by default.
        """
        try:
            import torchdiffeq
        except ImportError as e:
            raise RuntimeError(
                "torchdiffeq is required for sample_method='dopri5'. "
                "Install it with: pip install torchdiffeq"
            ) from e

        was_training = self.training
        self.eval()

        y0 = torch.randn(batch_size, *self.image_shape, device=self.device)

        def vf(t_scalar, y_t):
            t = t_scalar.reshape(1).expand(batch_size)
            return self._predict_velocity(y_t, t)

        # Integrate the bridge over [0, t_cutoff] (capped at 0.9999 so the
        # 1/(1−t) factor in the proposal stays bounded when t_cutoff >= 1).
        t_end = min(self.sample_t_cutoff, 0.9999)
        # For the noisy variant, also request the state at t≈1 in the same solve.
        t_noisy = 0.9999
        if return_noisy and t_noisy > t_end:
            t_span = torch.tensor([0.0, t_end, t_noisy], device=self.device)
            sol = torchdiffeq.odeint(
                vf, y0, t_span, method="dopri5",
                atol=self.sample_atol, rtol=self.sample_rtol,
            )
            y, y_noisy = sol[1], sol[2]
        else:
            t_span = torch.tensor([0.0, t_end], device=self.device)
            y = torchdiffeq.odeint(
                vf, y0, t_span, method="dopri5",
                atol=self.sample_atol, rtol=self.sample_rtol,
            )[-1]
            y_noisy = y  # degenerate t_end>=t_noisy: proposal state is already t≈1

        t = torch.full((batch_size,), t_end, device=self.device)
        x1_proposed = self._x1_proposal(y, t)

        if was_training:
            self.train()
        return (x1_proposed, y_noisy) if return_noisy else x1_proposed

    def _sample(
        self, batch_size: int, n_steps: int, return_noisy: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the ODE and return x1_proposed from the final step.

        When ``return_noisy`` is set, also return the terminal bridge state
        ``y`` (the observed/noisy sample at t≈1, which the schedule already
        reaches on the final step) as ``(x1_proposed, y)``.
        """
        if self.sample_method == "dopri5":
            return self._sample_dopri5(batch_size, return_noisy=return_noisy)

        ts = _build_timesteps(n_steps, self.sample_time_rho, self.sample_t_cutoff, self.device)

        x0 = torch.randn(batch_size, *self.image_shape, device=self.device)
        y = x0.clone()
        x1_proposed = x0  # will be overwritten on first step

        was_training = self.training
        self.eval()

        for i in range(n_steps):
            t = ts[i].expand(batch_size)
            t_next = ts[i + 1].expand(batch_size)
            dt = float((ts[i + 1] - ts[i]).item())
            tb = t.view(-1, 1, 1, 1)

            v1 = self._predict_velocity(y, t)
            g1 = self._compute_correction(y, t, v1)

            x_t_hat = y + (tb ** 2) * g1
            x1_proposed = x_t_hat + (1.0 - tb) * (v1 + tb * g1)

            if self.sample_method == "heun":
                y_pred = y + dt * v1
                v2 = self._predict_velocity(y_pred, t_next)
                y = y + (dt / 2.0) * (v1 + v2)
            else:
                y = y + dt * v1

        if was_training:
            self.train()
        # After the loop y has been advanced through the final jump to t≈1, so
        # it is the observed/noisy sample; x1_proposed is the corrected endpoint.
        return (x1_proposed, y) if return_noisy else x1_proposed

    @torch.no_grad()
    def generate(
        self,
        batch_size: int = 64,
        timesteps: Iterable[float] | None = None,
        return_noisy: bool = False,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Sample the corrected (clean) endpoint.

        When ``return_noisy`` is set, return ``(denoised, noisy)`` from the same
        trajectory — the noisy sample is the observed bridge carried to t≈1.
        Off by default, so the single-tensor contract is unchanged.
        """
        n_steps = self.sample_n_steps if timesteps is None else len(list(timesteps)) - 1
        with self._use_ema_weights():
            return self._sample(batch_size, n_steps, return_noisy=return_noisy)
