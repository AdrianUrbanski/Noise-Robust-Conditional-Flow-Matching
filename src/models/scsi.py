"""Self-Consistent Stochastic Interpolants — the third matched restoration baseline.

Modi, Han, Vanden-Eijnden & Bruna, *Generative Modeling from Black-box
Corruptions via Self-Consistent Stochastic Interpolants* (ICLR 2026). Like
Noisier2Noise (:mod:`src.models.denoiser`) it uses the corruption only through
the noise model, and only as a **black-box simulator** F(x) = x + n — the same
knowledge NR-CFM's correction consumes. Unlike a one-shot denoiser, it learns a
transport map from the observation distribution back to the clean one.

The interpolant (ODE setting, γ = 0, paper App. D.2):

    I_t = (1 − t)·x + t·ỹ,      b(t, I_t) ≈ E[ỹ − x | I_t],      t ∈ [0, 1]

with t = 0 the clean side and t = 1 the observed side. The restoration map
Φ_Θ(y) integrates dI/dt = b backwards from I_1 = y to t = 0. Training is the
fixed-point iteration of Alg. 2 with T_tr = 1: every step

    x̂ = stopgrad Φ_Θ(y)                         (current iterate, eval mode)
    ỹ = F(x̂)        with prob p, else ỹ = y     (p = 0.9 mixture, App. D.2)
    regress b(t, I_t) on ỹ − x̂ for ``interpolants_per_transport`` draws of t

The mixture keeps self-generated observations anchored to the real ones early
on, when K Φ_Θ μ is still far from μ; any p > 0 leaves the fixed point intact.
Re-drawing t on one transported batch amortises the ODE, which dominates the
step cost (``transport_steps`` no-grad forward passes per training step).

*Initialisation.* The ADM U-Net's velocity head is zero-initialised, so
Φ_Θ⁰ = identity and the first iterate regresses on (y, y + n) pairs — a
Noisier2Noise-like start from which the self-consistency loop proceeds.

*Forward model.* ``F(x̂) = x̂ + corruption.sample_matched_noise(x̂, params)``.
Exact for the additive modes (AWGN, local Gaussian, Brown); for the
signal-dependent modes the variance is evaluated at the current clean estimate
x̂, which is where the true forward model evaluates it. Non-additive forward
models (blur, masking) would need a ``CorruptionMode`` method of their own.

Exposes the same inference interface as
:class:`~src.models.denoiser.SelfSupervisedDenoiser` — ``method``, ``denoise``,
``bake_ema`` — so it drops into ``DenoiserPSNRCallback``,
``DenoisedPostprocessCFMModel`` and ``build_denoised_zip.py`` unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.datasets.corruption_modes import CorruptionMode
from src.models.cfm import CFMModel


class SCSIRestorer(CFMModel):
    """Self-consistent stochastic interpolant restoration map y → x.

    Args:
        model: Velocity backbone ``b(I_t, t)``.
        corruption: Corruption instance used as the black-box forward model.
            Held on the model (not read off the datamodule) so the class also
            trains on a *generated* zip, which carries no corruption.
        transport_steps: Euler steps of Φ_Θ, both in training and at inference.
            The paper uses 64.
        mixture_p: Probability of pairing x̂ with the simulated F(x̂) rather than
            with the observation y it was transported from.
        interpolants_per_transport: Independent t draws regressed per
            transported batch.
    """

    method = "scsi"

    def __init__(
        self,
        model,
        partial_optimizer: partial[Optimizer] = None,
        image_shape: tuple[int] = (3, 32, 32),
        partial_scheduler: partial[LRScheduler] = None,
        max_steps: int = 50_000,
        warmup_steps: int = 5_000,
        clip_grad_norm: float = 1.0,
        ema_decay: float | Sequence[float] = 0.9999,
        *,
        corruption: CorruptionMode | None = None,
        transport_steps: int = 64,
        mixture_p: float = 0.9,
        interpolants_per_transport: int = 2,
    ):
        if corruption is None:
            raise ValueError(
                "SCSIRestorer needs a corruption to simulate the forward model with; "
                "pass the same corruption node the data module uses."
            )
        if transport_steps < 1:
            raise ValueError(f"transport_steps must be >= 1, got {transport_steps}")
        if not 0.0 <= mixture_p <= 1.0:
            raise ValueError(f"mixture_p must be in [0, 1], got {mixture_p}")
        if interpolants_per_transport < 1:
            raise ValueError(
                f"interpolants_per_transport must be >= 1, got {interpolants_per_transport}"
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

        self.corruption = corruption
        self.transport_steps = int(transport_steps)
        self.mixture_p = float(mixture_p)
        self.interpolants_per_transport = int(interpolants_per_transport)

    # --- Transport and forward model ---

    @torch.no_grad()
    def _transport(self, y: torch.Tensor) -> torch.Tensor:
        """Φ_Θ: Euler-integrate dI/dt = b from t = 1 (I = y) to t = 0.

        Runs the backbone in eval mode so dropout does not randomise the map,
        then restores whatever mode it was in.
        """
        was_training = self.model.training
        self.model.eval()
        try:
            x = y.clone()
            dt = 1.0 / self.transport_steps
            for i in range(self.transport_steps, 0, -1):
                t = torch.full((y.shape[0],), i * dt, device=y.device, dtype=y.dtype)
                x = x - dt * self._predict(x, t)
            return x
        finally:
            if was_training:
                self.model.train()

    def _forward_model(self, x: torch.Tensor, corruption_params: dict) -> torch.Tensor:
        """Black-box F(x): one fresh corruption draw around the clean estimate."""
        return x + self.corruption.sample_matched_noise(x, corruption_params)

    # --- Training ---

    def training_step(self, batch, _batch_idx):
        y = batch["noisy"]
        B, C, H, W = y.shape
        assert (C, H, W) == self.image_shape

        x_hat = self._transport(y)
        y_sim = self._forward_model(x_hat, batch.get("corruption_params", {}))
        use_sim = (torch.rand((B, 1, 1, 1), device=y.device) < self.mixture_p).to(y.dtype)
        y_tilde = use_sim * y_sim + (1.0 - use_sim) * y
        target = y_tilde - x_hat

        loss = 0.0
        for _ in range(self.interpolants_per_transport):
            t = torch.rand((B, 1, 1, 1), device=y.device, dtype=y.dtype)
            it = (1.0 - t) * x_hat + t * y_tilde
            out = self._predict(it, t.squeeze(dim=(1, 2, 3)))
            loss = loss + (out - target).pow(2).mean()
        loss = loss / self.interpolants_per_transport

        self.log("loss", loss)
        self.best_loss = torch.minimum(self.best_loss, loss.detach())
        self.log("best_loss", self.best_loss, prog_bar=True)
        return loss

    # --- Inference ---

    @torch.no_grad()
    def denoise(self, y: torch.Tensor, corruption_params: dict | None = None) -> torch.Tensor:
        """Restore observations with Φ_Θ. ``corruption_params`` is unused (the map is
        unconditional) and accepted only for interface parity with
        :class:`~src.models.denoiser.SelfSupervisedDenoiser`.

        Uses whatever weights are currently loaded — call :meth:`bake_ema` first
        in a frozen-inference context, or wrap in ``_use_ema_weights()``.
        """
        return self._transport(y)

    def bake_ema(self) -> None:
        """Load the EMA weights into the live network, permanently."""
        if self._ema_weights is not None:
            self.model.load_state_dict(self._ema_weights)
            self._ema_weights = None

    def generate(self, *args, **kwargs):
        raise NotImplementedError(
            "SCSIRestorer is a restoration map, not a generative model. Use denoise(), "
            "or wrap a generator with DenoisedPostprocessCFMModel."
        )
