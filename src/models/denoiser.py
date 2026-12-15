"""Self-supervised denoisers — the matched baseline against the NR-CFM correction.

These models answer the obvious objection to NR-CFM: *why not just denoise?*
They consume the same corruption information NR-CFM consumes and are trained on
the same noisy observations, with no clean targets anywhere in the loss. What
differs is where the knowledge is applied — a conventional pre-/post-processing
denoiser instead of a correction on the observed bridge.

Two objectives, selected by ``method``:

**Noisier2Noise** (Moran et al. 2020) — ``method="noisier2noise"``.
    Given y = x + n, draw fresh noise z with the same covariance structure via
    :meth:`CorruptionMode.sample_matched_noise`, form the doubly-noisy
    y'' = y + α·z, and regress y from y''. The network converges to E[y | y''],
    and since n and αz are independent with variances σ² and α²σ²,

        E[n | y''] = (y'' − E[x | y'']) / (1 + α²)
        E[y | y''] = E[x | y''] + E[n | y'']
        ⇒  x̂ = ((1 + α²)·f(y'') − y'') / α²          (α = 1 ⇒ x̂ = 2·f(y'') − y'')

    This is the arm with information parity to NR-CFM: it needs the noise
    *distribution*, not a second realization of the same image. A true
    Noise2Noise pair is not constructible here — ``ZipImageDataset`` seeds the
    corruption by sample index, so each image has exactly one noisy realization,
    which is the setting the paper assumes.

    *Known bias for signal-dependent corruptions.* ``sample_matched_noise``
    evaluates the variance function at the **noisy** reference rather than the
    clean signal (``corruption_modes.py``,
    ``MultiplicativeGaussian*``), so Var(z) ≠ α²·Var(n) exactly and the readout above is only
    approximate. This is the same approximation ``AuxCorrectionCFMModel`` makes
    when building its DSM targets, so the comparison stays matched rather than
    stacked. Lowering ``n2n_alpha`` shrinks the gap between y and y'' and hence
    the bias, at the cost of a noisier training signal.

**Noise2Self** (Batson & Royer 2019) — ``method="noise2self"``.
    Blind-spot masking: hide a stratified subset J of pixels, predict them from
    their neighbourhoods, and take the loss on J against the noisy observation.
    Uses **no** corruption information at all, which makes it the control that
    isolates how much the noise model is actually worth. Valid whenever the
    noise is conditionally independent across pixels — true for the AWGN,
    local-Gaussian and multiplicative-Gaussian modes here, but *not*
    for the spatially correlated ``Brown`` modes. See :mod:`src.utils.blind_spot`.

A third, transport-based arm with the same inference interface lives in
:mod:`src.models.scsi` (Self-Consistent Stochastic Interpolants).

Subclasses :class:`~src.models.cfm.CFMModel` purely to inherit its EMA
bookkeeping, ``configure_optimizers`` and gradient clipping unchanged; the flow
matching objective and sampler are replaced wholesale. ``generate`` raises —
a denoiser is not a generative model. The public inference entry point is
:meth:`denoise`.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Literal

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.datasets.corruption_modes import CorruptionMode
from src.models.cfm import CFMModel
from src.utils.blind_spot import apply_replacement, iter_offsets, random_offset, stratified_mask


class SelfSupervisedDenoiser(CFMModel):
    """Noisier2Noise / Noise2Self denoiser over a time-conditioned backbone.

    Args:
        model: Backbone U-Net. Every architecture in this repo takes ``(x, t)``;
            the denoiser is time-independent, so a constant ``time_value`` is
            fed and contributes a fixed bias through the timestep embedding.
        method: ``"noisier2noise"`` or ``"noise2self"``.
        corruption: Corruption instance, required for ``"noisier2noise"``. Held
            on the model rather than read off the datamodule so the same class
            works when training on a *generated* zip, which carries no
            corruption and therefore no ``corruption_params``.
        n2n_alpha: α — the scale of the extra noise draw relative to the
            observation noise. 1.0 is the standard Noisier2Noise setting.
        n2n_inference_draws: K independent z draws averaged at inference. The
            correction is applied per draw and the *estimates* are averaged;
            averaging the inputs instead would be wrong, since the draws have
            different y''.
        n2s_mask_stride: One masked pixel per ``stride×stride`` cell, so a
            fraction ``1/stride²`` of pixels carries the loss each step. The
            paper's deep-net experiments use 25 subsets, i.e. stride 5.
        n2s_replacement: ``"neighbor"`` (random other pixel from a 5×5 box — the
            paper's deep-net recipe, and the default) or ``"donut"``
            (neighbourhood mean, the paper's classical-filter recipe).
        n2s_inference: ``"direct"`` runs the unmasked image through the network —
            standard practice, cheap, and only approximately J-invariant.
            ``"masked_ensemble"`` sweeps all ``stride²`` complementary masks and
            stitches the masked predictions, which is exactly J-invariant at
            ``stride²`` forward passes per image.
        residual: Predict ``f(y) = y + net(y)`` rather than the image directly.
            Defaults to ``True`` for Noisier2Noise and ``False`` for Noise2Self.
            The skip is a copy path from ``y_i`` to the output at *i*; under
            blind-spot training it is only harmless at masked pixels (where the
            input is the replacement), so with ``n2s_inference="direct"`` it
            re-injects each pixel's own noise. Noise2Self therefore rejects
            ``residual=True`` unless inference is ``"masked_ensemble"``.
        time_value: Constant fed to the backbone's timestep embedding.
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
        method: Literal["noisier2noise", "noise2self"] = "noisier2noise",
        corruption: CorruptionMode | None = None,
        n2n_alpha: float = 1.0,
        n2n_inference_draws: int = 1,
        n2s_mask_stride: int = 5,
        n2s_replacement: Literal["donut", "neighbor"] = "neighbor",
        n2s_inference: Literal["direct", "masked_ensemble"] = "direct",
        residual: bool | None = None,
        time_value: float = 0.0,
    ):
        # Validate before super().__init__ so a misconfiguration fails at build
        # time rather than on the first training step (analytic_correction_cfm
        # does the same).
        if method not in ("noisier2noise", "noise2self"):
            raise ValueError(f"method must be 'noisier2noise' or 'noise2self', got {method!r}")
        if method == "noisier2noise" and corruption is None:
            raise ValueError(
                "method='noisier2noise' needs a corruption to draw matched noise from; "
                "pass the same corruption node the data module uses."
            )
        if n2n_alpha <= 0:
            raise ValueError(f"n2n_alpha must be positive, got {n2n_alpha}")
        if n2n_inference_draws < 1:
            raise ValueError(f"n2n_inference_draws must be >= 1, got {n2n_inference_draws}")
        if n2s_mask_stride < 2:
            raise ValueError(f"n2s_mask_stride must be >= 2, got {n2s_mask_stride}")
        if n2s_replacement not in ("donut", "neighbor"):
            raise ValueError(f"n2s_replacement must be 'donut' or 'neighbor', got {n2s_replacement!r}")
        if n2s_inference not in ("direct", "masked_ensemble"):
            raise ValueError(
                f"n2s_inference must be 'direct' or 'masked_ensemble', got {n2s_inference!r}"
            )

        if residual is None:
            residual = method == "noisier2noise"
        if method == "noise2self" and residual and n2s_inference == "direct":
            raise ValueError(
                "method='noise2self' with residual=True and n2s_inference='direct' is not "
                "J-invariant: the skip connection feeds y_i straight into the output at i, "
                "so the denoiser returns its own noisy input. Use residual=False (the "
                "paper's setup) or n2s_inference='masked_ensemble'."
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

        self.method = method
        self.corruption = corruption
        self.n2n_alpha = float(n2n_alpha)
        self.n2n_inference_draws = int(n2n_inference_draws)
        self.n2s_mask_stride = int(n2s_mask_stride)
        self.n2s_replacement = n2s_replacement
        self.n2s_inference = n2s_inference
        self.residual = bool(residual)
        self.time_value = float(time_value)

    # --- Network ---

    def _f(self, y: torch.Tensor) -> torch.Tensor:
        """One denoiser forward pass. Predicts the image, residually by default."""
        t = torch.full((y.shape[0],), self.time_value, device=y.device, dtype=y.dtype)
        out = self._predict(y, t)
        return y + out if self.residual else out

    # --- Training ---

    def _noisier2noise_loss(self, y: torch.Tensor, corruption_params: dict) -> torch.Tensor:
        z = self.corruption.sample_matched_noise(y, corruption_params)
        y2 = y + self.n2n_alpha * z
        return (self._f(y2) - y).pow(2).mean()

    def _noise2self_loss(self, y: torch.Tensor) -> torch.Tensor:
        mask = stratified_mask(
            y.shape, self.n2s_mask_stride, random_offset(self.n2s_mask_stride),
            device=y.device, dtype=y.dtype,
        )
        pred = self._f(apply_replacement(y, mask, self.n2s_replacement))
        # Mean over masked entries only, so the loss scale is independent of stride.
        return (mask * (pred - y).pow(2)).sum() / mask.sum().clamp_min(1.0)

    def training_step(self, batch, _batch_idx):
        y = batch["noisy"]
        if self.method == "noisier2noise":
            loss = self._noisier2noise_loss(y, batch.get("corruption_params", {}))
        else:
            loss = self._noise2self_loss(y)

        self.log("loss", loss)
        self.best_loss = torch.minimum(self.best_loss, loss.detach())
        self.log("best_loss", self.best_loss, prog_bar=True)
        return loss

    # --- Inference ---

    def _denoise_noisier2noise(self, y: torch.Tensor, corruption_params: dict) -> torch.Tensor:
        alpha_sq = self.n2n_alpha ** 2
        estimate = torch.zeros_like(y)
        for _ in range(self.n2n_inference_draws):
            y2 = y + self.n2n_alpha * self.corruption.sample_matched_noise(y, corruption_params)
            estimate = estimate + ((1.0 + alpha_sq) * self._f(y2) - y2)
        return estimate / (alpha_sq * self.n2n_inference_draws)

    def _denoise_noise2self(self, y: torch.Tensor) -> torch.Tensor:
        if self.n2s_inference == "direct":
            return self._f(y)
        # Exactly J-invariant: the stride**2 offsets partition the pixels, so
        # every position is read out from a pass in which it was blind.
        out = torch.zeros_like(y)
        for offset in iter_offsets(self.n2s_mask_stride):
            mask = stratified_mask(
                y.shape, self.n2s_mask_stride, offset, device=y.device, dtype=y.dtype
            )
            out = out + mask * self._f(apply_replacement(y, mask, self.n2s_replacement))
        return out

    @torch.no_grad()
    def denoise(self, y: torch.Tensor, corruption_params: dict | None = None) -> torch.Tensor:
        """Map noisy observations to the clean-signal estimate.

        Uses whatever weights are currently loaded — call :meth:`bake_ema` first
        in a frozen-inference context, or wrap in ``_use_ema_weights()`` when
        the model is mid-training and its live weights must survive.

        ``corruption_params`` defaults to empty, which is what a generated zip
        yields; the fixed-parameter corruption modes fall back to their instance
        values, while the per-sample ``*Variable*`` modes will raise.
        """
        was_training = self.training
        self.eval()
        try:
            if self.method == "noisier2noise":
                return self._denoise_noisier2noise(y, corruption_params or {})
            return self._denoise_noise2self(y)
        finally:
            if was_training:
                self.train()

    def bake_ema(self) -> None:
        """Load the EMA weights into the live network, permanently.

        For frozen inference (zip building, the post-processing wrapper) this
        replaces the per-call ``_use_ema_weights`` swap, which deep-copies the
        whole state dict on every batch.
        """
        if self._ema_weights is not None:
            self.model.load_state_dict(self._ema_weights)
            self._ema_weights = None

    def generate(self, *args, **kwargs):
        raise NotImplementedError(
            "SelfSupervisedDenoiser is not a generative model — it has no ODE to integrate. "
            "Use denoise(), or wrap a generator with DenoisedPostprocessCFMModel."
        )
