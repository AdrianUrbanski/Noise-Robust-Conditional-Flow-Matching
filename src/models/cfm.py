import math
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from itertools import pairwise
from typing import Literal

import lightning as L
import numpy as np
import torch

try:
    import ot as pot
except ImportError:
    pot = None
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    SequentialLR,
)


class CFMModel(L.LightningModule):
    def __init__(
        self,
        model,
        partial_optimizer: partial[Optimizer] = None,
        image_shape: tuple[int] = (3, 64, 64),
        partial_scheduler: partial[LRScheduler] = None,
        max_steps: int = 400_000,
        warmup_steps: int = 5_000,
        clip_grad_norm: float = 1.0,
        ema_decay: float | Sequence[float] = 0.9999,
        use_weight: bool = True,
        weight_k: float = 1.0,
        loss_norm: int = 2,
        eps: float = 1e-3,
        use_ot_coupling: bool = False,
        time_sampling: Literal["uniform", "logit_normal"] = "uniform",
    ):
        """See the class docstrings of subclasses for the training objective.

        Args:
            ema_decay: EMA decay(s) for the model weights. A single float keeps
                the historical behaviour. A sequence tracks one EMA per decay:
                the first is the primary (used by ``generate`` and monitored
                FID); the rest are stored in checkpoints under
                ``extra_ema_weights`` and can be activated with
                :meth:`select_ema` for offline comparison.
            time_sampling: Distribution of the bridge time t during training.
                ``"uniform"`` is standard CFM; ``"logit_normal"`` draws
                t = sigmoid(z), z ~ N(0, 1), concentrating capacity at
                mid-path times (Esser et al. 2024, SD3).
        """
        super().__init__()
        if time_sampling not in ("uniform", "logit_normal"):
            raise ValueError(f"time_sampling must be 'uniform' or 'logit_normal', got {time_sampling!r}")
        self.model = model
        self.partial_optimizer = partial_optimizer
        self.image_shape = image_shape
        self.partial_scheduler = partial_scheduler
        self.max_steps = max_steps
        self.warmup_steps = warmup_steps
        self.clip_grad_norm = clip_grad_norm
        decays = [ema_decay] if isinstance(ema_decay, (int, float)) else list(ema_decay)
        # Primary decay stays a float attribute — subclasses and existing
        # checkpoints rely on `self.ema_decay > 0` checks.
        self.ema_decay = float(decays[0]) if decays else 0.0
        self.extra_ema_decays = tuple(float(d) for d in decays[1:] if d > 0)
        self.use_weight = use_weight
        self.weight_epsilon = weight_k * math.sqrt(image_shape[0] * image_shape[1] * image_shape[2])
        self.loss_norm = loss_norm
        self.eps = eps
        self.use_ot_coupling = use_ot_coupling
        self.time_sampling = time_sampling

        self._ema_weights = None
        self._extra_ema_weights: dict[float, dict] = {}
        self.register_buffer("best_loss", torch.tensor(float("inf")))

    # --- EMA ---

    @staticmethod
    def _ema_to_device(ema: dict | None, device) -> dict | None:
        if ema is None:
            return None
        return {k: v.to(device) for k, v in ema.items()}

    def on_fit_start(self):
        # None-guards keep EMA state restored from a resumed checkpoint instead
        # of resetting it to the current weights.
        if self.ema_decay > 0 and self._ema_weights is None:
            self._ema_weights = {k: v.clone() for k, v in self.model.state_dict().items()}
        for d in self.extra_ema_decays:
            if d not in self._extra_ema_weights:
                self._extra_ema_weights[d] = {k: v.clone() for k, v in self.model.state_dict().items()}
        # EMA restored from a resumed checkpoint lands on CPU: on_load_checkpoint
        # runs before Lightning moves the model to the GPU, and these plain dicts
        # aren't registered buffers so device placement skips them. on_fit_start
        # runs *after* placement, so normalise here — otherwise the in-place
        # _ema_update against GPU params raises a device-mismatch error.
        self._ema_weights = self._ema_to_device(self._ema_weights, self.device)
        self._extra_ema_weights = {
            d: self._ema_to_device(ema, self.device) for d, ema in self._extra_ema_weights.items()
        }

    def _ema_update(self, ema: dict, d: float):
        for name, param in self.model.named_parameters():
            ema[name].mul_(d).add_(param.data, alpha=1 - d)
        for name, buf in self.model.named_buffers():
            if name in ema:
                ema[name].copy_(buf)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        with torch.no_grad():
            if self.ema_decay > 0 and self._ema_weights is not None:
                self._ema_update(self._ema_weights, self.ema_decay)
            for d, ema in self._extra_ema_weights.items():
                self._ema_update(ema, d)

    def on_save_checkpoint(self, checkpoint):
        if self._ema_weights is not None:
            checkpoint['ema_weights'] = self._ema_weights
        if self._extra_ema_weights:
            checkpoint['extra_ema_weights'] = self._extra_ema_weights

    def on_load_checkpoint(self, checkpoint):
        # Restore as-is; device is normalised in on_fit_start. This hook runs
        # before the model is moved to the GPU, so self.device is still CPU here
        # and moving now would be a no-op (the dicts would stay on CPU while the
        # params later go to the GPU).
        if self.ema_decay > 0 and 'ema_weights' in checkpoint:
            self._ema_weights = checkpoint['ema_weights']
        if 'extra_ema_weights' in checkpoint:
            self._extra_ema_weights = checkpoint['extra_ema_weights']

    def select_ema(self, decay: float):
        """Make the EMA tracked at ``decay`` the active one (used by generate()).

        The primary EMA slot is swapped, so downstream consumers
        (``_use_ema_weights``, compute_fid's broadcast) need no changes.
        """
        if decay == self.ema_decay and self._ema_weights is not None:
            return
        if decay not in self._extra_ema_weights:
            available = [self.ema_decay, *self._extra_ema_weights.keys()]
            raise KeyError(f"No EMA tracked at decay {decay}; available: {available}")
        self._ema_weights = self._extra_ema_weights[decay]

    @contextmanager
    def _use_ema_weights(self):
        if self._ema_weights is not None:
            original_sd = deepcopy(self.model.state_dict())
            self.model.load_state_dict(self._ema_weights)
            try:
                yield
            finally:
                self.model.load_state_dict(original_sd)
        else:
            yield

    # --- Training ---

    @staticmethod
    def _ot_couple_x0(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """Return x0 reindexed to match x1 via mini-batch OT (Tong et al. / Lipman et al.)."""
        if pot is None:
            raise RuntimeError(
                "POT (Python Optimal Transport) is required for OT coupling. "
                "Install it with: pip install pot"
            )
        B = x0.shape[0]
        if B == 1:
            return x0
        x0_flat = x0.detach().float().flatten(1).cpu()
        x1_flat = x1.detach().float().flatten(1).cpu()
        M = torch.cdist(x0_flat, x1_flat) ** 2
        M_max = M.max()
        if M_max > 0:
            M = M / M_max
        a = pot.unif(B)
        T = pot.emd(a, a, M.numpy())
        T_tensor = torch.from_numpy(T).float()
        choices = torch.multinomial(T_tensor.flatten(), B, replacement=False)
        i0 = choices // B
        return x0[i0.to(x0.device)]

    def _predict(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Run the network; returns predicted velocity (x1 - x0)."""
        out = self.model(xt, t)
        if isinstance(out, dict):
            return out["velocity"]
        return out

    def _predict_x1hat(
        self, xt: torch.Tensor, t: torch.Tensor, x0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (vt, x1hat) from the current noisy sample xt at time t.

        For v-parameterisation: vt = model(xt, t), x1hat = xt + (1-t)*vt.
        """
        t_expanded = t.view(-1, 1, 1, 1)
        vt = self._predict(xt, t)
        x1hat = xt + (1 - t_expanded) * vt
        return vt, x1hat

    def _sample_t(self, batch_size: int) -> torch.Tensor:
        """Bridge times, shape (B, 1, 1, 1), from the configured ``time_sampling``."""
        if self.time_sampling == "logit_normal":
            return torch.sigmoid(torch.randn((batch_size, 1, 1, 1), device=self.device))
        return torch.rand((batch_size, 1, 1, 1), device=self.device)

    def _obs_loss(self, out: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """L_obs: flow-matching regression of ``out`` onto ``x1 - x0`` on the observed bridge."""
        if self.use_weight:
            weight = torch.exp(
                -((x0 - x1) ** 2).sum(dim=(1, 2, 3), keepdim=True).sqrt() / self.weight_epsilon
            )
        else:
            weight = 1.0
        residual = out - (x1 - x0)
        return (weight * (residual ** 2 + self.eps ** 2) ** (0.5 * self.loss_norm)).mean()

    def training_step(self, batch, _batch_idx):
        x1 = batch['noisy']
        B, C, H, W = x1.shape
        assert (C, H, W) == self.image_shape

        t = self._sample_t(B)

        x0 = torch.randn_like(x1)
        if self.use_ot_coupling:
            x0 = self._ot_couple_x0(x0, x1)
        xt = (t * x1 + (1 - t) * x0).detach()

        t_sq = t.squeeze(dim=(1, 2, 3))
        out = self._predict(xt, t_sq)

        loss = self._obs_loss(out, x0, x1)

        self.log("loss", loss)
        self.best_loss = torch.minimum(self.best_loss, loss.detach())
        self.log("best_loss", self.best_loss, prog_bar=True)
        return loss

    def _generate_impl(
        self,
        batch_size: int = 64,
        timesteps: Iterable[float] | None = None,
        solver: Literal['euler', 'heun', 'dopri5'] = 'euler',
        sampler: Literal['default_sampler', 'anchored_sampler'] = 'default_sampler',
        atol: float = 1e-5,
        rtol: float = 1e-5,
    ) -> torch.Tensor:
        """ODE solve from x0 ~ N(0,I) to x1; shared by all subclasses.

        ``solver='dopri5'`` integrates the velocity field with an adaptive
        Dormand-Prince solver (via ``torchdiffeq``), reproducing the sampling
        protocol of Lipman et al. (atol=rtol=1e-5); ``timesteps``/``sampler``
        are ignored in that mode.
        """
        assert solver in ('euler', 'heun', 'dopri5')
        assert sampler in ('default_sampler', 'anchored_sampler')

        was_training = self.training
        self.eval()

        size = (batch_size, *self.image_shape)
        x0 = torch.randn(size, device=self.device)
        x = x0.clone()

        if solver == 'dopri5':
            try:
                import torchdiffeq
            except ImportError as e:
                raise RuntimeError(
                    "torchdiffeq is required for solver='dopri5'. "
                    "Install it with: pip install torchdiffeq"
                ) from e

            def vf(t_scalar, x_t):
                t = t_scalar.reshape(1).expand(batch_size)
                vt, _ = self._predict_x1hat(x_t, t, x0)
                return vt

            # Integrate t: 0 -> 1-eps (eps=1e-4 mirrors training's terminal cutoff).
            t_span = torch.tensor([0.0, 0.9999], device=self.device)
            x = torchdiffeq.odeint(vf, x0, t_span, method='dopri5', atol=atol, rtol=rtol)[-1]

            if was_training:
                self.train()
            return x

        if timesteps is None:
            timesteps = np.linspace(0, 0.9999, 51)  # 50 uniform steps
        steps = list(pairwise(timesteps))

        for i, (t_val, t_next_val) in enumerate(steps):
            dt = t_next_val - t_val

            t      = torch.full((batch_size,), t_val,      device=self.device)
            t_next = torch.full((batch_size,), t_next_val, device=self.device)
            t_expanded      = t.view(-1, 1, 1, 1)
            t_next_expanded = t_next.view(-1, 1, 1, 1)

            vt, x1hat = self._predict_x1hat(x, t, x0)

            if solver == 'heun' and i < len(steps) - 1:
                if sampler == 'default_sampler':
                    x_pred = x + vt * dt
                else:  # anchored_sampler
                    x_pred = t_next_expanded * x1hat + (1 - t_next_expanded) * x0
                vt_next, _ = self._predict_x1hat(x_pred, t_next, x0)
                vt    = (vt + vt_next) / 2
                x1hat = x + (1 - t_expanded) * vt  # recompute with averaged vt

            if sampler == 'default_sampler':
                x = x + vt * dt
            else:  # anchored_sampler
                x = t_next_expanded * x1hat + (1 - t_next_expanded) * x0

        if was_training:
            self.train()
        return x

    @torch.no_grad()
    def generate(
        self,
        batch_size: int = 64,
        timesteps: Iterable[float] | None = None,
        solver: Literal['euler', 'heun', 'dopri5'] = 'euler',
        sampler: Literal['default_sampler', 'anchored_sampler'] = 'default_sampler',
        atol: float = 1e-5,
        rtol: float = 1e-5,
    ) -> torch.Tensor:
        """Unconditional generation using EMA weights (if available).

        Args:
            batch_size: Number of samples to generate.
            timesteps: Monotonically increasing sequence of timesteps in [0, 1].
                Consecutive pairs define the ODE steps. Defaults to 50 uniform
                steps (``np.linspace(0, 0.9999, 51)``). Ignored when
                ``solver='dopri5'``.
            solver: ``'euler'`` for first-order, ``'heun'`` for second-order,
                ``'dopri5'`` for adaptive Dormand-Prince (torchdiffeq).
            sampler: ``'default_sampler'`` for standard Euler/Heun update;
                ``'anchored_sampler'`` re-interpolates from x0 at each step
                (Algorithm 2 of arxiv:2405.20320). Ignored when ``solver='dopri5'``.
            atol, rtol: absolute/relative tolerances for the ``dopri5`` solver.
        """
        with self._use_ema_weights():
            return self._generate_impl(batch_size, timesteps, solver, sampler, atol, rtol)

    # --- Optimizer / Scheduler ---

    def configure_optimizers(self):
        opt_fn = self.partial_optimizer if self.partial_optimizer is not None else partial(AdamW, lr=1e-4, weight_decay=1e-4)
        optimizer = opt_fn(self.parameters())

        if self.partial_scheduler is not None:
            main_scheduler = self.partial_scheduler(optimizer)
        elif self.max_steps > 0:
            main_scheduler = CosineAnnealingLR(optimizer, T_max=self.max_steps, eta_min=1e-6)
        else:
            return optimizer

        if self.warmup_steps > 0:
            warmup = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=self.warmup_steps)
            scheduler = SequentialLR(optimizer, [warmup, main_scheduler], milestones=[self.warmup_steps])
        else:
            scheduler = main_scheduler

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        if self.clip_grad_norm is not None:
            self.clip_gradients(optimizer, gradient_clip_val=self.clip_grad_norm, gradient_clip_algorithm="norm")
