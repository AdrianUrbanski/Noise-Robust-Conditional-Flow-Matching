"""Monitoring callbacks for :class:`~src.models.denoiser.SelfSupervisedDenoiser`.

A denoiser run has no ``generate``, so ``FIDCallback`` and
``WandbImageLoggerCallback`` do not apply. What replaces them is PSNR against the
clean images the dataset happens to carry, plus a side-by-side image grid.

**The clean images are used for monitoring only — never as a training signal.**
``SelfSupervisedDenoiser.training_step`` reads ``batch['noisy']`` and nothing
else; these callbacks touch ``batch['clean']`` outside the graph, under
``no_grad``, purely so checkpoint selection and early stopping have something
better than the self-supervised loss to key on. If that distinction is ever
blurred the baseline stops being self-supervised and the comparison against
NR-CFM is void.

When the data module carries no corruption (it reads a zip of already noisy
images), ``clean`` is a copy of ``noisy`` and PSNR is meaningless. Both callbacks detect that and disable themselves with a warning,
so those runs must select checkpoints on ``loss`` instead.
"""

from __future__ import annotations

import lightning as L
import torch
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_warn

from src.utils.image import to_grid


def _psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """PSNR in dB for images in [-1, 1], scored on the [0, 1] scale (peak = 1)."""
    mse = (pred.clamp(-1, 1) - target).div(2).pow(2).flatten(1).mean(dim=1)
    return (-10.0 * torch.log10(mse.clamp_min(1e-12))).mean()


def _clean_is_distinct(batch: dict) -> bool:
    """False when the data module has no corruption, so ``clean`` mirrors ``noisy``."""
    return not torch.equal(batch["clean"], batch["noisy"])


class DenoiserPSNRCallback(L.Callback):
    """Log ``psnr`` of ``denoise(noisy)`` against ``clean`` every ``every_n_steps``.

    Scores the *training* batches as they arrive rather than pulling from the
    dataloader: no data module in this repo defines a validation split, and
    re-iterating ``trainer.train_dataloader`` would reset the shared
    ``persistent_workers`` iterator out from under the training loop. So on the
    trigger step the callback arms itself and then averages over the next
    ``num_batches`` batches it is handed. A training-set PSNR is fine for its
    purpose: ranking checkpoints of one run against each other.

    Runs under ``_use_ema_weights`` so the reported PSNR reflects the weights
    inference will actually use, and so the live weights survive untouched.
    """

    def __init__(self, every_n_steps: int = 5_000, num_batches: int = 1):
        super().__init__()
        if num_batches < 1:
            raise ValueError(f"num_batches must be >= 1, got {num_batches}")
        self.every_n_steps = every_n_steps
        # Default 1 so ``psnr`` lands on the same step ModelCheckpoint fires on.
        # Raising it averages over more images but delays the log by num_batches-1
        # steps, which would hand ModelCheckpoint the previous window's value.
        self.num_batches = num_batches
        self._disabled = False
        self._pending = 0
        self._total = 0.0
        self._seen = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if self._disabled:
            return
        if self._pending == 0:
            if step == 0 or step % self.every_n_steps != 0:
                return
            if not _clean_is_distinct(batch):
                self._disabled = True
                rank_zero_warn(
                    "DenoiserPSNRCallback: batch['clean'] equals batch['noisy'], so the data "
                    "module carries no corruption. Disabling PSNR — select "
                    "checkpoints on 'loss' for this run."
                )
                return
            self._pending = self.num_batches
            self._total, self._seen = 0.0, 0

        params = {
            k: v.to(pl_module.device)
            for k, v in batch.get("corruption_params", {}).items()
        }
        with torch.no_grad(), pl_module._use_ema_weights():
            denoised = pl_module.denoise(batch["noisy"].to(pl_module.device), params)
        self._total += float(_psnr(denoised, batch["clean"].to(pl_module.device)))
        self._seen += 1
        self._pending -= 1

        if self._pending == 0 and self._seen:
            pl_module.log(
                "psnr",
                torch.tensor(self._total / self._seen, device=pl_module.device),
                prog_bar=True,
                sync_dist=True,
            )

    def state_dict(self):
        return {"disabled": self._disabled}

    def load_state_dict(self, state_dict):
        self._disabled = state_dict.get("disabled", False)


class DenoiserImageLoggerCallback(L.Callback):
    """Log a ``[noisy | denoised | clean]`` grid to W&B every ``every_n_steps``.

    Rows rather than a square grid, so the three versions of an image line up
    vertically and the eye can compare them directly.
    """

    def __init__(self, every_n_steps: int = 5_000, num_images: int = 8):
        super().__init__()
        self.every_n_steps = every_n_steps
        self.num_images = num_images

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if not isinstance(trainer.logger, WandbLogger) or not trainer.is_global_zero:
            return
        if step == 0 or step % self.every_n_steps != 0:
            return

        n = min(self.num_images, batch["noisy"].shape[0])
        noisy = batch["noisy"][:n].to(pl_module.device)
        params = {
            k: v[:n].to(pl_module.device)
            for k, v in batch.get("corruption_params", {}).items()
        }
        with torch.no_grad(), pl_module._use_ema_weights():
            denoised = pl_module.denoise(noisy, params)

        rows = [noisy, denoised]
        if _clean_is_distinct(batch):
            rows.append(batch["clean"][:n].to(pl_module.device))
        grid = to_grid(torch.cat(rows, dim=0), nrow=n)
        trainer.logger.log_image("noisy_denoised_clean", [grid])
