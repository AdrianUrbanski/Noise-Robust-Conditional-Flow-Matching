import lightning as L
from lightning.pytorch.utilities.rank_zero import rank_zero_info


class EarlyStoppingCallback(L.Callback):
    """Step-aligned early stopping with warmup and divergence detection.

    Checks every `every_n_steps` steps (one step after FIDCallback logs, so
    callback_metrics is already populated). Patience and divergence checks are
    both skipped during the warmup period.

    Supports checkpoint resume via state_dict / load_state_dict.
    """

    def __init__(
        self,
        monitor: str,
        patience: int,
        mode: str = "min",
        every_n_steps: int = 5_000,
        warmup_steps: int = 0,
        divergence_threshold: float | None = None,
    ):
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.every_n_steps = every_n_steps
        self.warmup_steps = warmup_steps
        self.divergence_threshold = divergence_threshold
        self._best = float("inf") if mode == "min" else float("-inf")
        self._wait = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        # Fire one step after FIDCallback logs so callback_metrics is populated.
        if (step - 1) % self.every_n_steps != 0 or step <= 1:
            return
        value = trainer.callback_metrics.get(self.monitor)
        if value is None:
            return
        value = float(value)

        if step <= self.warmup_steps:
            return

        if self.divergence_threshold is not None and value > self.divergence_threshold:
            trainer.should_stop = True
            rank_zero_info(
                f"EarlyStoppingCallback: '{self.monitor}'={value:.4f} exceeded "
                f"divergence_threshold={self.divergence_threshold}. Stopping."
            )
            return

        improved = (value < self._best) if self.mode == "min" else (value > self._best)
        if improved:
            self._best = value
            self._wait = 0
        else:
            self._wait += 1
            if self._wait >= self.patience:
                trainer.should_stop = True
                rank_zero_info(
                    f"EarlyStoppingCallback: '{self.monitor}' did not improve for "
                    f"{self.patience} checks (best={self._best:.4f}). Stopping."
                )

    def state_dict(self):
        return {"best": self._best, "wait": self._wait}

    def load_state_dict(self, state_dict):
        self._best = state_dict["best"]
        self._wait = state_dict["wait"]
