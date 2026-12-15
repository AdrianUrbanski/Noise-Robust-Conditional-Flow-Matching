"""Helpers shared by the launchers that turn a ``TrainingConfig`` into a ``L.Trainer``."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import fiddle as fdl

if TYPE_CHECKING:
    import lightning as L

    from src.config.schemas import TrainingConfig


def _under(log_dir: str, sub: str | None) -> str:
    """``log_dir/sub`` (or ``log_dir`` when empty). Idempotent: configs re-loaded from a
    run already contain the bound path."""
    if not sub:
        return log_dir
    sub = str(sub)
    if sub == log_dir or sub.startswith(f"{log_dir}/"):
        return sub
    return f"{log_dir}/{sub}"


def bind_run_dir(callbacks: Iterable[fdl.Config], log_dir: str) -> None:
    """Place callback outputs under the run directory. Operates on the *unbuilt* config.

    ``ModelCheckpoint`` resolves a relative ``dirpath`` against the cwd at construction, so
    this must run before ``fdl.build``. A ``dirpath`` in the config is a sub-directory of the
    run (``None`` -> the run directory itself). Callbacks whose class sets
    ``run_dir_relative = True`` get the same treatment for ``output_dir``.
    """
    for cb in callbacks:
        if hasattr(cb, "dirpath"):
            cb.dirpath = _under(log_dir, cb.dirpath)
        if getattr(fdl.get_callable(cb), "run_dir_relative", False):
            cb.output_dir = _under(log_dir, cb.output_dir)


def trainer_callbacks(training_cfg: TrainingConfig) -> list[L.Callback]:
    """The (mutable) list of built callbacks held by the built ``lightning_trainer`` partial."""
    return training_cfg.lightning_trainer.keywords.setdefault("callbacks", [])
