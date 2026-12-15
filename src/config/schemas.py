from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import lightning as L
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from optuna.samplers import BaseSampler, TPESampler


@dataclass
class SweepConfig:
    name: str
    build_experiment_config: Callable
    suggest: Callable
    sampler: BaseSampler = field(default_factory=TPESampler)
    storage: str | None = None


@dataclass
class TrainingConfig:
    """Everything needed to run `trainer.fit`, except what only exists at runtime.

    `lightning_trainer` carries callbacks, max_steps, precision, strategy, devices, ... as a
    ``fdl.Partial(L.Trainer, ...)``. The launcher supplies only the loggers (named after the
    run) and ``default_root_dir`` when calling it.
    """

    wandb_logger: partial[WandbLogger] | None
    lightning_trainer: partial[L.Trainer]
    csv_logger: partial[CSVLogger] | None = None  # `save_dir` is supplied at runtime


@dataclass
class ExperimentConfig:
    name: str
    model: L.LightningModule
    data_module: L.LightningDataModule
    training_cfg: TrainingConfig
