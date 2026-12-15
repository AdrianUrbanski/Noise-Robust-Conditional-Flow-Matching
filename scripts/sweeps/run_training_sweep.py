"""Optuna-based training sweep.

Each process runs --n_trials trials, pulling from a shared Optuna study
stored in a SQLite database on the shared filesystem. All trials in a study are
grouped under the same W&B group for easy comparison.

Run one trial (repeat, or run in parallel with a shared --study_name):

    python scripts/sweeps/run_training_sweep.py \\
        src/config/celeba_hq/sweeps/awgn_variable_delta_kappa.py

Log to W&B (set WANDB_ENTITY and WANDB_PROJECT):

    python scripts/sweeps/run_training_sweep.py \\
        src/config/celeba_hq/sweeps/awgn_variable_delta_kappa.py \\
        --wandb

Several trials in a row:

    python scripts/sweeps/run_training_sweep.py \\
        src/config/celeba_hq/sweeps/awgn_variable_delta_kappa.py --n_trials 3
"""
import warnings
from datetime import datetime
from pathlib import Path

import click
import fiddle as fdl
import lightning as L
import optuna
from lightning.pytorch.callbacks import ModelCheckpoint

from src.config.schemas import ExperimentConfig, SweepConfig
from src.utils.config import config_to_code, parse_fiddle_config, save_run_config
from src.utils.slurm import get_slurm_job_id, get_slurm_master_job_id
from src.utils.trainer import bind_run_dir


@click.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--n_trials", type=int, default=1, show_default=True, help="Trials to run in this process.")
@click.option("--wandb", "use_wandb", is_flag=True, default=False, help="Log to Weights & Biases.")
@click.option("--seed", type=int, default=42)
@click.option("--study_name", type=str, default=None, help="Reuse an existing study by name (e.g. to retry failed trials).")
def main(config_path, n_trials, use_wandb, seed, study_name):
    """Run an Optuna hyperparameter sweep.

    CONFIG_PATH: Sweep config .py file (must export build_config() -> fdl.Config[SweepConfig]).
    """
    L.seed_everything(seed)

    sweep_cfg: SweepConfig = fdl.build(parse_fiddle_config(config_path))
    if not isinstance(sweep_cfg, SweepConfig):
        raise click.UsageError(
            f"{config_path}: build_config() must return fdl.Config[SweepConfig], "
            f"got {type(sweep_cfg).__name__}."
        )

    if study_name is None:
        master_job_id = get_slurm_master_job_id()
        suffix = master_job_id if master_job_id is not None else datetime.now().strftime("%Y%m%d_%H%M%S")
        study_name = f"{sweep_cfg.name}_{suffix}"

    storage = sweep_cfg.storage
    if storage is None:
        db_dir = Path("logs/sweeps") / study_name
        db_dir.mkdir(parents=True, exist_ok=True)
        storage = optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(str(db_dir / "optuna.log"))
        )

    base_cfg = sweep_cfg.build_experiment_config()

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=sweep_cfg.sampler,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: _run_trial(trial, base_cfg, sweep_cfg.suggest, study_name, use_wandb, seed),
        n_trials=n_trials,
        catch=(Exception,),
    )


def _run_trial(trial: optuna.Trial, base_cfg: fdl.Config, suggest_fn, study_name: str, use_wandb: bool, seed: int) -> float:
    cfg = suggest_fn(trial, base_cfg)
    assert cfg is not None, "suggest() must return cfg"

    job_id = get_slurm_job_id()
    suffix = job_id if job_id is not None else datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{study_name}_t{trial.number:03d}_{suffix}"
    log_dir = f"logs/{run_name}"

    bind_run_dir(cfg.training_cfg.lightning_trainer.callbacks, log_dir)
    save_run_config(config_to_code(cfg), run_name)

    built_cfg: ExperimentConfig = fdl.build(cfg)
    model = built_cfg.model

    logger = []
    partial_wandb_logger = built_cfg.training_cfg.wandb_logger
    if partial_wandb_logger is not None and use_wandb:
        wandb_logger = partial_wandb_logger(
            id=run_name,
            name=run_name,
            resume="allow",
            group=study_name,
            tags=["sweep", f"seed:{seed}"],
        )
        wandb_logger.experiment.config.update({"trial_number": trial.number, **trial.params})
        logger.append(wandb_logger)

    trainer = built_cfg.training_cfg.lightning_trainer(logger=logger, default_root_dir=log_dir)
    trainer.fit(model=model, datamodule=built_cfg.data_module)

    for cb in trainer.callbacks:
        if isinstance(cb, ModelCheckpoint) and cb.monitor == "fid":
            if cb.best_model_score is not None:
                return float(cb.best_model_score)

    warnings.warn(f"Trial {trial.number}: no FID-monitoring ModelCheckpoint found; returning inf.")
    return float("inf")


if __name__ == "__main__":
    main()
