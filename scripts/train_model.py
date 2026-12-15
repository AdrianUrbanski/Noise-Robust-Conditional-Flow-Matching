import warnings
from datetime import datetime
from typing import TYPE_CHECKING

import click
import fiddle as fdl
import lightning as L
import torch
from fiddle.printing import as_dict_flattened

from src.callbacks.early_stopping import EarlyStoppingCallback
from src.callbacks.fid import FIDCallback
from src.utils.checkpoint import find_latest_ckpt
from src.utils.config import (
    config_to_code,
    get_run_config,
    parse_fiddle_config,
    save_run_config,
    validate_config_serializable,
)
from src.utils.slurm import get_slurm_job_id
from src.utils.trainer import bind_run_dir, trainer_callbacks

if TYPE_CHECKING:
    from lightning.pytorch.loggers import Logger

    from src.config.schemas import ExperimentConfig


@click.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False, file_okay=True), required=False)
@click.option("--resume_run_name", type=str, default=None)
@click.option("--wandb", "use_wandb", is_flag=True, default=False,
              help="Log to Weights & Biases. Set the project with the WANDB_ENTITY and WANDB_PROJECT environment variables.")
@click.option("--seed", type=int, default=42)
@click.option(
    "--extra_steps",
    type=int,
    default=None,
    help="Extend an existing run by this many additional steps, using a fixed LR (no scheduler).",
)
@click.option(
    "--fixed_lr",
    type=float,
    default=None,
    help="Fixed LR to use when extending with --extra_steps. Defaults to the final LR stored in the checkpoint.",
)
@click.option(
    "--ckpt_path",
    type=click.Path(exists=True, dir_okay=False, file_okay=True),
    default=None,
    help="Explicit checkpoint path to resume from. Overrides the auto-discovered checkpoint.",
)
@click.option(
    "--weights_only",
    is_flag=True,
    default=False,
    help="Load only model weights from --ckpt_path, ignoring optimizer/scheduler state. "
         "Use to start a new run with transferred weights and a fresh optimizer.",
)
@click.option(
    "--gen_batch_size",
    type=int,
    default=None,
    help="Override the FIDCallback gen_batch_size for this run.",
)
@click.option(
    "--no_ema",
    is_flag=True,
    default=False,
    help="Disable EMA: sets ema_decay=0 so EMA is neither restored from the "
         "checkpoint nor updated/used during this run.",
)
@click.option(
    "--no_early_stopping",
    is_flag=True,
    default=False,
    help="Remove any EarlyStopping callbacks so the run trains to max_steps.",
)
def main(config_path, resume_run_name, use_wandb, seed, extra_steps, fixed_lr, ckpt_path, weights_only, gen_batch_size, no_ema, no_early_stopping):
    L.seed_everything(seed)

    if resume_run_name is not None:
        cfg: fdl.Config[ExperimentConfig] = get_run_config(resume_run_name)
        run_name = resume_run_name
    else:
        cfg: fdl.Config[ExperimentConfig] = parse_fiddle_config(config_path)
        validate_config_serializable(cfg)
        run_name = cfg.name
        job_id = get_slurm_job_id()
        if job_id is not None:
            run_name += f"_{job_id}"
        else:
            run_name += f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # A SLURM requeue keeps the job id, so the run name, and with it logs/{run_name}, is
        # the same as before the requeue: continue from its checkpoint.
        if find_latest_ckpt(run_name) is not None:
            resume_run_name = run_name

    log_dir = f"logs/{run_name}"
    # Place checkpoints (and other run-relative callback outputs) under the run directory.
    bind_run_dir(cfg.training_cfg.lightning_trainer.callbacks, log_dir)

    # A new run records its config. A resumed run keeps the one it was started with.
    config_code = None
    if config_path is not None and resume_run_name is None:
        config_code = config_to_code(cfg)
        save_run_config(config_code, run_name)

    explicit_ckpt_path = ckpt_path
    ckpt_path = None
    if resume_run_name is not None:
        ckpt_path = find_latest_ckpt(run_name)
        if ckpt_path is None:
            warnings.warn(f"No checkpoint found in {log_dir}")

    if explicit_ckpt_path is not None:
        ckpt_path = explicit_ckpt_path

    # Resolve max_steps and fixed LR when extending an existing run.
    trainer_overrides: dict = {}
    freeze_lr: float | None = None
    if extra_steps is not None:
        if ckpt_path is None:
            raise click.UsageError("--extra_steps requires a checkpoint to resume from.")
        ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        current_step: int = ckpt_data.get("global_step", 0)
        trainer_overrides["max_steps"] = current_step + extra_steps

        if fixed_lr is not None:
            freeze_lr = fixed_lr
        else:
            # Read the final LR from the first optimizer param group in the checkpoint.
            opt_states = ckpt_data.get("optimizer_states", [])
            if opt_states and opt_states[0].get("param_groups"):
                freeze_lr = opt_states[0]["param_groups"][0]["lr"]
                print(f"Resuming with fixed LR={freeze_lr:.2e} for {extra_steps} additional steps "
                      f"(global_step {current_step} → {trainer_overrides['max_steps']}).")
            else:
                warnings.warn("Could not read LR from checkpoint; scheduler will not be disabled.")

    if weights_only and ckpt_path is None:
        raise click.UsageError("--weights_only requires --ckpt_path.")

    built_cfg: ExperimentConfig = fdl.build(cfg)

    callbacks = trainer_callbacks(built_cfg.training_cfg)

    if gen_batch_size is not None:
        for cb in callbacks:
            if isinstance(cb, FIDCallback):
                cb.gen_batch_size = gen_batch_size

    if no_early_stopping:
        es_types = (EarlyStoppingCallback, L.pytorch.callbacks.EarlyStopping)
        kept = [cb for cb in callbacks if not isinstance(cb, es_types)]
        removed = len(callbacks) - len(kept)
        callbacks[:] = kept  # in place: the list is shared with the built trainer partial
        print(f"--no_early_stopping: removed {removed} EarlyStopping callback(s).")

    model = built_cfg.model

    if no_ema:
        model.ema_decay = 0
        model._ema_weights = None
        if hasattr(model, "_aux_ema_weights"):
            model._aux_ema_weights = None

    if weights_only:
        ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt_data["state_dict"]
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            warnings.warn(f"Missing keys when loading weights: {missing}")
        if unexpected:
            warnings.warn(f"Unexpected keys when loading weights: {unexpected}")
        ckpt_path = None  # don't pass to trainer.fit — fresh optimizer

    # Disable the LR scheduler so training continues at a constant LR.
    if freeze_lr is not None:
        model.partial_scheduler = None
        model.warmup_steps = 0
        model.max_steps = -1  # prevents fallback cosine scheduler in configure_optimizers
        # Lightning will load the optimizer state from the checkpoint, restoring the
        # correct LR automatically.  The attributes above only affect configure_optimizers.

    logger: list[Logger] = []
    partial_wandb_logger = built_cfg.training_cfg.wandb_logger
    if partial_wandb_logger is not None and use_wandb:
        wandb_logger = partial_wandb_logger(
            id=run_name,
            name=run_name,
            resume="allow",
            tags=[f"seed: {seed}"],
        )
        logger.append(wandb_logger)

        if config_code is not None:
            import wandb

            wandb_logger.experiment.config.update(as_dict_flattened(cfg))
            artifact = wandb.Artifact(name=f"{run_name}_config", type="config")
            with artifact.new_file("config.py", mode="w") as file:
                file.write(config_code)
            wandb_logger.experiment.log_artifact(artifact)

    partial_csv_logger = built_cfg.training_cfg.csv_logger
    if partial_csv_logger is not None:
        logger.append(partial_csv_logger(save_dir=log_dir))

    data_module = built_cfg.data_module

    # Everything static (callbacks, steps, precision, strategy, devices, ...) lives in the config's
    # partial; only what exists at runtime is supplied here.
    trainer = built_cfg.training_cfg.lightning_trainer(
        logger=logger,
        default_root_dir=log_dir,
        **trainer_overrides,
    )
    trainer.fit(
        model=model,
        datamodule=data_module,
        ckpt_path=ckpt_path,
        weights_only=False,  # our own checkpoints are trusted; avoids torch 2.6's strict unpickler
    )


if __name__ == "__main__":
    main()
