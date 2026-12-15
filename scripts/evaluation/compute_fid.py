"""Compute FID for a trained run.

Loads the config saved in logs/<run_name>/ (or a given config file), builds
the model, loads the latest checkpoint, generates images with clean-fid, and
reports the FID score. Sampling hyperparameters can be overridden at the command
line without retraining.

Usage:
    python scripts/evaluation/compute_fid.py <run_name> <dataset_name> [OPTIONS]

Examples:
    python scripts/evaluation/compute_fid.py my_run lsun_bedroom
    python scripts/evaluation/compute_fid.py my_run lsun_bedroom --devices 4
    python scripts/evaluation/compute_fid.py my_run lsun_bedroom --num_steps 50 --rho 0.7
    python scripts/evaluation/compute_fid.py my_run lsun_bedroom --ckpt_path logs/my_run/epoch-42.ckpt

Seed protocol:
    Each generated image is seeded by ``seed + global_image_index``. To replicate
    the Ambient Diffusion evaluation protocol (FID over 3× 50k samples with
    disjoint seeds 1-50k, 50k-100k, 100k-150k), run with --seed 0, 50000, 100000
    while keeping --num_images 50000.
"""

import os
import shutil
import tempfile
from pathlib import Path

import click
import fiddle as fdl
import lightning as L
import numpy as np
import torch
import torch.distributed as dist
from cleanfid import fid
from PIL import Image
from tqdm import tqdm

from src.models.cfm import CFMModel
from src.utils.config import get_run_config, parse_fiddle_config
from src.utils.image import normalize_to_uint8


def find_checkpoint(log_dir: Path) -> Path | None:
    last_ckpt = log_dir / "last.ckpt"
    if last_ckpt.exists():
        return last_ckpt
    ckpts = sorted(log_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime)
    return ckpts[-1] if ckpts else None


def load_checkpoint(model, ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.on_load_checkpoint(ckpt)
    model.load_state_dict(ckpt["state_dict"])


def _build_base_cfm_gen_kwargs(solver, sampler, num_steps, atol, rtol):
    """Sampler kwargs for the base ``CFMModel.generate``.

    Only the plain CFMModel exposes ``solver``/``sampler``/``timesteps``; the
    correction subclasses read attributes set in ``main`` instead, so for those
    we pass no kwargs (empty dict).
    """
    if solver == "dopri5":
        return {"solver": "dopri5", "atol": atol, "rtol": rtol}
    return {
        "timesteps": np.linspace(0, 0.9999, (num_steps or 50) + 1),
        "solver": solver or "euler",
        "sampler": sampler or "default_sampler",
    }


def _save_uint8(imgs: torch.Tensor, out_dir: str, start: int):
    """Rescale a (B, C, H, W) generation batch to uint8 PNGs numbered from ``start``."""
    imgs = normalize_to_uint8(imgs).cpu()  # (B, C, H, W) uint8
    for i, img in enumerate(imgs):
        arr = img.permute(1, 2, 0).numpy()  # (H, W, C)
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]  # (H, W) grayscale for PIL
        Image.fromarray(arr).save(Path(out_dir) / f"{start + i:06d}.png")


def generate_to_dir(
    fabric: L.Fabric,
    model,
    num_images: int,
    batch_size: int,
    gen_dir: str,
    seed: int,
    gen_kwargs: dict,
    eval_noisy: bool = False,
    noisy_gen_dir: str | None = None,
):
    """Each rank generates its share of images into gen_dir, then barriers.

    Each batch is seeded by ``seed + global_image_index`` (the index of the
    batch's first image across all ranks). This makes the seed range disjoint
    across runs spaced by num_images, replicating the Ambient Diffusion protocol.

    ``gen_kwargs`` are forwarded to ``model.generate`` (sampler overrides for the
    base CFMModel; empty for correction models).

    When ``eval_noisy`` is set (correction models only), ``generate`` is called
    with ``return_noisy=True`` and returns ``(denoised, noisy)`` from the same
    trajectory; the denoised images go to ``gen_dir`` and the noisy ones (the
    observed bridge carried to t≈1) to ``noisy_gen_dir``, same file indexing.
    """
    rank = fabric.global_rank
    world_size = fabric.world_size
    n_local = num_images // world_size + (1 if rank < num_images % world_size else 0)
    start_idx = rank * (num_images // world_size) + min(rank, num_images % world_size)

    with torch.random.fork_rng(devices=[fabric.device] if fabric.device.type == "cuda" else []):
        pbar = tqdm(total=n_local, disable=(rank != 0), desc="Generating images", position=0)
        idx = 0
        while idx < n_local:
            bs = min(batch_size, n_local - idx)
            batch_seed = seed + start_idx + idx
            torch.manual_seed(batch_seed)
            if fabric.device.type == "cuda":
                torch.cuda.manual_seed(batch_seed)
            with torch.no_grad():
                out = model.generate(batch_size=bs, return_noisy=True, **gen_kwargs) if eval_noisy \
                    else model.generate(batch_size=bs, **gen_kwargs)
            if eval_noisy:
                denoised, noisy = out
                _save_uint8(denoised, gen_dir, start_idx + idx)
                _save_uint8(noisy, noisy_gen_dir, start_idx + idx)
            else:
                _save_uint8(out, gen_dir, start_idx + idx)
            idx += bs
            pbar.update(bs)
        pbar.close()

    fabric.barrier()


def _compute_fid_for_dir(gen_dir, dataset_name, dataset_res, mode, device):
    return fid.compute_fid(
        fdir1=gen_dir,
        dataset_name=dataset_name,
        dataset_res=dataset_res,
        dataset_split="custom",
        mode=mode,
        device=device,
        verbose=True,
    )


def _worker(
    fabric: L.Fabric,
    model,
    num_images: int,
    batch_size: int,
    dataset_name: str,
    dataset_res: int,
    mode: str,
    seed: int,
    gen_kwargs: dict,
    eval_noisy: bool = False,
):
    model = fabric.setup_module(model)
    model.mark_forward_method("generate")

    if fabric.world_size > 1:
        ema = [model._ema_weights]
        dist.broadcast_object_list(ema, src=0)
        model._ema_weights = ema[0]
        # AuxCorrectionCFMModel has a second EMA for the auxiliary network.
        if hasattr(model, "_aux_ema_weights"):
            aux_ema = [model._aux_ema_weights]
            dist.broadcast_object_list(aux_ema, src=0)
            model._aux_ema_weights = aux_ema[0]

    model.eval()

    # Rank 0 owns the output dir(s); the noisy dir is only allocated with
    # --eval_noisy and holds the observed bridge carried to t≈1.
    if fabric.is_global_zero:
        gen_dir = tempfile.mkdtemp()
        noisy_gen_dir = tempfile.mkdtemp() if eval_noisy else None
    else:
        gen_dir = None
        noisy_gen_dir = None
    dir_list = [gen_dir, noisy_gen_dir]
    if fabric.world_size > 1:
        dist.broadcast_object_list(dir_list, src=0)
    gen_dir, noisy_gen_dir = dir_list

    try:
        if fabric.is_global_zero:
            print(f"Generating {num_images} images on {fabric.world_size} device(s)...")
            print(f"Saving to {gen_dir}..." + (f" (noisy -> {noisy_gen_dir})" if eval_noisy else ""))

        generate_to_dir(fabric, model, num_images, batch_size, gen_dir, seed, gen_kwargs,
                        eval_noisy=eval_noisy, noisy_gen_dir=noisy_gen_dir)

        if fabric.is_global_zero:
            # Both denoised and noisy generations are scored against the SAME
            # (clean) reference stats, so the pair shows the correction pulling
            # samples toward clean (denoised FID < noisy FID).
            print(f"Computing FID (dataset='{dataset_name}', mode='{mode}')...")
            fid_score = _compute_fid_for_dir(gen_dir, dataset_name, dataset_res, mode, fabric.device)
            print(f"FID: {fid_score:.4f}")
            if eval_noisy:
                print("Computing noisy FID (same reference)...")
                fid_noisy = _compute_fid_for_dir(noisy_gen_dir, dataset_name, dataset_res, mode, fabric.device)
                print(f"FID_noisy: {fid_noisy:.4f}")
    finally:
        if fabric.is_global_zero:
            shutil.rmtree(gen_dir)
            if noisy_gen_dir is not None:
                shutil.rmtree(noisy_gen_dir)


@click.command()
@click.argument("run_name")
@click.argument("dataset_name")
@click.option("--config_file", default=None, type=click.Path(exists=True, dir_okay=False), help="Local config .py file. If omitted, uses the config saved in logs/<run_name>/.")
@click.option("--devices", default="auto", show_default=True, help="Number of GPUs (integer or 'auto').")
@click.option("--num_images", default=50_000, show_default=True, help="Number of images to generate for FID.")
@click.option("--seed", default=42, show_default=True, type=int, help="Base seed; image i is generated with seed (seed + i). Use disjoint offsets (e.g. 0/50000/100000) to replicate the 3x50k protocol.")
@click.option("--batch_size", default=128, show_default=True, help="Generation batch size per device.")
@click.option("--num_steps", default=None, type=int, help="Override sample_n_steps (correction models) / number of ODE steps (base CFMModel, ignored when --solver dopri5).")
@click.option("--rho", default=None, type=float, help="Override sample_time_rho.")
@click.option("--t_cutoff", default=None, type=float, help="Override sample_t_cutoff (correction models only).")
@click.option("--method", default=None, type=click.Choice(["heun", "euler", "dopri5"]), help="Override sample_method (correction models; alias for --solver, which takes precedence).")
@click.option("--solver", default=None, type=click.Choice(["euler", "heun", "dopri5"]), help="ODE solver/integrator. For correction models, sets sample_method.")
@click.option("--sampler", default=None, type=click.Choice(["default_sampler", "anchored_sampler"]), help="Base CFMModel update rule (ignored when solver is dopri5).")
@click.option("--atol", default=1e-5, show_default=True, type=float, help="Absolute tolerance for dopri5.")
@click.option("--rtol", default=1e-5, show_default=True, type=float, help="Relative tolerance for dopri5.")
@click.option("--dataset_res", default=32, show_default=True, help="Image resolution for clean-fid stats lookup.")
@click.option("--mode", default="legacy_tensorflow", show_default=True, type=click.Choice(["clean", "legacy_pytorch", "legacy_tensorflow"]), help="clean-fid mode.")
@click.option("--ckpt_path", default=None, type=click.Path(exists=True, dir_okay=False), help="Path to checkpoint. If omitted, uses latest in logs/<run_name>/.")
@click.option("--use_ema/--no_ema", "use_ema", default=True, show_default=True, help="Generate with EMA weights instead of the raw checkpoint weights.")
@click.option("--ema_decay", default=None, type=float, help="Select a specific EMA when the run tracked several (see CFMModel ema_decay). Defaults to the primary EMA.")
@click.option("--eval_noisy", is_flag=True, default=False,
              help="Correction models only: also report the FID of the observed NOISY sample "
                   "(the bridge carried to t=1) against the same reference stats, printed as "
                   "'FID_noisy:'. Both come from one trajectory. Not supported for a base CFMModel.")
def main(run_name, dataset_name, config_file, devices, num_images, seed, batch_size,
         num_steps, rho, t_cutoff, method, solver, sampler, atol, rtol, dataset_res, mode, ckpt_path,
         use_ema, ema_decay, eval_noisy):
    """Compute FID for a trained run."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if config_file:
        if local_rank == 0:
            print(f"Loading config from: {config_file}")
        cfg = parse_fiddle_config(config_file)
    else:
        if local_rank == 0:
            print(f"Loading config for run: {run_name}")
        cfg = get_run_config(run_name)

    model = fdl.build(cfg.model)

    if ckpt_path is None:
        log_dir = Path("logs") / run_name
        ckpt_path = find_checkpoint(log_dir)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint found in {log_dir}")
    else:
        ckpt_path = Path(ckpt_path)

    # AuxCorrectionCFMModel builds self.model lazily in setup(); all ranks must
    # call this so the primary network exists before fabric.setup_module syncs
    # parameters across GPUs.
    model.setup("test")

    if local_rank == 0:
        print(f"Loading checkpoint: {ckpt_path}")
        load_checkpoint(model, str(ckpt_path))

    # When not using EMA, drop the restored EMA weights so generate() falls back
    # to the raw checkpoint weights (see CFMModel._use_ema_weights).
    if not use_ema:
        model._ema_weights = None
        if hasattr(model, "_aux_ema_weights"):
            model._aux_ema_weights = None
        if local_rank == 0:
            print("Using raw checkpoint weights (EMA disabled).")
    else:
        # Only rank 0 loaded the checkpoint; _worker broadcasts the selected
        # EMA to the other ranks.
        if ema_decay is not None and local_rank == 0:
            model.select_ema(ema_decay)
        if local_rank == 0:
            print(f"Using EMA weights{f' (decay={ema_decay})' if ema_decay is not None else ''}.")

    if num_steps is not None:
        model.sample_n_steps = num_steps
        if local_rank == 0:
            print(f"num_steps: {num_steps}")
    if rho is not None:
        model.sample_time_rho = rho
        if local_rank == 0:
            print(f"rho: {rho}")
    if t_cutoff is not None:
        if hasattr(model, "sample_t_cutoff"):
            model.sample_t_cutoff = t_cutoff
            if local_rank == 0:
                print(f"t_cutoff: {t_cutoff}")
        elif local_rank == 0:
            print(f"--t_cutoff ignored: {type(model).__name__} has no t_cutoff (base CFMModel).")

    # The base CFMModel takes solver/sampler/timesteps via generate(); the
    # correction subclasses override generate() and read sampling config from
    # attributes instead, so we set those attributes here and forward sampler
    # kwargs only for the base model.
    is_base_cfm = type(model).generate is CFMModel.generate
    if eval_noisy and is_base_cfm:
        raise click.UsageError(
            "--eval_noisy requires a correction model (e.g. AnalyticCorrectionCFMModel); "
            "a base CFMModel has no denoised/noisy split."
        )
    if is_base_cfm:
        gen_kwargs = _build_base_cfm_gen_kwargs(solver, sampler, num_steps, atol, rtol)
        if local_rank == 0:
            print(f"Base CFMModel sampler kwargs: {gen_kwargs}")
    else:
        gen_kwargs = {}
        # Correction models pick their integrator from sample_method; both
        # --method and --solver select it (--solver takes precedence).
        integrator = solver or method
        if integrator is not None:
            model.sample_method = integrator
            if local_rank == 0:
                print(f"sample_method: {integrator}")
        if model.sample_method == "dopri5":
            model.sample_atol = atol
            model.sample_rtol = rtol
            if local_rank == 0:
                print(f"dopri5 tolerances: atol={atol}, rtol={rtol}")

    if local_rank == 0:
        assert fid.test_stats_exists(dataset_name, mode), (
            f"clean-fid: stats '{dataset_name}' (mode='{mode}') not registered. "
            "Run cleanfid.fid.make_custom_stats() first."
        )

    devices_arg = int(devices) if devices != "auto" else "auto"

    fabric = L.Fabric(accelerator="auto", devices=devices_arg)
    fabric.launch(
        _worker,
        model,
        num_images=num_images,
        batch_size=batch_size,
        dataset_name=dataset_name,
        dataset_res=dataset_res,
        mode=mode,
        seed=seed,
        gen_kwargs=gen_kwargs,
        eval_noisy=eval_noisy,
    )


if __name__ == "__main__":
    main()
