"""FID sensitivity of the AWGN analytic correction to a misestimated sigma.

The analytic readout at the cutoff t is

    x1 = y + t²·g + (1 − t)·(v + t·g),    g = σ²·s_θ(y, t)
       = [y + (1 − t)·v] + t·σ²·s_θ(y, t)
       =        base      + t·σ²·s,

and the bridge trajectory y (and hence v, s) does not depend on σ — only the
final readout does. So one generation pass that caches ``base`` and ``s`` per
image gives the exact sample for *any* σ at the cost of an axpy, and the FID
sweep needs no further network evaluations.

Phase 1 (GPU, once): generate ``num_images`` trajectories with the model's
sampler (same seed protocol as compute_fid.py: batch seeded by
``seed + global_image_index``), with σ set to 0 so the model returns ``base``,
while ``_compute_correction`` is wrapped to capture s at the readout. Both are
written to float32 .npy memmaps in the cache dir. The first batch on each rank
is regenerated at the true σ to check the decomposition reproduces the model's
own output. A complete cache with matching settings is reused.

Phase 2: for each σ in the grid, x1 = base + t·σ²·s → uint8 PNGs → clean-fid.
Sigmas are split across ranks, so each GPU scores its share in parallel.
Results are appended to ``<cache_dir>/fid_<mode>.tsv`` and plotted.

Only AnalyticCorrectionCFMModel is supported.

Usage:
    python scripts/sweeps/sigma_sensitivity_fid.py <run_name> <dataset_name> --t_cutoff 0.975
    torchrun --standalone --nproc_per_node=4 scripts/sweeps/sigma_sensitivity_fid.py \\
        <run_name> cifar10 --t_cutoff 0.975 --solver dopri5 --devices 4
    # Re-score extra sigmas from the existing cache (no generation):
    ... --sigmas 0,0.1,0.15,0.25,0.3
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

import click
import fiddle as fdl
import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from cleanfid import fid
from PIL import Image
from tqdm import tqdm

from src.models.analytic_correction_cfm import AnalyticCorrectionCFMModel
from src.utils.config import get_run_config, parse_fiddle_config
from src.utils.image import normalize_to_uint8

# Settings that must match for a cached generation to be reused.
_CACHE_KEYS = ("run_name", "ckpt_path", "ema_decay", "num_images", "seed", "image_shape",
               "sample_method", "sample_t_cutoff", "sample_n_steps", "sample_time_rho",
               "sample_atol", "sample_rtol")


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


def _rank_slice(num_images: int, rank: int, world_size: int) -> tuple[int, int]:
    n_local = num_images // world_size + (1 if rank < num_images % world_size else 0)
    start = rank * (num_images // world_size) + min(rank, num_images % world_size)
    return start, n_local


def _seed_all(seed: int, device: torch.device):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def _cache_is_valid(cache_dir: Path, meta: dict) -> bool:
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        return False
    cached = json.loads(meta_path.read_text())
    return cached.get("complete", False) and all(cached.get(k) == meta[k] for k in _CACHE_KEYS)


def generate_cache(fabric: L.Fabric, model, meta: dict, cache_dir: Path, batch_size: int,
                   verify_tol: float) -> float:
    """Fill base.npy / score.npy; returns the readout time t (constant across images)."""
    rank, world_size = fabric.global_rank, fabric.world_size
    num_images, seed = meta["num_images"], meta["seed"]
    shape = (num_images, *meta["image_shape"])
    base_path, score_path = cache_dir / "base.npy", cache_dir / "score.npy"

    if fabric.is_global_zero:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "meta.json").unlink(missing_ok=True)
        for p in (base_path, score_path):
            np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=shape).flush()
    fabric.barrier()
    base_mm = np.load(base_path, mmap_mode="r+")
    score_mm = np.load(score_path, mmap_mode="r+")

    sigma_true = model.corruption_std
    captured = {}
    orig_correction = model._compute_correction

    def capturing_correction(y, t, v):
        # Called once per ODE step (heun/euler) or once (dopri5); the last call
        # is always the readout at t_cutoff, which overwrites earlier captures.
        captured["s"] = model._score_anchor(y, t, v)
        captured["t"] = t
        return orig_correction(y, t, v)

    model._compute_correction = capturing_correction

    start_idx, n_local = _rank_slice(num_images, rank, world_size)
    t_readout = None
    with torch.random.fork_rng(devices=[fabric.device] if fabric.device.type == "cuda" else []):
        pbar = tqdm(total=n_local, disable=(rank != 0), desc="Phase 1: generating")
        idx = 0
        while idx < n_local:
            bs = min(batch_size, n_local - idx)
            batch_seed = seed + start_idx + idx

            _seed_all(batch_seed, fabric.device)
            model.corruption_std = 0.0
            with torch.no_grad():
                base = model.generate(batch_size=bs)
            s, t = captured["s"], captured["t"]
            if not torch.all(t == t[0]):
                raise RuntimeError("Readout time differs across the batch; decomposition assumes a shared t.")
            t_val = float(t[0])
            if t_readout is None:
                t_readout = t_val
            elif t_val != t_readout:
                raise RuntimeError(f"Readout time changed between batches: {t_readout} vs {t_val}")

            if idx == 0:
                # Regenerate the first batch at the true sigma and compare with
                # base + t·σ²·s — guards the decomposition against sampler changes.
                _seed_all(batch_seed, fabric.device)
                model.corruption_std = sigma_true
                with torch.no_grad():
                    ref = model.generate(batch_size=bs)
                recon = base + t_val * sigma_true ** 2 * s
                err = (ref - recon).abs().max().item()
                print(f"[rank {rank}] decomposition check: max|x1_model − (base + tσ²s)| = {err:.3e}")
                if err > verify_tol:
                    raise RuntimeError(
                        f"Decomposition check failed on rank {rank}: max abs error {err:.3e} > "
                        f"{verify_tol:.1e}. Raise --verify_tol only if this is GPU nondeterminism."
                    )

            lo, hi = start_idx + idx, start_idx + idx + bs
            base_mm[lo:hi] = base.float().cpu().numpy()
            score_mm[lo:hi] = s.float().cpu().numpy()
            idx += bs
            pbar.update(bs)
        pbar.close()

    del model._compute_correction  # drop the instance override
    model.corruption_std = sigma_true
    base_mm.flush()
    score_mm.flush()
    del base_mm, score_mm

    # Ranks with no images (num_images < world_size) contribute None.
    t_all = [None] * world_size
    if world_size > 1:
        dist.all_gather_object(t_all, t_readout)
    else:
        t_all = [t_readout]
    t_set = {v for v in t_all if v is not None}
    if len(t_set) != 1:
        raise RuntimeError(f"Inconsistent readout times across ranks: {t_set}")
    t_readout = t_set.pop()

    fabric.barrier()
    if fabric.is_global_zero:
        (cache_dir / "meta.json").write_text(
            json.dumps({**meta, "t_readout": t_readout, "complete": True}, indent=2)
        )
    fabric.barrier()
    return t_readout


def _write_pngs(base_mm, score_mm, coef: float, out_dir: str, chunk: int):
    for lo in range(0, base_mm.shape[0], chunk):
        hi = min(lo + chunk, base_mm.shape[0])
        x1 = torch.from_numpy(base_mm[lo:hi] + np.float32(coef) * score_mm[lo:hi])
        imgs = normalize_to_uint8(x1).permute(0, 2, 3, 1).numpy()
        for i, arr in enumerate(imgs):
            Image.fromarray(arr[:, :, 0] if arr.shape[2] == 1 else arr).save(
                Path(out_dir) / f"{lo + i:06d}.png"
            )


def score_sigmas(fabric: L.Fabric, cache_dir: Path, sigmas: list[float], t_readout: float,
                 dataset_name: str, dataset_res: int, mode: str, chunk: int,
                 fid_num_workers: int) -> list[tuple[float, float]]:
    rank, world_size = fabric.global_rank, fabric.world_size
    base_mm = np.load(cache_dir / "base.npy", mmap_mode="r")
    score_mm = np.load(cache_dir / "score.npy", mmap_mode="r")

    local = []
    for sigma in sigmas[rank::world_size]:
        gen_dir = tempfile.mkdtemp()
        try:
            print(f"[rank {rank}] sigma={sigma:.5f}: writing {base_mm.shape[0]} images...")
            _write_pngs(base_mm, score_mm, t_readout * sigma ** 2, gen_dir, chunk)
            score = fid.compute_fid(
                fdir1=gen_dir,
                dataset_name=dataset_name,
                dataset_res=dataset_res,
                dataset_split="custom",
                mode=mode,
                device=fabric.device,
                num_workers=fid_num_workers,
                # Each rank scores on its own GPU; DataParallel would grab all of them.
                use_dataparallel=(world_size == 1),
                verbose=(rank == 0),
            )
            print(f"[rank {rank}] sigma={sigma:.5f}  FID={score:.4f}")
            local.append((sigma, score))
        finally:
            shutil.rmtree(gen_dir)

    gathered = [None] * world_size
    if world_size > 1:
        dist.all_gather_object(gathered, local)
    else:
        gathered = [local]
    return sorted(r for part in gathered for r in part)


def save_results(cache_dir: Path, results: list[tuple[float, float]], sigma_true: float,
                 mode: str, run_name: str):
    tsv = cache_dir / f"fid_{mode}.tsv"
    new_file = not tsv.exists()
    with open(tsv, "a") as f:
        if new_file:
            f.write("sigma\tsigma_ratio\tfid\n")
        for sigma, score in results:
            f.write(f"{sigma}\t{sigma / sigma_true}\t{score}\n")

    # Plot everything accumulated in the TSV (repeated sigmas: last one wins).
    data = np.atleast_1d(np.genfromtxt(tsv, delimiter="\t", names=True))
    by_sigma = dict(zip(data["sigma"], data["fid"]))
    xs = np.array(sorted(by_sigma))
    ys = np.array([by_sigma[x] for x in xs])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, "o-")
    ax.axvline(sigma_true, color="k", linestyle=":", label=f"true σ = {sigma_true:g}")
    ax.set_xlabel("σ used in correction")
    ax.set_ylabel(f"FID ({mode})")
    ax.set_title(f"σ sensitivity — {run_name}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cache_dir / f"fid_{mode}.png", dpi=150)
    plt.close(fig)
    return tsv


def _worker(fabric: L.Fabric, model, meta: dict, cache_dir: Path, sigmas: list[float],
            batch_size: int, verify_tol: float, force_regenerate: bool, dataset_name: str,
            dataset_res: int, mode: str, chunk: int, fid_num_workers: int, run_name: str):
    # No DDP wrapping: pure inference, and the wrapper would hide the methods
    # patched in generate_cache. Every rank loaded the checkpoint itself.
    model = model.to(fabric.device)
    model.eval()

    if not force_regenerate and _cache_is_valid(cache_dir, meta):
        t_readout = json.loads((cache_dir / "meta.json").read_text())["t_readout"]
        if fabric.is_global_zero:
            print(f"Reusing cache in {cache_dir} (t_readout={t_readout})")
    else:
        if fabric.is_global_zero:
            print(f"Phase 1: caching {meta['num_images']} samples to {cache_dir} "
                  f"on {fabric.world_size} device(s)...")
        t_readout = generate_cache(fabric, model, meta, cache_dir, batch_size, verify_tol)

    sigma_true = meta["sigma_true"]
    if fabric.is_global_zero:
        print(f"Phase 2: FID for {len(sigmas)} sigmas (true σ={sigma_true}, t={t_readout}): "
              + ", ".join(f"{s:.4f}" for s in sigmas))
    results = score_sigmas(fabric, cache_dir, sigmas, t_readout, dataset_name, dataset_res,
                           mode, chunk, fid_num_workers)

    if fabric.is_global_zero:
        print("\nsigma\tsigma_ratio\tFID")
        for sigma, score in results:
            print(f"{sigma:.5f}\t{sigma / sigma_true:.4f}\t{score:.4f}")
        tsv = save_results(cache_dir, results, sigma_true, mode, run_name)
        print(f"Results appended to {tsv} (plot: {tsv.with_suffix('.png')})")


@click.command()
@click.argument("run_name")
@click.argument("dataset_name")
@click.option("--config_file", default=None, type=click.Path(exists=True, dir_okay=False), help="Local config .py file. If omitted, uses the config saved in logs/<run_name>/.")
@click.option("--devices", default="auto", show_default=True, help="Number of GPUs (integer or 'auto').")
@click.option("--ckpt_path", default=None, type=click.Path(exists=True, dir_okay=False), help="Checkpoint path. If omitted, uses latest in logs/<run_name>/.")
@click.option("--ema_decay", default=None, type=float, help="Select a specific EMA when the run tracked several.")
@click.option("--num_images", default=50_000, show_default=True)
@click.option("--seed", default=42, show_default=True, type=int, help="Base seed; image i uses seed + i (as in compute_fid.py).")
@click.option("--batch_size", default=128, show_default=True, help="Generation batch size per device.")
@click.option("--t_cutoff", default=None, type=float, help="Override sample_t_cutoff (must be < 1).")
@click.option("--num_steps", default=None, type=int, help="Override sample_n_steps (heun/euler).")
@click.option("--rho", default=None, type=float, help="Override sample_time_rho (heun/euler).")
@click.option("--solver", default=None, type=click.Choice(["heun", "euler", "dopri5"]), help="Override sample_method.")
@click.option("--atol", default=1e-5, show_default=True, type=float, help="dopri5 absolute tolerance.")
@click.option("--rtol", default=1e-5, show_default=True, type=float, help="dopri5 relative tolerance.")
@click.option("--sigma_center", default=None, type=float, help="Centre of the sigma grid. Defaults to the model's corruption std (the true σ).")
@click.option("--rel_error", default=0.1, show_default=True, help="Grid spans sigma_center·(1 ± rel_error).")
@click.option("--num_sigmas", default=11, show_default=True, help="Number of linspace points (odd keeps the centre on the grid).")
@click.option("--sigmas", default=None, type=str, help="Comma-separated explicit sigmas; overrides the linspace grid.")
@click.option("--cache_dir", default=None, type=click.Path(file_okay=False), help="Defaults to outputs/sigma_sensitivity/<run_name>/<ckpt>_<solver>_tc<t>_seed<seed>_n<N>.")
@click.option("--force_regenerate", is_flag=True, default=False, help="Ignore an existing cache.")
@click.option("--verify_tol", default=1e-3, show_default=True, type=float, help="Max abs error allowed in the first-batch decomposition check.")
@click.option("--dataset_res", default=32, show_default=True)
@click.option("--mode", default="legacy_tensorflow", show_default=True, type=click.Choice(["clean", "legacy_pytorch", "legacy_tensorflow"]))
@click.option("--png_chunk", default=2048, show_default=True, help="Images per chunk read from the cache when writing PNGs.")
@click.option("--fid_num_workers", default=8, show_default=True, help="clean-fid dataloader workers per rank.")
def main(run_name, dataset_name, config_file, devices, ckpt_path, ema_decay, num_images,
         seed, batch_size, t_cutoff, num_steps, rho, solver, atol, rtol, sigma_center, rel_error,
         num_sigmas, sigmas, cache_dir, force_regenerate, verify_tol, dataset_res, mode,
         png_chunk, fid_num_workers):
    """Cache 50k analytic-model samples as (base, score) and sweep FID over sigma."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if config_file:
        cfg = parse_fiddle_config(config_file)
    else:
        cfg = get_run_config(run_name)
    model = fdl.build(cfg.model)

    if type(model)._compute_correction is not AnalyticCorrectionCFMModel._compute_correction:
        raise click.UsageError(
            f"{type(model).__name__} does not use the analytic σ²·s correction; "
            "this sweep only applies to AnalyticCorrectionCFMModel (AWGN)."
        )

    ckpt_path = Path(ckpt_path) if ckpt_path else find_checkpoint(Path("logs") / run_name)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found in logs/{run_name}")
    model.setup("test")
    if local_rank == 0:
        print(f"Loading checkpoint: {ckpt_path}")
    load_checkpoint(model, str(ckpt_path))
    if ema_decay is not None:
        model.select_ema(ema_decay)

    if t_cutoff is not None:
        model.sample_t_cutoff = t_cutoff
    if num_steps is not None:
        model.sample_n_steps = num_steps
    if rho is not None:
        model.sample_time_rho = rho
    if solver is not None:
        model.sample_method = solver
    model.sample_atol, model.sample_rtol = atol, rtol
    if model.sample_t_cutoff >= 1.0:
        raise click.UsageError("t_cutoff must be < 1: the readout must happen at a finite-score point.")

    if sigmas:
        sigma_grid = [float(s) for s in sigmas.split(",")]
    else:
        c = model.corruption_std if sigma_center is None else sigma_center
        sigma_grid = np.linspace(c * (1 - rel_error), c * (1 + rel_error), num_sigmas).tolist()

    meta = {
        "run_name": run_name,
        "ckpt_path": str(ckpt_path),
        "ema_decay": ema_decay,
        "num_images": num_images,
        "seed": seed,
        "image_shape": list(model.image_shape),
        "sample_method": model.sample_method,
        "sample_t_cutoff": model.sample_t_cutoff,
        # Step-grid settings only matter for fixed-step solvers, tolerances only
        # for dopri5; null the irrelevant ones so they don't invalidate the cache.
        "sample_n_steps": model.sample_n_steps if model.sample_method != "dopri5" else None,
        "sample_time_rho": model.sample_time_rho if model.sample_method != "dopri5" else None,
        "sample_atol": atol if model.sample_method == "dopri5" else None,
        "sample_rtol": rtol if model.sample_method == "dopri5" else None,
        "sigma_true": model.corruption_std,
    }
    if cache_dir is None:
        cache_dir = (Path("outputs") / "sigma_sensitivity" / run_name
                     / f"{ckpt_path.stem}_{model.sample_method}_tc{model.sample_t_cutoff:g}"
                       f"_seed{seed}_n{num_images}")
    cache_dir = Path(cache_dir)

    if local_rank == 0:
        assert fid.test_stats_exists(dataset_name, mode), (
            f"clean-fid: stats '{dataset_name}' (mode='{mode}') not registered."
        )

    devices_arg = int(devices) if devices != "auto" else "auto"
    fabric = L.Fabric(accelerator="auto", devices=devices_arg)
    fabric.launch(
        _worker, model, meta=meta, cache_dir=cache_dir, sigmas=sigma_grid, batch_size=batch_size,
        verify_tol=verify_tol, force_regenerate=force_regenerate, dataset_name=dataset_name,
        dataset_res=dataset_res, mode=mode, chunk=png_chunk, fid_num_workers=fid_num_workers,
        run_name=run_name,
    )


if __name__ == "__main__":
    main()
