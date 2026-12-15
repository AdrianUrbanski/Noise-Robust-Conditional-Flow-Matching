"""Search for the FID-best AWGN readout noise level sigma' at each sampling cutoff.

The bridge ODE depends on neither sigma' nor the cutoff, so each (run, seed)
needs a single generation pass: one dopri5 solve through all cutoffs, caching
base and s at each of them. dopri5 picks its steps independently of the output
times (it steps past them and interpolates, including the final one), so the
state at each cutoff is the one a separate solve to that cutoff returns. The
first batch on each rank is checked, at every cutoff, against the unmodified
``model.generate`` at the true sigma. Every sigma' is then scored from the
cache, since x1 = base + t·sigma'²·s.

1. Selection seed: coarse grid sigma × COARSE_RATIOS plus sigma and
   sigma_eff(t) = sqrt(sigma² + ((1−t)/t)²). While the best value is at an edge,
   extend by 0.2·sigma; then add best ± {0.025, 0.0125}·sigma until the best
   value stops moving.
2. Reporting seeds (optional): score only sigma, the selected sigma' and
   sigma_eff. sigma' is never reselected on these seeds.

All scored points are appended to ``<cache_dir>/fid_<mode>.tsv``, so a rerun
resumes where it stopped and generates only if points are missing. base.npy and
score.npy are deleted once a cache has all its points, and only for caches this
script created (marked by OWNER_FILE). A pass holds the arrays of all its
cutoffs at once; each cutoff's arrays are deleted as soon as it is scored.

Usage:
    torchrun --standalone --nproc_per_node=4 scripts/sweeps/sigma_prime_sweep.py \\
        <run_name> cifar10 --sigma 0.05 --dataset_res 32 \\
        --t_cutoffs 0.95,0.98,0.995 --devices 4
"""

import csv
import json
import math
import os
import time
from pathlib import Path

import click
import fiddle as fdl
import lightning as L
import numpy as np
import torch
import torch.distributed as dist
from cleanfid import fid
import torchdiffeq
from tqdm import tqdm

import sigma_sensitivity_fid as base_sweep
from src.models.analytic_correction_cfm import AnalyticCorrectionCFMModel
from src.utils.config import get_run_config, parse_fiddle_config

COARSE_RATIOS = (0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6)
EXTEND_STEP = 0.2                    # in units of sigma
REFINE_OFFSETS = (0.025, 0.0125)     # in units of sigma
MAX_RATIO = 5.0                      # safety stop for the upward extension
MAX_ADAPTIVE_ROUNDS = 40
SAME_TOL = 1e-6                      # sigma' closer than SAME_TOL·sigma are one point
OWNER_FILE = "sigma_prime_sweep.owner"
CACHE_ARRAYS = ("base.npy", "score.npy")


def sigma_eff(sigma: float, t: float) -> float:
    return math.sqrt(sigma ** 2 + ((1.0 - t) / t) ** 2)


def lookup(results: dict[float, float], x: float, sigma: float) -> float | None:
    """The scored sigma' equal to x within tolerance, if any."""
    for key in results:
        if abs(key - x) <= SAME_TOL * sigma:
            return key
    return None


def _missing(candidates, results: dict[float, float], sigma: float) -> list[float]:
    out: dict[float, float] = {}
    for x in candidates:
        if x > SAME_TOL * sigma and lookup(results, x, sigma) is None \
                and lookup(out, x, sigma) is None:
            out[x] = 0.0
    return list(out)


def initial_points(sigma: float, t: float) -> list[float]:
    # sigma and sigma_eff come first so that deduplication keeps their exact values.
    return [sigma, sigma_eff(sigma, t), *(sigma * r for r in COARSE_RATIOS)]


def best_sigma(results: dict[float, float]) -> float:
    return min(results, key=results.__getitem__)


def next_points(results: dict[float, float], sigma: float, t: float) -> list[float]:
    """sigma' values the selection search still needs; empty once it has converged."""
    todo = _missing(initial_points(sigma, t), results, sigma)
    if todo:
        return todo

    best = best_sigma(results)
    if best == max(results) and best < MAX_RATIO * sigma:
        return [best + EXTEND_STEP * sigma]
    if best == min(results):
        # Stays strictly positive; if no positive step is left, best remains at the edge.
        todo = _missing([best - EXTEND_STEP * sigma], results, sigma)
        if todo:
            return todo

    neighbours = [best + sign * off * sigma for off in REFINE_OFFSETS for sign in (-1, 1)]
    return _missing(neighbours, results, sigma)


def read_results(cache_dir: Path, mode: str) -> dict[float, float]:
    tsv = cache_dir / f"fid_{mode}.tsv"
    if not tsv.exists():
        return {}
    with open(tsv) as f:
        return {float(r["sigma"]): float(r["fid"]) for r in csv.DictReader(f, delimiter="\t")}


def log_timing(fabric, run_dir: Path, **record):
    if fabric.is_global_zero:
        with open(run_dir / "timing.jsonl", "a") as f:
            f.write(json.dumps({**record, "world_size": fabric.world_size}) + "\n")


def sample_cutoffs(model, batch_size: int, cutoffs: list[float]):
    """[(base, s, t_readout)] per cutoff from one dopri5 solve.

    Mirrors ``AnalyticCorrectionCFMModel._sample_dopri5`` with more output times;
    ``cutoffs`` must be increasing and below 0.9999.
    """
    with torch.no_grad(), model._use_ema_weights():
        y0 = torch.randn(batch_size, *model.image_shape, device=model.device)

        def vf(t_scalar, y_t):
            return model._predict_velocity(y_t, t_scalar.reshape(1).expand(batch_size))

        t_span = torch.tensor([0.0, *cutoffs], device=model.device)
        states = torchdiffeq.odeint(vf, y0, t_span, method="dopri5",
                                    atol=model.sample_atol, rtol=model.sample_rtol)[1:]
        out = []
        for y, t_cut in zip(states, cutoffs):
            t = torch.full((batch_size,), t_cut, device=y.device)
            v = model._predict_velocity(y, t)
            s = model._score_anchor(y, t, v)
            base = y + (1.0 - t.view(-1, 1, 1, 1)) * v
            out.append((base, s, float(t[0])))
    return out


class SampledStates:
    """Default state source: states of the sampled dopri5 trajectory.

    A state source supplies ``[(base, s, t_readout)]`` (one entry per cutoff) for
    output indices ``lo:hi`` of a pass seeded with ``seed``, and checks its first
    batch against the unmodified model code.
    """

    def states(self, model, lo: int, hi: int, cutoffs: list[float], seed: int):
        base_sweep._seed_all(seed + lo, model.device)
        return sample_cutoffs(model, hi - lo, cutoffs)

    def check(self, model, samples, lo: int, hi: int, cutoffs: list[float], seed: int,
              verify_tol: float, rank: int):
        # Compare with the unmodified sampler at the true sigma: checks both
        # the shared trajectory and the base/score decomposition.
        sigma_true = model.corruption_std
        previous_cutoff = model.sample_t_cutoff
        for t_cut, (base, s, t_val) in zip(cutoffs, samples):
            model.sample_t_cutoff = t_cut
            base_sweep._seed_all(seed + lo, model.device)
            ref = model.generate(batch_size=hi - lo)
            err = (ref - (base + t_val * sigma_true ** 2 * s)).abs().max().item()
            print(f"[rank {rank}] t={t_cut:g} check: "
                  f"max|x1_model − (base + tσ²s)| = {err:.3e}")
            if not err <= verify_tol:
                raise RuntimeError(
                    f"Check against model.generate failed on rank {rank} at t={t_cut:g}: "
                    f"max abs error {err:.3e} > {verify_tol:.1e}")
        model.sample_t_cutoff = previous_cutoff


class Cache:
    """One (run, cutoff, seed) cache: filled by generate_pass, deleted when complete."""

    def __init__(self, fabric, model, meta: dict, cache_dir: Path, opts: dict):
        self.fabric, self.model, self.meta, self.dir, self.opts = fabric, model, meta, cache_dir, opts
        self.t_readout = None
        # Batch size and device count change the per-batch seeding, and meta.json is
        # absent during (re)generation, so all settings are pinned separately.
        self.settings = {**meta, "dataset_name": opts["dataset_name"],
                         "dataset_res": opts["dataset_res"], "mode": opts["mode"]}
        settings_path = cache_dir / "settings.json"
        if settings_path.exists():
            stored = json.loads(settings_path.read_text())
            diff = [k for k, v in self.settings.items() if stored.get(k) != v]
            if diff:
                raise RuntimeError(f"{settings_path} was written with different settings: {diff}")
        meta_path = cache_dir / "meta.json"
        if meta_path.exists():
            stored = json.loads(meta_path.read_text())
            if stored.get("complete"):
                self.t_readout = stored["t_readout"]

    def arrays_ready(self) -> bool:
        return (base_sweep._cache_is_valid(self.dir, self.meta)
                and all((self.dir / n).exists() for n in CACHE_ARRAYS))

    def claim(self):
        """Mark the directory as ours before arrays are (re)written into it."""
        owned = (self.dir / OWNER_FILE).exists()
        self.fabric.barrier()
        if not owned and any((self.dir / n).exists() for n in CACHE_ARRAYS):
            raise RuntimeError(f"{self.dir} holds arrays this script did not create; "
                               "not overwriting them. Use another --out_root.")
        if self.fabric.is_global_zero:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / OWNER_FILE).touch()
            (self.dir / "settings.json").write_text(json.dumps(self.settings, indent=2))
            (self.dir / "meta.json").unlink(missing_ok=True)
        self.fabric.barrier()

    def score(self, sigmas: list[float]) -> dict[float, float]:
        """Score sigmas one device-wide chunk at a time, saving after each chunk."""
        if not self.arrays_ready():
            raise RuntimeError(f"No cached arrays to score in {self.dir}")
        step = self.fabric.world_size
        for lo in range(0, len(sigmas), step):
            chunk = sigmas[lo:lo + step]
            start = time.time()
            results = base_sweep.score_sigmas(
                self.fabric, self.dir, chunk, self.t_readout, self.opts["dataset_name"],
                self.opts["dataset_res"], self.opts["mode"], self.opts["png_chunk"],
                self.opts["fid_num_workers"],
            )
            if self.fabric.is_global_zero:
                base_sweep.save_results(self.dir, results, self.meta["sigma_true"],
                                        self.opts["mode"], self.meta["run_name"])
            log_timing(self.fabric, self.dir.parent, stage="score", seconds=time.time() - start,
                       n_points=len(chunk), t_cutoff=self.meta["sample_t_cutoff"],
                       seed=self.meta["seed"])
            self.fabric.barrier()
        return self.results()

    def results(self) -> dict[float, float]:
        self.fabric.barrier()
        return read_results(self.dir, self.opts["mode"])

    def delete_arrays(self):
        if self.fabric.is_global_zero and (self.dir / OWNER_FILE).exists():
            for name in CACHE_ARRAYS:
                path = self.dir / name
                if path.exists():
                    path.unlink()
                    print(f"Deleted {path}")
        self.fabric.barrier()


def generate_pass(fabric: L.Fabric, model, caches: list[Cache], batch_size: int,
                  verify_tol: float, source=None):
    """One generation pass filling every given cache that lacks arrays (all same seed).

    ``source`` supplies the states (default: ``SampledStates``, the sampled trajectory).
    """
    source = SampledStates() if source is None else source
    ready = [c.arrays_ready() for c in caches]
    fabric.barrier()
    caches = sorted((c for c, r in zip(caches, ready) if not r),
                    key=lambda c: c.meta["sample_t_cutoff"])
    if not caches:
        return
    for cache in caches:
        cache.claim()
    cutoffs = [c.meta["sample_t_cutoff"] for c in caches]
    num_images, seed = caches[0].meta["num_images"], caches[0].meta["seed"]
    shape = (num_images, *caches[0].meta["image_shape"])

    if fabric.is_global_zero:
        for cache in caches:
            for name in CACHE_ARRAYS:
                np.lib.format.open_memmap(cache.dir / name, mode="w+", dtype=np.float32,
                                          shape=shape).flush()
    fabric.barrier()
    maps = [[np.load(c.dir / name, mmap_mode="r+") for name in CACHE_ARRAYS] for c in caches]

    rank = fabric.global_rank
    start_idx, n_local = base_sweep._rank_slice(num_images, rank, fabric.world_size)
    t_readouts = None
    start = time.time()
    with torch.random.fork_rng(devices=[fabric.device] if fabric.device.type == "cuda" else []):
        pbar = tqdm(total=n_local, disable=(rank != 0),
                    desc=f"Seed {seed}: generating {len(cutoffs)} cutoffs")
        idx = 0
        while idx < n_local:
            bs = min(batch_size, n_local - idx)
            lo, hi = start_idx + idx, start_idx + idx + bs
            samples = source.states(model, lo, hi, cutoffs, seed)

            if idx == 0:
                source.check(model, samples, lo, hi, cutoffs, seed, verify_tol, rank)
                t_readouts = [t_val for _, _, t_val in samples]

            for (base_mm, score_mm), (base, s, _) in zip(maps, samples):
                base_mm[lo:hi] = base.float().cpu().numpy()
                score_mm[lo:hi] = s.float().cpu().numpy()
            idx += bs
            pbar.update(bs)
        pbar.close()

    for pair in maps:
        for mm in pair:
            mm.flush()
    del maps

    # Ranks with no images (num_images < world_size) contribute None.
    gathered = [None] * fabric.world_size
    if fabric.world_size > 1:
        dist.all_gather_object(gathered, t_readouts)
    else:
        gathered = [t_readouts]
    t_readouts = next(v for v in gathered if v is not None)

    for cache, t_val in zip(caches, t_readouts):
        if cache.t_readout is not None and cache.t_readout != t_val:
            raise RuntimeError(f"Regenerated readout time {t_val} != stored {cache.t_readout}")
        cache.t_readout = t_val
        if fabric.is_global_zero:
            (cache.dir / "meta.json").write_text(
                json.dumps({**cache.meta, "t_readout": t_val, "complete": True}, indent=2))
    log_timing(fabric, caches[0].dir.parent, stage="generate", seconds=time.time() - start,
               seed=seed, cutoffs=cutoffs, num_images=num_images)
    fabric.barrier()


def run_selection(cache: Cache, sigma: float, t: float) -> dict[float, float]:
    results = cache.results()
    for _ in range(MAX_ADAPTIVE_ROUNDS):
        todo = next_points(results, sigma, cache.t_readout)
        if not todo:
            return results
        results = cache.score(todo)
    raise RuntimeError(f"Selection did not converge in {MAX_ADAPTIVE_ROUNDS} rounds: {cache.dir}")


def selection_pending(cache: Cache, sigma: float) -> bool:
    # t_readout is only known once the cache exists; it defines sigma_eff.
    return cache.t_readout is None or bool(next_points(cache.results(), sigma, cache.t_readout))


def _worker(fabric: L.Fabric, model, base_meta: dict, root: Path, cutoffs: list[float],
            sigma: float, selection_seed: int, report_seeds: list[int], keep_cache: bool,
            opts: dict, state_source=None):
    model = model.to(fabric.device)
    model.eval()

    def make_cache(t: float, seed: int) -> Cache:
        meta = {**base_meta, "sample_t_cutoff": t, "seed": seed}
        name = (f"{Path(meta['ckpt_path']).stem}_{meta['sample_method']}"
                f"_tc{t:g}_seed{seed}_n{meta['num_images']}")
        return Cache(fabric, model, meta, root / name, opts)

    def generate(caches: list[Cache]):
        generate_pass(fabric, model, caches, opts["batch_size"], opts["verify_tol"],
                      state_source)

    selections = {t: make_cache(t, selection_seed) for t in cutoffs}
    generate([c for c in selections.values() if selection_pending(c, sigma)])

    wanted = {}
    for t, cache in selections.items():
        results = run_selection(cache, sigma, t)
        best = best_sigma(results)
        s_eff = sigma_eff(sigma, cache.t_readout)
        wanted[t] = [sigma, best, s_eff]
        if not keep_cache:
            cache.delete_arrays()
        if fabric.is_global_zero:
            edge = best in (min(results), max(results))
            print(f"Selection done, t={t:g}: best sigma'={best} ({best / sigma:.4f} sigma), "
                  f"FID={results[best]:.4f}, sigma_eff={s_eff}, at_edge={edge}")
            (cache.dir / "selection.json").write_text(json.dumps({
                "sigma": sigma, "best_sigma": best, "sigma_eff": s_eff,
                "t_readout": cache.t_readout, "best_at_edge": edge, "n_points": len(results),
            }, indent=2))

    for seed in report_seeds:
        caches = {t: make_cache(t, seed) for t in cutoffs}
        todo = {t: _missing(wanted[t], c.results(), sigma) for t, c in caches.items()}
        generate([caches[t] for t in cutoffs if todo[t]])
        for t, cache in caches.items():
            if todo[t]:
                cache.score(todo[t])
                if cache.t_readout != selections[t].t_readout:
                    raise RuntimeError(f"Seed {seed}, t={t:g}: readout time differs from selection")
            scored = cache.results()
            if fabric.is_global_zero:
                print(f"Seed {seed}, t={t:g}: " + ", ".join(
                    f"{label}={scored[lookup(scored, x, sigma)]:.4f}"
                    for label, x in zip(("FID(sigma)", "FID(best)", "FID(sigma_eff)"), wanted[t])))
            if not keep_cache:
                cache.delete_arrays()


def _int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


@click.command()
@click.argument("run_name")
@click.argument("dataset_name")
@click.option("--sigma", required=True, type=float, help="True noise level; must match the run's config.")
@click.option("--dataset_res", required=True, type=int)
@click.option("--t_cutoffs", required=True, help="Comma-separated; all share one generation pass.")
@click.option("--selection_seed", default=150_000, show_default=True)
@click.option("--report_seeds", default="0,50000,100000", show_default=True, help="Comma-separated. Empty: selection only.")
@click.option("--out_root", default="outputs/sigma_prime_sweep", show_default=True, type=click.Path(file_okay=False))
@click.option("--config_file", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--ckpt_path", default=None, type=click.Path(exists=True, dir_okay=False), help="Defaults to logs/<run_name>/last.ckpt.")
@click.option("--devices", default=4, show_default=True)
@click.option("--num_images", default=50_000, show_default=True)
@click.option("--batch_size", default=128, show_default=True)
@click.option("--atol", default=1e-5, show_default=True, type=float)
@click.option("--rtol", default=1e-5, show_default=True, type=float)
@click.option("--mode", default="legacy_tensorflow", show_default=True, type=click.Choice(["clean", "legacy_pytorch", "legacy_tensorflow"]))
@click.option("--verify_tol", default=1e-3, show_default=True, type=float)
@click.option("--png_chunk", default=2048, show_default=True)
@click.option("--fid_num_workers", default=8, show_default=True)
@click.option("--keep_cache", is_flag=True, default=False, help="Do not delete base.npy / score.npy.")
def main(run_name, dataset_name, sigma, dataset_res, t_cutoffs, selection_seed, report_seeds,
         out_root, config_file, ckpt_path, devices, num_images, batch_size, atol, rtol,
         mode, verify_tol, png_chunk, fid_num_workers, keep_cache):
    """Select the best readout sigma' per cutoff for one run and score it on reporting seeds."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    report_seeds = _int_list(report_seeds)
    if any(abs(s - selection_seed) < num_images for s in report_seeds):
        raise click.UsageError("A reporting seed range overlaps the selection seed range.")
    cutoffs = sorted({float(t) for t in t_cutoffs.split(",")})
    if not 0.0 < cutoffs[0] <= cutoffs[-1] < 0.9999:
        raise click.UsageError("All cutoffs must lie in (0, 0.9999).")

    cfg = parse_fiddle_config(config_file) if config_file else get_run_config(run_name)
    model = fdl.build(cfg.model)
    if type(model)._compute_correction is not AnalyticCorrectionCFMModel._compute_correction:
        raise click.UsageError(f"{type(model).__name__} does not use the analytic AWGN correction.")
    if not math.isclose(model.corruption_std, sigma, rel_tol=1e-9):
        raise click.UsageError(f"--sigma {sigma} != config corruption std {model.corruption_std}")

    ckpt = Path(ckpt_path) if ckpt_path else Path("logs") / run_name / "last.ckpt"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model.setup("test")
    if local_rank == 0:
        print(f"Loading checkpoint: {ckpt}")
        assert fid.test_stats_exists(dataset_name, mode), (
            f"clean-fid: stats '{dataset_name}' (mode='{mode}') not registered.")
    base_sweep.load_checkpoint(model, str(ckpt))
    if model._ema_weights is None:
        raise RuntimeError("The checkpoint has no EMA weights.")
    model.sample_method = "dopri5"
    model.sample_atol, model.sample_rtol = atol, rtol

    base_meta = {
        "run_name": run_name,
        "ckpt_path": str(ckpt),
        "ema_decay": None,
        "num_images": num_images,
        "image_shape": list(model.image_shape),
        "sample_method": "dopri5",
        "sample_n_steps": None,
        "sample_time_rho": None,
        "sample_atol": atol,
        "sample_rtol": rtol,
        "sigma_true": model.corruption_std,
        "batch_size": batch_size,
        "devices": devices,
    }
    opts = {"dataset_name": dataset_name, "dataset_res": dataset_res, "mode": mode,
            "batch_size": batch_size, "verify_tol": verify_tol, "png_chunk": png_chunk,
            "fid_num_workers": fid_num_workers}

    fabric = L.Fabric(accelerator="auto", devices=devices)
    fabric.launch(_worker, model, base_meta=base_meta, root=Path(out_root) / run_name,
                  cutoffs=cutoffs, sigma=model.corruption_std, selection_seed=selection_seed,
                  report_seeds=report_seeds, keep_cache=keep_cache, opts=opts)


if __name__ == "__main__":
    main()
