"""Solver / sampling-efficiency / compute-cost ablation for AnalyticCorrectionCFMModel.

One checkpoint, one GPU. Produces, for a trained AWGN run (CIFAR-10 or CelebA-HQ):

  * FID vs NFE for Euler, Heun and adaptive dopri5 (torchdiffeq). Fixed-step
    solvers sweep NFE budgets (Euler: n steps = n NFE; Heun: n steps = 2n NFE);
    dopri5 sweeps tolerances (atol = rtol) and reports the NFE it actually used.
    NFE is *measured* with a forward hook on the velocity network, so it includes
    the final correction evaluation and any wasted evaluation (e.g. Heun's
    second stage on the last interval).
  * Inference cost per configuration: wall-clock per batch / per sample,
    throughput (images/s), measured NFE, GFLOPs per sample, peak GPU memory.
    Only the sampler is timed (CUDA-synchronised); PNG saving and FID are not.
  * Model cost: parameters, GFLOPs per network evaluation, measured fwd+bwd
    training-step time at the config's per-GPU batch size, and the resulting
    estimated training GPU-hours for the config's max_steps.

All configurations reuse the same per-batch seeds, so every row sees the same
initial noise (paired comparison). To compare methods "under comparable
settings" run this once per method (e.g. NR-CFM and each baseline) with the same
--num_images / --batch_size / GPU and different --label; each run writes
``<out_dir>/<label>/results.json`` and the tables are printed in markdown.

Usage:
    python scripts/evaluation/solver_ablation.py <run_name> cifar10 \\
        --config_file src/config/cifar_10/awgn/awgn_0_2.py --dataset_res 32 --label cifar10_awgn_0_2
    python scripts/evaluation/solver_ablation.py <run_name> celeba_hq_64 \\
        --config_file src/config/celeba_hq/awgn/awgn_0_2.py --dataset_res 64 --label celeba_hq_awgn_0_2

Use ``--num_images 5000`` for a quick pass (FID is biased upward at small N, but
the ranking across rows is stable); the paper numbers should use 50000.
"""

import copy
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import click
import fiddle as fdl
import torch
import torch.nn.functional as F
from cleanfid import fid
from tqdm import tqdm
from torch.utils.flop_counter import FlopCounterMode

from scripts.evaluation.compute_fid import (
    _compute_fid_for_dir,
    _save_uint8,
    find_checkpoint,
    load_checkpoint,
)
from src.utils.config import get_run_config, parse_fiddle_config


# Line-buffer so progress is visible live when piped (stdout is a pipe there).
sys.stdout.reconfigure(line_buffering=True)


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x]


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


# --- Cost accounting ---


class NFECounter:
    """Counts forward calls of the velocity network (one call = one NFE)."""

    def __init__(self, net: torch.nn.Module):
        self.n = 0
        self._handle = net.register_forward_pre_hook(self._hook)

    def _hook(self, *_):
        self.n += 1

    def reset(self):
        self.n = 0

    def close(self):
        self._handle.remove()


def forward_gflops(net: torch.nn.Module, image_shape, device) -> float:
    """GFLOPs of one network evaluation on a single image (2 FLOPs per MAC)."""
    x = torch.randn(1, *image_shape, device=device)
    t = torch.full((1,), 0.5, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(x, t)
    return fc.get_total_flops() / 1e9


def _amp_ctx(precision: str, device):
    if precision.startswith("bf16"):
        return torch.autocast(device.type, dtype=torch.bfloat16)
    if precision.startswith("16"):
        return torch.autocast(device.type, dtype=torch.float16)
    return torch.autocast(device.type, enabled=False)


def training_step_time(net, image_shape, batch_size, precision, device, iters=20, warmup=5) -> float:
    """Mean seconds for one fwd+bwd+AdamW step on a synthetic batch (FM MSE).

    Runs on a copy: the optimizer steps would otherwise perturb the loaded weights.
    """
    net = copy.deepcopy(net).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=precision.startswith("16"))
    x1 = torch.randn(batch_size, *image_shape, device=device)

    def step():
        x0 = torch.randn_like(x1)
        t = torch.rand(batch_size, device=device)
        tb = t.view(-1, 1, 1, 1)
        yt = (1 - tb) * x0 + tb * x1
        with _amp_ctx(precision, device):
            out = net(yt, t)
            out = out["velocity"] if isinstance(out, dict) else out
            loss = F.mse_loss(out.float(), x1 - x0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    try:
        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            step()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters
    finally:
        del opt, net
        torch.cuda.empty_cache()


# --- Sampling runs ---


def make_rows(solvers, nfe_budgets, dopri_tols, t_cutoff):
    """Experiment grid for the FID-vs-NFE sweep at a fixed t_cutoff."""
    rows = []
    for s in solvers:
        if s == "dopri5":
            rows += [dict(solver=s, n_steps=None, tol=tol, t_cutoff=t_cutoff) for tol in dopri_tols]
        else:
            per_step = 2 if s == "heun" else 1
            rows += [dict(solver=s, n_steps=max(1, b // per_step), tol=None, t_cutoff=t_cutoff)
                     for b in nfe_budgets]
    return rows


@torch.no_grad()
def run_row(model, counter, row, num_images, batch_size, seed, warmup_batches,
            gen_dir, dataset_name, dataset_res, fid_mode, device, infer_precision):
    model.sample_method = row["solver"]
    model.sample_t_cutoff = row["t_cutoff"]
    if row["solver"] == "dopri5":
        model.sample_atol = model.sample_rtol = row["tol"]
    n_steps = row["n_steps"] or model.sample_n_steps  # unused by dopri5

    def sample(bs, batch_seed):
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed(batch_seed)
        with _amp_ctx(infer_precision, device):
            return model._sample(bs, n_steps)

    # Warm-up (cudnn autotune, allocator); uses a disjoint seed range, not scored.
    for i in range(warmup_batches):
        sample(batch_size, seed - 1 - i)

    torch.cuda.reset_peak_memory_stats(device)
    batch_times, batch_nfes = [], []
    idx = 0
    pbar = tqdm(total=num_images, desc=_label(row) + f" t_cut={row['t_cutoff']:g}", leave=False)
    while idx < num_images:
        bs = min(batch_size, num_images - idx)
        counter.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = sample(bs, seed + idx)
        torch.cuda.synchronize()
        batch_times.append((time.perf_counter() - t0, bs))
        batch_nfes.append(counter.n)
        _save_uint8(out.float(), gen_dir, idx)
        idx += bs
        pbar.update(bs)
    pbar.close()
    print("  sampling done; computing FID...")

    total_s = sum(t for t, _ in batch_times)
    # Per-sample latency from full-size batches only (a ragged last batch would skew it).
    full = [t for t, bs in batch_times if bs == batch_size] or [t for t, _ in batch_times]
    res = dict(
        row,
        nfe=sum(batch_nfes) / len(batch_nfes),
        nfe_min=min(batch_nfes), nfe_max=max(batch_nfes),
        sec_per_batch=sum(full) / len(full),
        ms_per_sample=1000 * sum(full) / len(full) / batch_size,
        throughput_img_s=num_images / total_s,
        peak_mem_gb=torch.cuda.max_memory_allocated(device) / 1e9,
        fid=_compute_fid_for_dir(gen_dir, dataset_name, dataset_res, fid_mode, device),
    )
    for p in Path(gen_dir).glob("*.png"):
        p.unlink()
    return res


# --- Reporting ---


def _label(r):
    if r["solver"] == "dopri5":
        return f"dopri5 (tol={r['tol']:g})"
    return f"{r['solver']} ({r['n_steps']} steps)"


def print_tables(results, model_cost, gflops):
    solver_rows = results

    print("\n### Model cost\n")
    print("| params (M) | GFLOPs / NFE | train step (s) | per-GPU batch | GPUs | steps | est. train GPU-h |")
    print("|---|---|---|---|---|---|---|")
    m = model_cost
    print(f"| {m['params_m']:.1f} | {gflops:.2f} | {m['train_step_s']:.3f} | {m['train_batch_per_gpu']} "
          f"| {m['train_gpus']} | {m['train_steps']:,} | {m['train_gpu_hours']:.0f} |")

    print("\n### Q3/Q4: FID vs NFE and inference cost (t_cutoff = "
          f"{solver_rows[0]['t_cutoff'] if solver_rows else '-'})\n")
    print("| solver | NFE | FID | ms / sample | img / s | s / batch | GFLOPs / sample | peak mem (GB) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in solver_rows:
        print(f"| {_label(r)} | {r['nfe']:.1f} | {r['fid']:.2f} | {r['ms_per_sample']:.2f} "
              f"| {r['throughput_img_s']:.1f} | {r['sec_per_batch']:.3f} | {r['nfe'] * gflops:.0f} "
              f"| {r['peak_mem_gb']:.2f} |")


def plot(results, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for s in dict.fromkeys(r["solver"] for r in results):
        rows = sorted((r for r in results if r["solver"] == s),
                      key=lambda r: r["nfe"])
        axes[0].plot([r["nfe"] for r in rows], [r["fid"] for r in rows], "o-", label=s)
        axes[1].plot([r["ms_per_sample"] for r in rows], [r["fid"] for r in rows], "o-", label=s)
    axes[0].set(xlabel="NFE", ylabel="FID", xscale="log")
    axes[1].set(xlabel="ms / sample", ylabel="FID", xscale="log")
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)


@click.command()
@click.argument("run_name")
@click.argument("dataset_name")
@click.option("--config_file", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Local config .py file. If omitted, uses the config saved in logs/<run_name>/.")
@click.option("--ckpt_path", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Checkpoint. Defaults to the latest in logs/<run_name>/.")
@click.option("--label", default=None, help="Output subdirectory name. Defaults to run_name.")
@click.option("--out_dir", default="results/solver_ablation", show_default=True)
@click.option("--dataset_res", default=32, show_default=True, help="Resolution for clean-fid stats lookup.")
@click.option("--mode", "fid_mode", default="legacy_tensorflow", show_default=True,
              type=click.Choice(["clean", "legacy_pytorch", "legacy_tensorflow"]))
@click.option("--num_images", default=50_000, show_default=True, help="Images per configuration.")
@click.option("--batch_size", default=500, show_default=True, help="Sampling batch size (affects timing).")
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--warmup_batches", default=2, show_default=True)
@click.option("--solvers", default="euler,heun,dopri5", show_default=True)
@click.option("--nfe_budgets", default="10,20,30,50,100,200", show_default=True,
              help="NFE budgets for euler/heun (heun uses budget//2 steps).")
@click.option("--dopri_tols", default="1e-1,1e-2,1e-3,1e-4,1e-5", show_default=True,
              help="dopri5 atol = rtol values.")
@click.option("--t_cutoff", default=None, type=float,
              help="t_cutoff for all rows. Defaults to the config's sample_t_cutoff.")
@click.option("--use_ema/--no_ema", default=True, show_default=True)
@click.option("--ema_decay", default=None, type=float)
@click.option("--inference_precision", default="32-true", show_default=True,
              type=click.Choice(["32-true", "bf16-mixed"]))
@click.option("--train_gpus", default=4, show_default=True, help="GPUs used for training (for GPU-hours).")
@click.option("--train_gpu_hours", default=None, type=float,
              help="Measured training GPU-hours (e.g. from Slurm sacct); overrides the estimate.")
def main(run_name, dataset_name, config_file, ckpt_path, label, out_dir, dataset_res, fid_mode,
         num_images, batch_size, seed, warmup_batches, solvers, nfe_budgets, dopri_tols,
         t_cutoff, use_ema, ema_decay, inference_precision,
         train_gpus, train_gpu_hours):
    """Solver ablation + cost report for a trained AnalyticCorrectionCFMModel run."""
    assert torch.cuda.is_available(), "Timing requires a GPU."
    assert fid.test_stats_exists(dataset_name, fid_mode), (
        f"clean-fid: stats '{dataset_name}' (mode='{fid_mode}') not registered. "
        "Run cleanfid.fid.make_custom_stats() first."
    )
    device = torch.device("cuda")

    cfg = parse_fiddle_config(config_file) if config_file else get_run_config(run_name)
    model = fdl.build(cfg.model)
    if ckpt_path is None:
        ckpt_path = find_checkpoint(Path("logs") / run_name)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint found in logs/{run_name}")
    print(f"Loading checkpoint: {ckpt_path}")
    model.setup("test")
    load_checkpoint(model, str(ckpt_path))
    if not use_ema:
        model._ema_weights = None
    elif ema_decay is not None:
        model.select_ema(ema_decay)
    model.to(device).eval()
    net = model.model
    if t_cutoff is None:
        t_cutoff = model.sample_t_cutoff

    print("Checkpoint loaded; measuring model/training cost...")
    # Model / training cost. Measured before sampling so no EMA swap is active.
    train_precision = str(getattr(cfg.training_cfg.lightning_trainer, "precision", "32-true"))
    train_bs = cfg.data_module.batch_size
    step_s = training_step_time(net, model.image_shape, train_bs, train_precision, device)
    n_steps_train = cfg.training_cfg.lightning_trainer.max_steps
    model_cost = dict(
        params_m=sum(p.numel() for p in net.parameters()) / 1e6,
        train_step_s=step_s, train_batch_per_gpu=train_bs, train_gpus=train_gpus,
        train_precision=train_precision, train_steps=n_steps_train,
        train_gpu_hours=train_gpu_hours if train_gpu_hours is not None
        else n_steps_train * step_s * train_gpus / 3600,
        train_gpu_hours_is_estimate=train_gpu_hours is None,
    )
    gflops = forward_gflops(net, model.image_shape, device)
    print(f"params {model_cost['params_m']:.1f}M, {gflops:.2f} GFLOPs/NFE, train step {step_s:.3f}s")

    grid = make_rows(solvers.split(","), _ints(nfe_budgets), _floats(dopri_tols), t_cutoff)
    print(f"{len(grid)} configurations x {num_images} images, batch {batch_size}, "
          f"ckpt {ckpt_path}, t_cutoff {t_cutoff}")

    counter = NFECounter(net)
    gen_dir = tempfile.mkdtemp()
    results = []
    try:
        # One EMA swap for the whole study (generate() would re-copy the state dict per call).
        with model._use_ema_weights():
            for i, row in enumerate(grid):
                res = run_row(model, counter, row, num_images, batch_size, seed, warmup_batches, gen_dir,
                              dataset_name, dataset_res, fid_mode, device, inference_precision)
                results.append(res)
                print(f"[{i + 1}/{len(grid)}] {_label(res):24s} t_cut={res['t_cutoff']:g} "
                      f"NFE={res['nfe']:.1f} FID={res['fid']:.2f} {res['ms_per_sample']:.2f} ms/sample")
    finally:
        counter.close()
        shutil.rmtree(gen_dir)

    out = Path(out_dir) / (label or run_name)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(
        run_name=run_name, ckpt=str(ckpt_path), gpu=torch.cuda.get_device_name(device),
        num_images=num_images, batch_size=batch_size, seed=seed, inference_precision=inference_precision,
        use_ema=use_ema, gflops_per_nfe=gflops, model_cost=model_cost, results=results,
    )
    (out / "results.json").write_text(json.dumps(payload, indent=2))
    plot(results, out / "fid_vs_nfe.pdf")
    print_tables(results, model_cost, gflops)
    print(f"\nSaved to {out}/ (GPU: {payload['gpu']})")


if __name__ == "__main__":
    main()
