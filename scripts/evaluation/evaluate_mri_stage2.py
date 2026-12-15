"""Aggregate stage-2 MRI metrics over the held-out validation volumes.

Run from the repository root on a GPU node, e.g.

    python scripts/evaluation/evaluate_mri_stage2.py logs/<run>/last.ckpt --weights ema

The model is built from `src/config/mri/stage2.py` (set `_PRIMARY_RUN_NAME` first), so the
datamodule, split manifest and covariance cache match training. Validation masks are
deterministic, so every acceleration of every validation slice is evaluated once.

There is no clean ground truth: the fully sampled Y1 contains acquisition noise. Errors against Y1
are measured for the zero-filled input, the stage-1 endpoint and the stage-2 clean endpoint.

* `fastmri_protocol`: NMSE, PSNR and SSIM computed exactly as in fastMRI's `evaluate.py` (per volume,
  raw units, data range = the volume's target maximum), averaged over volumes.
* `*_vs_y1`: per-slice error (complex/magnitude NMSE, RMSE, PSNR) of each estimate against noisy Y1.
  The stage-1 endpoint is a *sample* of the noisy distribution, so its expected error against an
  independent noisy target contains an extra noise draw; a clean estimate does not. A lower stage-2
  error than stage 1 therefore means stage 2 is not reconstructing noise. The stage-1/stage-2 pair
  shares one trajectory, so `paired_magnitude_nmse` compares them slice by slice (win rate, mean
  difference, volume-level bootstrap interval).
* `--num-average K` (K > 1) adds two estimates built from K independent draws per slice: `stage2_avg`,
  the mean of the K clean endpoints, and `stage1_avg`, the mean of the K noisy endpoints. The mean of
  stage-1 samples also averages away part of the noise, so it is the fair baseline for `stage2_avg`.
  Draw 0 is the single sample used for `stage1`/`stage2`. Cost grows K-fold.
* `heldout_*`: noise-corrected NMSE on the k-space columns the model never saw. The noise of Y1
  there is independent of the estimate, so subtracting the known noise power gives an unbiased
  estimate of the error against the *clean* image (stage-2) and, as a no-denoising reference, of
  the noisy endpoint. Pooled over slices, with a volume-level bootstrap interval.
* `residual_over_sigma`: RMS of (Y1 - clean endpoint) per real channel divided by the slice's
  oracle sigma, a sanity check on the size of the removed component.
"""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import fiddle as fdl
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.callbacks.mri_montage import _errors
from src.config.mri.stage2 import build_config
from src.utils.checkpoint import run_dir_of
from src.datasets.mri_dataset import complex_center_crop, ifft2c
from src.utils.mri_metrics import (
    corrected_nmse, fastmri_slice_terms, fastmri_volume_metrics, heldout_kspace_sums,
)

try:
    import skimage  # noqa: F401  # not a project dependency; checked now so a run cannot fail at its end
except ImportError as error:
    raise SystemExit("evaluate_mri_stage2.py needs scikit-image: pip install scikit-image") from error

KEYS = ("complex_nmse", "magnitude_nmse", "magnitude_rmse", "magnitude_psnr_db")


ESTIMATES = ("zf", "stage1", "stage2", "stage1_avg", "stage2_avg")  # the *_avg ones need --num-average
DRAW_SEED_STRIDE = 100_003  # seed offset between the draws of one batch


def volume_maxima(dataset):
    """Maximum magnitude of each full validation volume's target (raw units, all slices).

    fastMRI uses this as the SSIM/PSNR data range, so it is computed over every slice of the volume
    even when `--stride` evaluates only some of them.
    """
    maxima = {}
    for volume in dataset.volumes:
        with h5py.File(dataset.root / volume["filename"], "r") as handle:
            peak = 0.0
            for index in range(volume["num_slices"]):
                raw = torch.from_numpy(np.asarray(handle["kspace"][index], dtype=np.complex64))
                peak = max(peak, float(complex_center_crop(ifft2c(raw), dataset.crop_size).abs().max()))
        maxima[volume["filename"]] = peak
    return maxima


def present(row):
    """Estimates that have fastMRI terms in this per-slice row."""
    return [name for name in ESTIMATES if f"{name}_fastmri_ssim" in row]


def raw_magnitude(image, scale):
    """float32 magnitude of a normalized [2,H,W] image in the raw units of the fastMRI target."""
    return (torch.linalg.vector_norm(image.double(), dim=0) * scale).float().numpy()


def volume_scores(rows, maxima):
    """fastMRI MSE/NMSE/PSNR/SSIM of every (file, acceleration) volume and estimate.

    One volume is one (file, acceleration) pair: fastMRI scores each set of reconstructions
    separately. With `--stride`, the volume terms use only the evaluated slices.
    """
    volumes = defaultdict(list)
    for row in rows:
        volumes[(row["filename"], row["acceleration"])].append(row)
    scores = {}
    for (filename, acceleration), group in volumes.items():
        scores[(filename, acceleration)] = {}
        for name in present(group[0]):
            terms = [{"ssim": r[f"{name}_fastmri_ssim"], "sq_error": r[f"sum_{name}_fm_sq_error"],
                      "sq_target": r["sum_fm_sq_target"], "pixels": r["sum_fm_pixels"]} for r in group]
            scores[(filename, acceleration)][name] = fastmri_volume_metrics(terms, maxima[filename])
    return scores


def fastmri_protocol(scores):
    """Mean and std (ddof=1, as `runstats`) over volumes of the fastMRI metrics."""
    result = {"num_volumes": len(scores)}
    for name in next(iter(scores.values())):
        result[name] = {}
        for metric in ("MSE", "NMSE", "PSNR", "SSIM"):
            values = np.array([volume[name][metric] for volume in scores.values()])
            result[name][metric] = {"mean": float(values.mean()),
                                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0}
    return result


def paired_fastmri(scores, metric="SSIM", draws=1000, seed=0, suffix=""):
    """Stage 2 minus stage 1 fastMRI `metric` per volume (positive: stage 2 higher).

    `suffix="_avg"` compares the averaged estimates instead.

    The interval resamples files (both accelerations of a file move together) since slices and
    accelerations of one acquisition are correlated. Use for higher-is-better metrics (SSIM, PSNR).
    """
    files = defaultdict(list)
    for (filename, _), volume in scores.items():
        files[filename].append(volume["stage2" + suffix][metric] - volume["stage1" + suffix][metric])
    sums = np.array([sum(v) for v in files.values()])
    counts = np.array([len(v) for v in files.values()])
    picks = np.random.default_rng(seed).integers(len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    differences = np.concatenate([v for v in files.values()])
    return {"metric": metric, "mean_difference": float(differences.mean()),
            "ci95_file_bootstrap": [float(np.quantile(means, .025)), float(np.quantile(means, .975))],
            "stage2_higher_fraction": float((differences > 0).mean())}


def acquisitions(dataset):
    """HDF5 `acquisition` attribute (PD / PD-FS) per validation volume."""
    names = []
    for volume in dataset.volumes:
        with h5py.File(dataset.root / volume["filename"], "r") as handle:
            name = handle.attrs.get("acquisition", "")
        names.append(name.decode() if isinstance(name, bytes) else str(name))
    labels = {"CORPD_FBK": "PD", "CORPDFS_FBK": "PD-FS"}
    return {volume["filename"]: labels.get(name, name or "unknown")
            for volume, name in zip(dataset.volumes, names)}


def pooled_nmse(rows, name, noise_multiple):
    """Ratio of sums over slices of the noise-corrected held-out NMSE of estimate `name`."""
    error = sum(row[f"sum_{name}_error"] for row in rows)
    return corrected_nmse(error, sum(row["sum_noise"] for row in rows),
                          sum(row["sum_signal"] for row in rows), noise_multiple)


def bootstrap_interval(rows, name, noise_multiple, draws=1000, seed=0):
    """95% interval of the pooled NMSE from resampling whole volumes (slices are correlated)."""
    volumes = defaultdict(list)
    for row in rows:
        volumes[row["filename"]].append(row)
    columns = np.array([[sum(r[key] for r in group) for key in
                         (f"sum_{name}_error", "sum_noise", "sum_signal")] for group in volumes.values()])
    generator = np.random.default_rng(seed)
    picks = generator.integers(len(columns), size=(draws, len(columns)))
    totals = columns[picks].sum(axis=1)
    values = (totals[:, 0] - noise_multiple * totals[:, 1]) / (totals[:, 2] - totals[:, 1])
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def paired_nmse(rows, draws=1000, seed=0):
    """Stage 1 minus stage 2 magnitude NMSE vs Y1 per slice: positive means stage 2 is lower.

    The interval resamples whole volumes (slices of a volume are correlated).
    """
    volumes = defaultdict(list)
    for row in rows:
        volumes[row["filename"]].append(
            row["stage1_magnitude_nmse_vs_y1"] - row["stage2_magnitude_nmse_vs_y1"])
    sums = np.array([sum(v) for v in volumes.values()])
    counts = np.array([len(v) for v in volumes.values()])
    picks = np.random.default_rng(seed).integers(len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    differences = np.concatenate([v for v in volumes.values()])
    return {"mean_difference": float(differences.mean()),
            "ci95_volume_bootstrap": [float(np.quantile(means, .025)), float(np.quantile(means, .975))],
            "stage2_lower_fraction": float((differences > 0).mean())}


def summarize(rows, maxima):
    """Mean / std / median / count of every numeric field, plus the mean of ratios over slices."""
    summary = {"count": len(rows)}
    for field in rows[0]:
        if field in ("filename", "slice_index", "acceleration", "acquisition") or field.startswith("sum_"):
            continue
        values = np.array([row[field] for row in rows if row[field] is not None], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size:
            summary[field] = {"mean": float(values.mean()), "std": float(values.std()),
                              "median": float(np.median(values))}
    scores = volume_scores(rows, maxima)
    summary["fastmri_protocol"] = fastmri_protocol(scores)
    summary["paired_fastmri_ssim"] = paired_fastmri(scores, "SSIM")
    if "stage2_avg_fastmri_ssim" in rows[0]:
        summary["paired_fastmri_ssim_avg"] = paired_fastmri(scores, "SSIM", suffix="_avg")
    summary["paired_magnitude_nmse"] = paired_nmse(rows)
    summary["heldout_nmse_pooled"] = {
        name: {"value": float(pooled_nmse(rows, name, multiple)),
               "ci95_volume_bootstrap": bootstrap_interval(rows, name, multiple)}
        for name, multiple in (("stage2", 1.0), ("stage1", 2.0), ("stage2_avg", 1.0))
        if f"sum_{name}_error" in rows[0]}
    return summary


def main(argv=None):
    """Run the evaluation; return the path of the written summary JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--weights", choices=("current", "ema"), default="ema")
    parser.add_argument("--solver", choices=("euler", "heun", "dopri5"),
                        help="Default: the config's sample_method")
    parser.add_argument("--tol", type=float, help="dopri5 atol = rtol (default: the config's)")
    parser.add_argument("--num-steps", type=int, default=50, help="Euler/Heun grid size (unused by dopri5)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--stride", type=int, default=1,
                        help="Evaluate every n-th validation slice, at all accelerations (1 = all; e.g. 10 for a quick check)")
    parser.add_argument("--num-average", type=int, default=1,
                        help="Draws per slice to average into stage1_avg / stage2_avg (1 = off; cost grows K-fold)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Default: <run dir>/eval")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.num_steps < 2 or args.batch_size < 1 or args.stride < 1 or args.num_average < 1:
        parser.error("Require num-steps >= 2 and positive batch size, stride and num-average")

    built = fdl.build(build_config())
    model, datamodule = built.model, built.data_module
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.on_load_checkpoint(checkpoint)
    step = int(checkpoint["global_step"])
    del checkpoint
    model.to(args.device).eval()
    args.solver = model.sample_method if args.solver is None else args.solver
    if args.solver == "dopri5" and args.tol is None:
        args.tol = model.sample_atol
    model._aux_ema_weights = model._ema_to_device(model._aux_ema_weights, model.device)
    if args.weights == "ema" and not model._aux_ema_weights:
        parser.error("Checkpoint has no auxiliary EMA weights; use --weights current")

    datamodule.setup("fit")
    dataset = datamodule.val_dataset
    labels = acquisitions(dataset)
    maxima = volume_maxima(dataset)
    # The validation dataset interleaves accelerations (index = slice * A + factor), so stride over
    # slices and keep every acceleration of a selected slice.
    factors = len(dataset.accelerations)
    subset = Subset(dataset, [slice_index * factors + factor
                              for slice_index in range(0, len(dataset) // factors, args.stride)
                              for factor in range(factors)])
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers)
    print(f"{len(subset)} validation examples from {len(dataset.volumes)} volumes; "
          f"step {step}, {args.weights} weights", flush=True)

    # Sampler cost: primary velocity-network calls (NFE) and CUDA-synchronised wall clock per draw.
    nfe = [0]
    hook = model.model.register_forward_hook(lambda *_: nfe.__setitem__(0, nfe[0] + 1))
    draw_nfe, draw_seconds = [], []
    synchronize = torch.cuda.synchronize if model.device.type == "cuda" else (lambda: None)

    rows = []
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            condition = batch["condition"].to(model.device)
            for draw in range(args.num_average):
                nfe[0] = 0
                synchronize()
                started = time.perf_counter()
                components = model.generate_components(
                    condition=condition, n_steps=args.num_steps, solver=args.solver,
                    atol=args.tol, rtol=args.tol,
                    seed=args.seed + index + draw * DRAW_SEED_STRIDE, use_ema=args.weights == "ema")
                synchronize()
                draw_seconds.append((time.perf_counter() - started) / len(condition))
                draw_nfe.append(nfe[0])
                noisy_draw = components["noisy_endpoint"].float().cpu()
                clean_draw = components["clean_endpoint"].float().cpu()
                if draw == 0:  # the single sample reported as stage1 / stage2
                    noisy_endpoint, clean_endpoint = noisy_draw, clean_draw
                    noisy_total, clean_total = noisy_draw.clone(), clean_draw.clone()
                else:
                    noisy_total += noisy_draw
                    clean_total += clean_draw
            estimates = {"zf": batch["condition"], "stage1": noisy_endpoint, "stage2": clean_endpoint}
            if args.num_average > 1:
                estimates["stage1_avg"] = noisy_total / args.num_average
                estimates["stage2_avg"] = clean_total / args.num_average
            inputs = (batch["noisy"], batch["mask"], batch["corruption_params"]["raw_spectral_power"],
                         batch["corruption_params"]["scale"])
            sums_clean = heldout_kspace_sums(inputs[0], clean_endpoint, *inputs[1:])
            sums_noisy = heldout_kspace_sums(inputs[0], noisy_endpoint, *inputs[1:])
            sums_noise = {"noise": sums_clean["noise"], "signal": sums_clean["signal"],
                          "count": sums_clean["count"],
                          "stage2_error": sums_clean["error"], "stage1_error": sums_noisy["error"]}
            if args.num_average > 1:  # a clean estimate built from the sampled columns only: multiple 1
                sums_noise["stage2_avg_error"] = heldout_kspace_sums(
                    inputs[0], estimates["stage2_avg"], *inputs[1:])["error"]
            for row in range(len(batch["noisy"])):
                target = batch["noisy"][row]
                scale = float(batch["corruption_params"]["scale"][row])
                sigma = float(batch["sigma"][row])
                residual_rms = float((target - clean_endpoint[row]).square().mean().sqrt())
                record = {
                    **{f"sum_{key}": float(value[row]) for key, value in sums_noise.items()},
                    "filename": batch["filename"][row],
                    "slice_index": int(batch["slice_index"][row]),
                    "acceleration": int(batch["acceleration"][row]),
                    "acquisition": labels[batch["filename"][row]],
                    "sigma": sigma,
                    "residual_over_sigma": residual_rms / sigma if sigma > 0 else None,
                    "heldout_stage2_nmse": float(corrected_nmse(
                        sums_clean["error"][row], sums_clean["noise"][row], sums_clean["signal"][row])),
                    "heldout_stage1_nmse": float(corrected_nmse(
                        sums_noisy["error"][row], sums_clean["noise"][row], sums_clean["signal"][row], 2.0)),
                    "correction_rms": float((clean_endpoint[row] - noisy_endpoint[row]).square().mean().sqrt()),
                }
                for name, images in estimates.items():
                    image = images[row]
                    for key, value in _errors(image, target).items():
                        record[f"{name}_{key}_vs_y1"] = value
                    terms = fastmri_slice_terms(
                        raw_magnitude(target, scale), raw_magnitude(image, scale), maxima[record["filename"]])
                    record[f"{name}_fastmri_ssim"] = terms["ssim"]
                    record[f"sum_{name}_fm_sq_error"] = terms["sq_error"]
                    record["sum_fm_sq_target"], record["sum_fm_pixels"] = terms["sq_target"], terms["pixels"]
                rows.append(record)
            if (index + 1) % 20 == 0:
                print(f"{len(rows)}/{len(subset)}", flush=True)
    hook.remove()
    if not all(math.isfinite(row["correction_rms"]) for row in rows):
        raise RuntimeError("Nonfinite endpoint encountered")

    groups = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[f"{row['acceleration']}x"].append(row)
        groups[row["acquisition"]].append(row)
        groups[f"{row['acquisition']} {row['acceleration']}x"].append(row)
    report = {
        "checkpoint": str(args.checkpoint), "step": step, "weights": args.weights,
        "solver": args.solver, "tol": args.tol, "num_steps": args.num_steps, "seed": args.seed, "stride": args.stride, "num_average": args.num_average,
        "sampler_cost": {"nfe_mean": float(np.mean(draw_nfe)), "nfe_min": int(min(draw_nfe)),
                         "nfe_max": int(max(draw_nfe)), "seconds_per_slice": float(np.mean(draw_seconds)),
                         "batch_size": args.batch_size, "device": str(model.device),
                         "note": "per draw; NFE counts primary-network calls, the aux net runs once"},
        "reference": "fully sampled noisy Y1; no clean ground truth is available",
        "num_volumes": len({row["filename"] for row in rows}),
        "groups": {name: summarize(group, maxima) for name, group in sorted(groups.items())},
    }
    output_dir = args.output_dir or run_dir_of(args.checkpoint) / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    solver_tag = f"dopri5tol{args.tol:.0e}" if args.solver == "dopri5" else f"{args.solver}{args.num_steps}"
    stem = f"stage2_{args.weights}_step{step:08d}_{solver_tag}_stride{args.stride}" + (f"_avg{args.num_average}" if args.num_average > 1 else "")
    (output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (output_dir / f"{stem}_per_slice.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")

    print(f"\n{'group':<12}{'n':>6}  {'NMSE zf':>9}{'NMSE s1':>9}{'NMSE s2':>9}{'PSNR s2':>9}{'res/sigma':>11}")
    for name, group in report["groups"].items():
        print(f"{name:<12}{group['count']:>6}  "
              f"{group['zf_magnitude_nmse_vs_y1']['mean']:>9.4f}{group['stage1_magnitude_nmse_vs_y1']['mean']:>9.4f}"
              f"{group['stage2_magnitude_nmse_vs_y1']['mean']:>9.4f}"
              f"{group['stage2_magnitude_psnr_db_vs_y1']['mean']:>9.2f}"
              f"{group['residual_over_sigma']['mean']:>11.3f}")
    print(f"\n{'group':<12}{'s1 - s2 NMSE vs Y1 [95% CI]':>38}{'s2 lower':>10}"
          f"{'heldout NMSE s2 [95% CI]':>34}{'s1 (no denoise)':>18}")
    for name, group in report["groups"].items():
        paired, pooled = group["paired_magnitude_nmse"], group["heldout_nmse_pooled"]
        low, high = paired["ci95_volume_bootstrap"]
        h_low, h_high = pooled["stage2"]["ci95_volume_bootstrap"]
        print(f"{name:<12}{paired['mean_difference']:>13.4f} [{low:.4f}, {high:.4f}]"
              f"{paired['stage2_lower_fraction']:>10.0%}"
              f"{pooled['stage2']['value']:>12.4f} [{h_low:.4f}, {h_high:.4f}]"
              f"{pooled['stage1']['value']:>14.4f}")
    print("\nfastMRI protocol (per volume, mean over volumes; target = noisy Y1)")
    shown = present(rows[0])
    print(f"{'group':<12}{'vols':>5}  " + "".join(f"{metric + ' ' + name:>17}" for metric in ("NMSE", "PSNR", "SSIM")
                                                  for name in shown))
    for name, group in report["groups"].items():
        protocol = group["fastmri_protocol"]
        print(f"{name:<12}{protocol['num_volumes']:>5}  " + "".join(
            f"{protocol[estimate][metric]['mean']:>17.4f}" for metric in ("NMSE", "PSNR", "SSIM")
            for estimate in shown))
    print("\nPaired SSIM per volume (stage 2 - stage 1; positive = stage 2 higher; file bootstrap)")
    print(f"{'group':<12}{'mean diff [95% CI]':>34}{'s2 higher':>11}")
    for name, group in report["groups"].items():
        paired = group["paired_fastmri_ssim"]
        low, high = paired["ci95_file_bootstrap"]
        print(f"{name:<12}{paired['mean_difference']:>12.4f} [{low:.4f}, {high:.4f}]"
              f"{paired['stage2_higher_fraction']:>11.0%}")
    if args.num_average > 1:
        print(f"\nPaired SSIM of the K={args.num_average} averages (stage2_avg - stage1_avg)")
        print(f"{'group':<12}{'mean diff [95% CI]':>34}{'s2 higher':>11}")
        for name, group in report["groups"].items():
            paired = group["paired_fastmri_ssim_avg"]
            low, high = paired["ci95_file_bootstrap"]
            print(f"{name:<12}{paired['mean_difference']:>12.4f} [{low:.4f}, {high:.4f}]"
                  f"{paired['stage2_higher_fraction']:>11.0%}")
    cost = report["sampler_cost"]
    print(f"\nSampler {solver_tag}: NFE {cost['nfe_mean']:.1f} per draw, {cost['seconds_per_slice']:.3f} s per slice")
    print(f"\nWrote {output_dir / stem}.json (+ _per_slice.jsonl)")
    return output_dir / f"{stem}.json"


if __name__ == "__main__":
    main()
