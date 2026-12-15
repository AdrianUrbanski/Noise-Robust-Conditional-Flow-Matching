"""Rank every saved checkpoint of an MRI stage-2 run by the held-out k-space NMSE.

    python scripts/evaluation/mri_stage2_checkpoint_sweep.py logs/<stage2 run>

Selection metric: the noise-corrected NMSE of the stage-2 endpoint on the k-space columns the
model never saw (`heldout_nmse_pooled.stage2` of `evaluate_mri_stage2.py`), pooled over all
validation slices and both accelerations. It is the only available metric that estimates error
against the *clean* image without bias: the noise of Y1 on those columns is independent of the
estimate, so its known power can be subtracted. On the sampled columns the zero-filled condition
contains the same noise draw as Y1, so metrics against the full Y1 (NMSE, PSNR, SSIM) reward a
checkpoint for copying noise. Those are reported for reference, not used for selection.

Cost: the primary network is frozen, so for a fixed seed the Heun bridge to t_cut (and the
primary velocity there) is identical for every stage-2 checkpoint and for current or EMA
auxiliary weights. The bridge is integrated once per validation batch with the seeds of
`evaluate_mri_stage2.py` (batch i -> seed + i), cached on the CPU, and each (checkpoint, weights)
pair then costs one auxiliary-network call per batch. With the same --batch-size, --seed and
--stride, `evaluate_mri_stage2.py --solver heun --num-steps 50` reproduces the winner's samples.

The cache holds about 3.6 MB per validation example (about 7 GB at the default --stride 2 on the
reference split, 14 GB at --stride 1).

Checkpoints: every `*.ckpt` with a `step=` in its name in the run directory and in `milestones/`,
deduplicated by step. `last.ckpt` is skipped (it repeats the newest step); pass explicit
checkpoint files to evaluate a different set. Set `_PRIMARY_RUN_NAME` in src/config/mri/stage2.py
first: the model, data split and covariance cache come from that config.

Outputs, in `<run dir>/eval/` unless --output-dir is given: `checkpoint_sweep_stride<n>.json`
(every configuration, every group, per-volume sums).
"""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import fiddle as fdl
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from evaluate_mri_stage2 import acquisitions  # sibling module; run this file as a script
from src.config.mri.stage2 import build_config
from src.utils.checkpoint import run_dir_of
from src.utils.mri_metrics import heldout_kspace_sums

STEP_PATTERN = re.compile(r"step=(\d+)")
BOOTSTRAP_DRAWS = 1000


def find_checkpoints(paths):
    """{step: path} from run directories (top level and milestones/) and explicit files."""
    found = {}
    for path in paths:
        files = ([path] if path.is_file() else
                 sorted(path.glob("*.ckpt")) + sorted((path / "milestones").glob("*.ckpt")))
        for file in files:
            match = STEP_PATTERN.search(file.name)
            if match is None:
                if path.is_file():
                    raise SystemExit(f"Cannot read a step from {file.name}")
                continue  # last.ckpt
            found.setdefault(int(match.group(1)), file)
    if not found:
        raise SystemExit(f"No step checkpoints found in {[str(p) for p in paths]}")
    return dict(sorted(found.items()))


def load_auxiliary(model, path):
    """Load one checkpoint's auxiliary weights; return (step, current state, EMA state or None)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.on_load_checkpoint(checkpoint)  # checks the noise model and the frozen primary's identity
    prefix = "aux_net."
    current = {key[len(prefix):]: value for key, value in checkpoint["state_dict"].items()
               if key.startswith(prefix)}
    return int(checkpoint["global_step"]), current, checkpoint.get("aux_ema_weights")


def magnitude_nmse(estimate, target):
    """Per-slice magnitude NMSE against the noisy target, as `_errors` in mri_montage.py."""
    estimate_mag = torch.linalg.vector_norm(estimate.double(), dim=1)
    target_mag = torch.linalg.vector_norm(target.double(), dim=1)
    return ((estimate_mag - target_mag).square().sum((1, 2))
            / target_mag.square().sum((1, 2)).clamp_min(1e-30))


def score(item, endpoint, device):
    """Per-slice held-out sums and reference-only metrics of one endpoint for one cached batch."""
    target = item["noisy"].to(device)
    sums = heldout_kspace_sums(target, endpoint, item["mask"], item["raw_power"].to(device),
                               item["scale"].to(device))
    return {"error": sums["error"].cpu().numpy(), "noise": sums["noise"].cpu().numpy(),
            "signal": sums["signal"].cpu().numpy(),
            "magnitude_nmse_vs_y1": magnitude_nmse(endpoint, target).cpu().numpy()}


def group_names(acquisition, acceleration):
    return ("all", f"{acceleration}x", acquisition, f"{acquisition} {acceleration}x")


def volume_sums(cache, results):
    """{group: {filename: [error, noise, signal]}} summed over slices and accelerations."""
    sums = defaultdict(lambda: defaultdict(lambda: np.zeros(3)))
    for item, result in zip(cache, results):
        for row, (filename, acceleration) in enumerate(zip(item["filename"], item["acceleration"])):
            values = np.array([result["error"][row], result["noise"][row], result["signal"][row]])
            for group in group_names(item["acquisition"][row], acceleration):
                sums[group][filename] += values
    return sums


def pooled(columns, noise_multiple):
    """Noise-corrected NMSE from [volumes, (error, noise, signal)] sums (or bootstrap totals)."""
    totals = columns.sum(axis=-2)
    return (totals[..., 0] - noise_multiple * totals[..., 1]) / (totals[..., 2] - totals[..., 1])


def summarize(cache, results, noise_multiple, picks):
    """Pooled held-out NMSE with a volume-bootstrap interval, plus reference metrics, per group."""
    summary = {}
    for group, volumes in sorted(volume_sums(cache, results).items()):
        files = sorted(volumes)
        columns = np.stack([volumes[name] for name in files])
        draws = pooled(columns[picks[group]], noise_multiple)
        summary[group] = {
            "heldout_nmse": float(pooled(columns, noise_multiple)),
            "ci95_volume_bootstrap": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))],
            "volumes": files, "volume_sums": columns.tolist(),
        }
    nmse = np.concatenate([result["magnitude_nmse_vs_y1"] for result in results])
    summary["all"]["magnitude_nmse_vs_y1_mean"] = float(nmse.mean())
    return summary


def paired_difference(summary, best, picks):
    """Held-out NMSE minus the best configuration's, per group, with a paired volume bootstrap.

    Both use the same validation slices and bridge samples, and the noise and signal sums depend
    only on Y1, so the difference resamples whole volumes with identical draws.
    """
    differences = {}
    for group, values in summary.items():
        mine, theirs = np.array(values["volume_sums"]), np.array(best[group]["volume_sums"])
        delta = (mine[:, 0] - theirs[:, 0])[picks[group]].sum(axis=1)
        denominator = (mine[:, 2] - mine[:, 1])[picks[group]].sum(axis=1)
        draws = delta / denominator
        differences[group] = {
            "difference": values["heldout_nmse"] - best[group]["heldout_nmse"],
            "ci95_volume_bootstrap": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))],
        }
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("paths", type=Path, nargs="+", help="Stage-2 run directory and/or checkpoint files")
    parser.add_argument("--weights", choices=("both", "current", "ema"), default="both")
    parser.add_argument("--num-steps", type=int, default=50, help="Heun grid size")
    parser.add_argument("--stride", type=int, default=2,
                        help="Every n-th validation slice, at all accelerations (1 = all)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Default: <run dir>/eval")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.num_steps < 2 or args.batch_size < 1 or args.stride < 1:
        parser.error("Require num-steps >= 2 and positive batch size and stride")
    checkpoints = find_checkpoints(args.paths)
    print(f"{len(checkpoints)} checkpoints: steps {list(checkpoints)}", flush=True)

    built = fdl.build(build_config())
    model, datamodule = built.model, built.data_module
    model.to(args.device).eval()
    device = model.device

    datamodule.setup("fit")
    dataset = datamodule.val_dataset
    labels = acquisitions(dataset)
    factors = len(dataset.accelerations)
    subset = Subset(dataset, [slice_index * factors + factor
                              for slice_index in range(0, len(dataset) // factors, args.stride)
                              for factor in range(factors)])
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers)

    # 1. One Heun bridge per batch, shared by every checkpoint (the primary is frozen).
    started = time.perf_counter()
    cache, stage1_results = [], []
    cutoff = float(model.sample_t_cutoff)
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            condition = batch["condition"].to(device)
            state = model.integrate_bridge(condition, n_steps=args.num_steps, solver="heun",
                                           seed=args.seed + index)
            t = torch.full((len(state),), cutoff, device=device, dtype=state.dtype)
            with model._conditioned_eval(condition):
                velocity = model._predict_velocity(state, t)
            item = {"condition": batch["condition"], "state": state.cpu(), "velocity": velocity.cpu(),
                    "noisy": batch["noisy"], "mask": batch["mask"],
                    "raw_power": batch["corruption_params"]["raw_spectral_power"],
                    "scale": batch["corruption_params"]["scale"],
                    "filename": list(batch["filename"]),
                    "acceleration": [int(a) for a in batch["acceleration"]],
                    "acquisition": [labels[name] for name in batch["filename"]]}
            cache.append(item)
            stage1_results.append(score(item, state + (1.0 - cutoff) * velocity, device))
            if (index + 1) % 20 == 0:
                print(f"bridge {index + 1}/{len(loader)} batches", flush=True)
    print(f"{len(subset)} examples from {len(dataset.volumes)} volumes; bridges integrated in "
          f"{time.perf_counter() - started:.0f} s", flush=True)

    # Identical bootstrap draws for every configuration, so differences are paired.
    generator = np.random.default_rng(0)
    volume_counts = {group: len(volumes) for group, volumes in volume_sums(cache, stage1_results).items()}
    picks = {group: generator.integers(count, size=(BOOTSTRAP_DRAWS, count))
             for group, count in sorted(volume_counts.items())}
    reference = summarize(cache, stage1_results, 2.0, picks)  # a noisy sample carries its own noise

    # 2. One auxiliary call per batch for each (checkpoint, weights).
    selected = ("current", "ema") if args.weights == "both" else (args.weights,)
    rows = []
    for step, path in checkpoints.items():
        saved_step, current, ema = load_auxiliary(model, path)
        if saved_step != step:
            raise SystemExit(f"{path} holds global_step {saved_step}, not {step}")
        for weights in selected:
            state_dict = current if weights == "current" else ema
            if state_dict is None:
                print(f"step {step}: no auxiliary EMA weights, skipped", flush=True)
                continue
            model.aux_net.load_state_dict(state_dict, strict=True)
            results, correction_rms = [], []
            with torch.inference_mode():
                for item in cache:
                    components = model.endpoint_components(
                        item["condition"].to(device), item["state"].to(device),
                        velocity=item["velocity"].to(device), use_ema=False)
                    clean = components["clean_endpoint"]
                    results.append(score(item, clean, device))
                    correction_rms.append((clean - components["noisy_endpoint"]).square()
                                          .mean((1, 2, 3)).sqrt().cpu().numpy())
            correction_rms = np.concatenate(correction_rms)
            if not np.isfinite(correction_rms).all():
                raise SystemExit(f"step {step} ({weights}): nonfinite endpoint")
            summary = summarize(cache, results, 1.0, picks)
            summary["all"]["correction_rms_mean"] = float(correction_rms.mean())
            rows.append({"step": step, "weights": weights, "checkpoint": str(path), "groups": summary})
            print(f"step {step:>7} {weights:<7} held-out NMSE {summary['all']['heldout_nmse']:.5f}",
                  flush=True)
        del current, ema

    best = min(rows, key=lambda row: row["groups"]["all"]["heldout_nmse"])
    for row in rows:
        row["vs_best"] = paired_difference(row["groups"], best["groups"], picks)

    # 3. Report.
    groups = [name for name in ("4x", "8x", "PD", "PD-FS") if name in reference]
    print(f"\nHeld-out k-space NMSE vs clean (noise-corrected, lower is better), stride {args.stride}, "
          f"Heun {args.num_steps}. Delta = minus the best, paired 95% volume-bootstrap interval.")
    print(f"{'step':>8} {'weights':<8}{'all [95% CI]':>28}{'delta vs best [95% CI]':>34}"
          + "".join(f"{name:>9}" for name in groups) + f"{'NMSE Y1':>9}{'corr rms':>10}")
    for row in rows:
        all_group, delta = row["groups"]["all"], row["vs_best"]["all"]
        low, high = all_group["ci95_volume_bootstrap"]
        d_low, d_high = delta["ci95_volume_bootstrap"]
        tag = "  <- best" if row is best else ("  ~ tie" if d_low <= 0 else "")
        print(f"{row['step']:>8} {row['weights']:<8}{all_group['heldout_nmse']:>10.5f} [{low:.5f}, {high:.5f}]"
              f"{delta['difference']:>+12.5f} [{d_low:+.5f}, {d_high:+.5f}]"
              + "".join(f"{row['groups'][name]['heldout_nmse']:>9.5f}" for name in groups)
              + f"{all_group['magnitude_nmse_vs_y1_mean']:>9.5f}{all_group['correction_rms_mean']:>10.4f}{tag}")
    print(f"{'stage 1':>8} {'(ref)':<8}{reference['all']['heldout_nmse']:>10.5f}" + " " * 52
          + "".join(f"{reference[name]['heldout_nmse']:>9.5f}" for name in groups))
    print(f"\nBest: step {best['step']} ({best['weights']} weights), {best['checkpoint']}. "
          "'~ tie' marks configurations whose paired interval includes the best's value.")

    output_dir = args.output_dir or run_dir_of(next(iter(checkpoints.values()))) / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"checkpoint_sweep_stride{args.stride}"
    report = {"selection_metric": "groups.all.heldout_nmse (noise-corrected, unsampled k-space columns)",
              "solver": "heun", "num_steps": args.num_steps, "seed": args.seed, "stride": args.stride,
              "batch_size": args.batch_size, "num_examples": len(subset),
              "best": {"step": best["step"], "weights": best["weights"], "checkpoint": best["checkpoint"]},
              "stage1_reference": reference, "rows": rows}
    (output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {output_dir / stem}.json")


if __name__ == "__main__":
    main()
