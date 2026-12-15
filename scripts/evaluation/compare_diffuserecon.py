"""Score the stage-2 MRI model with the DiffuseRecon (Peng et al., MICCAI 2022) Table 1 protocol.

Run from the repository root on a GPU node, e.g.

    python scripts/evaluation/compare_diffuserecon.py logs/<run>/last.ckpt --data-root data/fastmri/singlecoil_val

Protocol (see the paper's Table 1 and the notes this script follows):

* fastMRI single-coil knee, complex k-space -> complex image -> center crop to 320x320. The mask is
  applied to the FFT of the cropped image, as in training.
* 1-D random column masks from the fastMRI `RandomMaskFunc`; 8x uses center fraction 0.04 (our trained
  8x setting), 6x uses 0.06 (ASSUMED: the paper does not state it; our model never saw 6x in training).
  One mask per volume, seeded from the filename (`tuple(map(ord, filename))`) and shared by its slices.
* Magnitudes of the reconstruction and of the fully sampled target are z-scored per slice, stacked into
  a volume, and the first `--drop-first` (5) slices are dropped.
* PSNR per volume over the remaining stack with data_range = target.max() - target.min(); SSIM is
  skimage's `structural_similarity` per slice with the same range, averaged over slices (the paper does
  not say how its SSIM is computed; this is the fastMRI-consistent implementation of
  `src/utils/mri_metrics.py`). Mean and std over volumes.

These are NOT the fastMRI leaderboard metrics (per-slice z-scoring). The target is the noisy fully
sampled image, as in the paper. Sampling needs only the zero-filled input, so any fastMRI volume works
and no covariance cache is read.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import fiddle as fdl
import h5py
import numpy as np
import torch

from src.config.mri.stage2 import build_config
from src.datasets.mri_dataset import complex_center_crop, fastmri_random_mask, fft2c, ifft2c
from src.utils.checkpoint import run_dir_of
from src.utils.mri_metrics import fastmri_slice_terms, fastmri_volume_metrics

try:
    import skimage  # noqa: F401  # not a project dependency; checked now so a run cannot fail at its end
except ImportError as error:
    raise SystemExit("compare_diffuserecon.py needs scikit-image: pip install scikit-image") from error

PAPER = {  # Table 1, volume-wise PSNR / SSIM
    6: {"DiffuseRecon": (30.56, 0.648), "OUCR": (30.44, 0.644)},
    8: {"DiffuseRecon": (29.94, 0.614), "OUCR": (29.56, 0.600)},
}
DEFAULT_CENTER_FRACTION = {6: 0.06, 8: 0.04}
DRAW_SEED_STRIDE = 100_003  # seed offset between the draws of one batch
NORM_PERCENTILE = 99.0  # per-slice scale of the zero-filled input, as in training


def volume_paths(root, manifest, limit):
    """Sorted .h5 paths under `root`; with `manifest`, only that manifest's validation volumes."""
    paths = sorted(Path(root).glob("*.h5"))
    if manifest is not None:
        held_out = {v["filename"] for v in json.loads(Path(manifest).read_text())["volumes"] if v["split"] == "val"}
        paths = [path for path in paths if path.name in held_out]
    if not paths:
        raise SystemExit(f"No volumes found in {root}" + (f" for manifest {manifest}" if manifest else ""))
    return paths[:limit] if limit else paths


def zscore(images):
    """Per-slice (x - mean) / std of [S,H,W] arrays."""
    mean = images.mean(axis=(1, 2), keepdims=True)
    return (images - mean) / images.std(axis=(1, 2), keepdims=True)


def prepare(kspace, mask, crop_size=320):
    """Target image and normalized zero-filled condition of a [S,H,W] complex k-space volume."""
    full = complex_center_crop(ifft2c(torch.from_numpy(kspace)), crop_size)
    zero_filled = ifft2c(fft2c(full) * mask[None, None, :])
    scale = torch.quantile(zero_filled.abs().flatten(1), NORM_PERCENTILE / 100, dim=1).clamp_min(1e-12)
    condition = torch.view_as_real(zero_filled).permute(0, 3, 1, 2) / scale[:, None, None, None]
    return full.abs().numpy(), zero_filled.abs().numpy(), condition.contiguous()


def magnitude(image):
    """[S,2,H,W] real/imaginary -> [S,H,W] magnitude (float64-accurate, float32 out)."""
    return torch.linalg.vector_norm(image.double(), dim=1).float().numpy()


def sample(model, condition, args, counter):
    """Draw args.num_average samples per slice; returns single-draw and mean endpoints."""
    outputs = {"stage1": [], "stage2": [], "stage1_avg": [], "stage2_avg": []}
    for start in range(0, len(condition), args.batch_size):
        batch = condition[start:start + args.batch_size].to(model.device)
        total = None
        for draw in range(args.num_average):
            components = model.generate_components(
                condition=batch, n_steps=args.num_steps, solver=args.solver, atol=args.tol, rtol=args.tol,
                seed=args.seed + counter + draw * DRAW_SEED_STRIDE, use_ema=args.weights == "ema")
            pair = torch.stack((components["noisy_endpoint"], components["clean_endpoint"])).float().cpu()
            if draw == 0:
                first, total = pair, pair.clone()
            else:
                total += pair
        counter += 1
        outputs["stage1"].append(first[0])
        outputs["stage2"].append(first[1])
        outputs["stage1_avg"].append(total[0] / args.num_average)
        outputs["stage2_avg"].append(total[1] / args.num_average)
    return {name: torch.cat(parts) for name, parts in outputs.items()}, counter


def score(target, estimate):
    """DiffuseRecon volume metrics: z-scored slices, data_range of the z-scored target volume."""
    target, estimate = zscore(target), zscore(estimate)
    data_range = float(target.max() - target.min())
    terms = [fastmri_slice_terms(t, e, data_range) for t, e in zip(target, estimate)]
    return fastmri_volume_metrics(terms, data_range)


def time_per_slice(model, condition, args):
    """Wall-clock seconds per slice at batch size 1 (GPU synchronized, no data loading) and NFEs."""
    calls = {"velocity": 0, "correction": 0}
    original = {name: getattr(model, attribute) for name, attribute in
                (("velocity", "_predict_velocity"), ("correction", "_evaluate_correction"))}

    def counting(name, attribute):
        def wrapper(*a, **k):
            calls[name] += 1
            return original[name](*a, **k)
        setattr(model, attribute, wrapper)
    counting("velocity", "_predict_velocity")
    counting("correction", "_evaluate_correction")
    synchronize = torch.cuda.synchronize if model.device.type == "cuda" else (lambda: None)
    timed = min(args.time_slices, len(condition) - 2)
    try:
        for index in range(timed + 2):  # the first two are warm-up
            if index == 2:
                calls.update(velocity=0, correction=0)
                synchronize()
                start = time.perf_counter()
            model.generate_components(condition=condition[index:index + 1].to(model.device),
                                      n_steps=args.num_steps, solver=args.solver, atol=args.tol,
                                      rtol=args.tol, seed=index,
                                      use_ema=args.weights == "ema")
        synchronize()
        elapsed = time.perf_counter() - start
    finally:
        for name, attribute in (("velocity", "_predict_velocity"), ("correction", "_evaluate_correction")):
            del model.__dict__[attribute]
    return {"seconds_per_slice": elapsed / timed, "timed_slices": timed,
            "primary_network_evaluations_per_slice": calls["velocity"] / timed,
            "correction_evaluations_per_slice": calls["correction"] / timed,
            "gpu": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else "cpu",
            "solver": args.solver, "tol": args.tol, "num_steps": args.num_steps}


def summarize(rows, accelerations, estimates):
    """Mean/std over volumes of PSNR and SSIM per acceleration and estimate; prints the table."""
    summary = {}
    print(f"\n{'accel':>5}  {'estimate':<11}{'volumes':>8}{'slices':>8}{'PSNR':>16}{'SSIM':>16}")
    for acceleration in accelerations:
        for name in estimates:
            group = [r for r in rows if r["acceleration"] == acceleration and r["estimate"] == name]
            psnr, ssim = (np.array([r[k] for r in group]) for k in ("PSNR", "SSIM"))
            slices = int(sum(r["slices"] for r in group))
            entry = summary[f"{acceleration}x/{name}"] = {
                "volumes": len(group), "slices": slices,
                "PSNR": {"mean": float(psnr.mean()), "std": float(psnr.std(ddof=1)) if len(group) > 1 else 0.0},
                "SSIM": {"mean": float(ssim.mean()), "std": float(ssim.std(ddof=1)) if len(group) > 1 else 0.0}}
            print(f"{acceleration:>4}x  {name:<11}{len(group):>8}{slices:>8}"
                  f"{psnr.mean():>9.2f} ±{entry['PSNR']['std']:>5.2f}"
                  f"{ssim.mean():>9.4f} ±{entry['SSIM']['std']:>6.4f}")
        for method, (p, s) in PAPER.get(acceleration, {}).items():
            print(f"{acceleration:>4}x  {method + ' (paper)':<11}{'':>16}{p:>9.2f}{'':>7}{s:>9.4f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/fastmri/singlecoil_val"),
                        help="Folder of fastMRI single-coil .h5 volumes (the official val split is unseen in training)")
    parser.add_argument("--manifest", type=Path,
                        help="Restrict to the validation volumes of this training manifest (e.g. data/fastmri/data_manifest.json) "
                             "when --data-root is the training folder")
    parser.add_argument("--accelerations", type=int, nargs="+", default=[6, 8])
    parser.add_argument("--center-fractions", type=float, nargs="+",
                        help="One per acceleration; default 0.06 for 6x and 0.04 for 8x")
    parser.add_argument("--drop-first", type=int, default=5)
    parser.add_argument("--weights", choices=("current", "ema"), default="ema")
    parser.add_argument("--solver", choices=("euler", "heun", "dopri5"),
                        help="Default: the config's sample_method")
    parser.add_argument("--tol", type=float, help="dopri5 atol = rtol (default: the config's)")
    parser.add_argument("--num-steps", type=int, default=50, help="Euler/Heun grid size (unused by dopri5)")
    parser.add_argument("--num-average", type=int, default=1,
                        help="Draws per slice averaged into stage1_avg / stage2_avg (1 = single sample only)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shard", default="0/1",
                        help="i/n: evaluate volumes i, i+n, ... of the sorted list (one job or GPU per shard; "
                             "merge with merge_diffuserecon_shards.py)")
    parser.add_argument("--max-volumes", type=int, help="Evaluate only the first n volumes (quick check)")
    parser.add_argument("--time-slices", type=int, default=20, help="Slices for the batch-size-1 timing (0 = skip)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Default: <run dir>/eval")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    fractions = args.center_fractions or [DEFAULT_CENTER_FRACTION.get(a) for a in args.accelerations]
    if None in fractions or len(fractions) != len(args.accelerations):
        parser.error("Give one --center-fractions value per acceleration")
    if args.num_steps < 2 or args.batch_size < 1 or args.num_average < 1 or args.drop_first < 0:
        parser.error("Require num-steps >= 2 and positive batch size and num-average")

    built = fdl.build(build_config())
    model = built.model
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.on_load_checkpoint(checkpoint)
    step = int(checkpoint["global_step"])
    del checkpoint
    model.to(args.device).eval()
    model._aux_ema_weights = model._ema_to_device(model._aux_ema_weights, model.device)
    args.solver = model.sample_method if args.solver is None else args.solver
    if args.solver == "dopri5" and args.tol is None:
        args.tol = model.sample_atol
    solver_tag = f"dopri5tol{args.tol:.0e}" if args.solver == "dopri5" else f"{args.solver}{args.num_steps}"
    if args.weights == "ema" and not model._aux_ema_weights:
        parser.error("Checkpoint has no auxiliary EMA weights; use --weights current")

    index, count = (int(part) for part in args.shard.split("/"))
    if not 0 <= index < count:
        parser.error("--shard must be i/n with 0 <= i < n")
    paths = volume_paths(args.data_root, args.manifest, args.max_volumes)[index::count]
    if not paths:
        parser.error(f"Shard {args.shard} has no volumes")
    print(f"{len(paths)} volumes from {args.data_root}; step {step}, {args.weights} weights, "
          f"accelerations {args.accelerations}, center fractions {fractions}", flush=True)
    estimates = ["zf", "stage1", "stage2"] + (["stage1_avg", "stage2_avg"] if args.num_average > 1 else [])
    rows, masks, counter, timing, shapes = [], {}, 0, None, {}
    with torch.inference_mode():
        for number, path in enumerate(paths):
            with h5py.File(path, "r") as handle:
                kspace = np.asarray(handle["kspace"][args.drop_first:], dtype=np.complex64)
                shapes[path.name] = list(handle["kspace"].shape)
            if number == 0:
                print(f"first volume {path.name}: k-space shape {shapes[path.name]}", flush=True)
            for acceleration, fraction in zip(args.accelerations, fractions):
                mask = fastmri_random_mask(320, acceleration, fraction, tuple(map(ord, path.name)))
                masks[f"{path.name}|{acceleration}"] = mask.numpy()
                target, zero_filled, condition = prepare(kspace, mask)
                if timing is None and args.time_slices:
                    timing = time_per_slice(model, condition, args)
                    print(f"timing: {timing}", flush=True)
                drawn, counter = sample(model, condition, args, counter)
                images = {"zf": zero_filled, **{name: magnitude(drawn[name]) for name in estimates[1:]}}
                for name in estimates:
                    rows.append({"filename": path.name, "acceleration": acceleration,
                                 "center_fraction": fraction, "estimate": name,
                                 "slices": len(target), **score(target, images[name])})
            if (number + 1) % 10 == 0:
                print(f"{number + 1}/{len(paths)} volumes", flush=True)

    output_dir = args.output_dir or run_dir_of(args.checkpoint) / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"diffuserecon_{args.weights}_step{step:08d}_{solver_tag}" + (f"_avg{args.num_average}" if args.num_average > 1 else "")
    if count > 1:
        stem += f"_shard{index}of{count}"
    with (output_dir / f"{stem}_per_volume.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output_dir / f"{stem}_masks.npz", **masks)

    summary = summarize(rows, args.accelerations, estimates)
    report = {
        "checkpoint": str(args.checkpoint), "step": step, "weights": args.weights,
        "data_root": str(args.data_root), "manifest": None if args.manifest is None else str(args.manifest),
        "shard": args.shard, "num_volumes": len(paths), "accelerations": args.accelerations, "center_fractions": fractions,
        "assumptions": {
            "6x_center_fraction": "0.06 is assumed (not stated in the paper); the model was trained at 4x/8x only",
            "ssim": "skimage structural_similarity per z-scored slice, data_range = z-scored target volume range, "
                    "mean over slices (fastMRI-consistent; the paper does not specify it)",
            "mask_seed": "tuple(map(ord, filename)) with extension, one mask per volume and acceleration",
            "target": "magnitude of the fully sampled (noisy) crop, z-scored per slice",
            "dropped_slices": args.drop_first,
            "center_lines": "fastMRI RandomMaskFunc rule: round(320 * fraction) (13 at 0.04), "
                            "which can differ from the mask shipped with DiffuseRecon"},
        "solver": args.solver, "tol": args.tol, "num_steps": args.num_steps, "num_average": args.num_average,
        "seed": args.seed,
        "first_volume_kspace_shape": shapes[paths[0].name], "timing": timing, "paper_table_1": PAPER,
        "summary": summary,
    }
    (output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"\nWrote {output_dir / stem}.json, _per_volume.csv, _masks.npz")


if __name__ == "__main__":
    main()
