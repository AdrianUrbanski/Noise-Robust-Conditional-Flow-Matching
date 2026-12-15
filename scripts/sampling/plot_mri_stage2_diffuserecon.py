"""Stage-2 MRI montages (SVG) at the DiffuseRecon accelerations, 6x and 8x.

Run from the repository root on a GPU node, e.g.

    python scripts/sampling/plot_mri_stage2_diffuserecon.py logs/<run>/last.ckpt

Same figure as the training-time `MRIStage2MontageCallback` (zero-filled | frozen stage 1 | stage 2 |
fully sampled, magnitude, shared grayscale per row), on the same fixed held-out PD and PD-FS slices
(`<run dir>/montages/fixed_inputs.pt`), but the undersampling follows `compare_diffuserecon.py`:
fastMRI `RandomMaskFunc` column masks seeded from the filename (`tuple(map(ord, filename))`),
center fraction 0.06 at 6x (assumed) and 0.04 at 8x. Normalization is as in training (99th
percentile of the zero-filled magnitude, shared by target, condition and sigma).

For each seed and weight type it writes, to `<run dir>/montages` unless `--output-dir` is given:

- `diffuserecon_{tag}_{weights}_step{step}_seed{seed}.svg` (+ `.json` with per-panel errors): the
  diagnostic montage, one row per slice and acceleration;
- `paper_{tag}_{weights}_step{step}_seed{seed}.svg` (+ `.json`): the paper's Figure 3 layout, one row
  per slice with zero-filled | CFM | NR-CFM for each acceleration and the noisy target once per row;
  with `--panels`, also its panels as PNGs in a folder of the same name, named as the paper's
  `figures/fastmri_panels/` expects.

To cherry-pick a figure, pass several seeds (`--seed 0 1 2`) and/or other slices
(`--pd FILE.h5:SLICE`, `--pdfs FILE.h5:SLICE`, volumes from `--data-root`).
"""

import argparse
import json
from pathlib import Path

import fiddle as fdl
import h5py
import numpy as np
import torch
from torch.utils.data import default_collate

from src.callbacks.mri_stage2_montage import (
    generate_mri_stage2_endpoints, save_mri_paper_figure, save_mri_stage2_montage,
)
from src.config.mri.base_config import DATA_ROOT, SEED
from src.config.mri.stage2 import build_config
from src.datasets.mri_dataset import complex_center_crop, fastmri_random_mask, fft2c, ifft2c
from src.utils.checkpoint import run_dir_of

DEFAULT_CENTER_FRACTION = {6: 0.06, 8: 0.04}  # as in compare_diffuserecon.py
ACQUISITIONS = {"PD": "CORPD_FBK", "PD-FS": "CORPDFS_FBK"}
NORM_PERCENTILE = 99.0
CROP_SIZE = 320


def slices_of(fixed_batch):
    """Unique (filename, slice) examples of the saved montage inputs, in order, with metadata."""
    examples = {}
    for row, (filename, slice_index) in enumerate(zip(fixed_batch["filename"], fixed_batch["slice_index"])):
        key = (str(filename), int(slice_index))
        if key in examples:
            continue
        entry = {"row": row}
        for name in ("acquisition", "acquisition_label", "noise_estimator"):
            if name in fixed_batch:
                entry[name] = fixed_batch[name][row]
        if "sigma_image_raw" in fixed_batch:
            entry["sigma_image_raw"] = fixed_batch["sigma_image_raw"][row]
        elif "sigma" in fixed_batch:  # recover raw units from the training normalization
            entry["sigma_image_raw"] = fixed_batch["sigma"][row] * fixed_batch["scale"][row]
        examples[key] = entry
    return examples


def slice_override(root, spec, label):
    """Parse ``FILE.h5:SLICE`` and check the volume's acquisition matches ``label``."""
    filename, separator, slice_text = spec.rpartition(":")
    if not separator or not slice_text.isdigit():
        raise ValueError(f"Expected FILE.h5:SLICE, got {spec!r}")
    slice_index = int(slice_text)
    with h5py.File(Path(root) / filename, "r") as handle:
        acquisition = handle.attrs.get("acquisition", "")
        num_slices = handle["kspace"].shape[0]
    if isinstance(acquisition, bytes):
        acquisition = acquisition.decode("utf-8")
    if acquisition != ACQUISITIONS[label]:
        raise ValueError(f"{filename} is {acquisition or 'unlabeled'}, not {ACQUISITIONS[label]} ({label})")
    if not 0 <= slice_index < num_slices:
        raise ValueError(f"{filename} has {num_slices} slices; got slice {slice_index}")
    return (filename, slice_index), {"acquisition": acquisition, "acquisition_label": label}


def build_item(root, filename, slice_index, meta, acceleration, center_fraction):
    """One montage row at the DiffuseRecon mask, normalized as in training."""
    with h5py.File(Path(root) / filename, "r") as handle:
        raw = np.asarray(handle["kspace"][slice_index], dtype=np.complex64)
    full = complex_center_crop(ifft2c(torch.from_numpy(raw)), CROP_SIZE)
    mask = fastmri_random_mask(CROP_SIZE, acceleration, center_fraction, tuple(map(ord, filename)))
    zero_filled = ifft2c(fft2c(full) * mask[None, :])
    scale = max(float(np.percentile(zero_filled.abs().numpy(), NORM_PERCENTILE)), 1e-12)
    item = {
        "noisy": torch.view_as_real(full).permute(2, 0, 1).contiguous() / scale,
        "condition": torch.view_as_real(zero_filled).permute(2, 0, 1).contiguous() / scale,
        "scale": torch.tensor(scale, dtype=torch.float32),
        "acceleration": acceleration,
        "center_fraction": center_fraction,
        "filename": filename,
        "slice_index": slice_index,
    }
    for name in ("acquisition", "acquisition_label", "noise_estimator"):
        if name in meta:
            item[name] = meta[name]
    if "sigma_image_raw" in meta:
        raw_sigma = torch.as_tensor(meta["sigma_image_raw"], dtype=torch.float32)
        item["sigma_image_raw"] = raw_sigma
        item["sigma"] = raw_sigma / scale
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--inputs", type=Path, help="Saved montage inputs; default <run dir>/montages/fixed_inputs.pt")
    parser.add_argument("--pd", metavar="FILE.h5:SLICE", help="PD slice to show instead of the saved one")
    parser.add_argument("--pdfs", metavar="FILE.h5:SLICE", help="PD-FS slice to show instead of the saved one")
    parser.add_argument("--data-root", type=Path, default=Path(DATA_ROOT),
                        help="Folder holding the volumes named in --inputs (the training folder)")
    parser.add_argument("--accelerations", type=int, nargs="+", default=[6, 8])
    parser.add_argument("--center-fractions", type=float, nargs="+",
                        help="One per acceleration; default 0.06 for 6x and 0.04 for 8x")
    parser.add_argument("--weights", choices=("current", "ema", "both"), default="both")
    parser.add_argument("--solver", choices=("euler", "heun", "dopri5"),
                        help="Default: the config's sample_method (dopri5, tolerance sample_atol)")
    parser.add_argument("--num-steps", type=int, default=50, help="Euler/Heun grid size (unused by dopri5)")
    parser.add_argument("--seed", type=int, nargs="+", default=None,
                        help="One or more seeds, one figure each; default: the training montage seed (SEED of the MRI config)")
    parser.add_argument("--generation-batch-size", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, help="Default: <run dir>/montages")
    parser.add_argument("--panels", action="store_true", help="Also write the paper figure's panels as PNGs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    fractions = args.center_fractions or [DEFAULT_CENTER_FRACTION.get(a) for a in args.accelerations]
    if None in fractions or len(fractions) != len(args.accelerations):
        parser.error("Give one --center-fractions value per acceleration")

    run_dir = run_dir_of(args.checkpoint)
    inputs_path = args.inputs or run_dir / "montages" / "fixed_inputs.pt"
    examples = {}
    if inputs_path.exists():
        examples = slices_of(torch.load(inputs_path, map_location="cpu", weights_only=True))
    elif not (args.pd and args.pdfs):
        parser.error(f"{inputs_path} not found; pass --inputs, or both --pd and --pdfs")
    for label, spec in (("PD", args.pd), ("PD-FS", args.pdfs)):
        if spec is None:
            continue
        try:
            key, meta = slice_override(args.data_root, spec, label)
        except (OSError, KeyError, ValueError) as error:
            parser.error(f"--{label.lower().replace('-', '')}: {error}")
        examples = {k: v for k, v in examples.items() if v.get("acquisition_label") != label}
        examples[key] = meta
    order = {"PD": 0, "PD-FS": 1}
    examples = dict(sorted(examples.items(), key=lambda kv: order.get(kv[1].get("acquisition_label"), 2)))

    seeds = [SEED] if args.seed is None else args.seed
    built = fdl.build(build_config())
    model = built.model
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.on_load_checkpoint(checkpoint)
    step = int(checkpoint["global_step"])
    del checkpoint
    model.to(args.device).eval()
    model._aux_ema_weights = model._ema_to_device(model._aux_ema_weights, model.device)
    selected = ("current", "ema") if args.weights == "both" else (args.weights,)
    if "ema" in selected and not model._aux_ema_weights:
        parser.error("Checkpoint has no auxiliary EMA weights; use --weights current")

    # Rows ordered like the training montage: per slice, one row per acceleration.
    items = [build_item(args.data_root, filename, slice_index, meta, acceleration, fraction)
             for (filename, slice_index), meta in examples.items()
             for acceleration, fraction in zip(args.accelerations, fractions)]
    # Noise metadata exists only for the saved slices, so drop what an overriding slice lacks.
    shared = set.intersection(*(set(item) for item in items))
    batch = default_collate([{k: v for k, v in item.items() if k in shared} for item in items])

    output_dir = args.output_dir or run_dir / "montages"
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = "-".join(f"{a}x" for a in args.accelerations)
    solver = model.sample_method if args.solver is None else args.solver
    tag += f"_dopri5tol{model.sample_atol:.0e}" if solver == "dopri5" else f"_{solver}{args.num_steps}"
    cutoff = float(getattr(model, "sample_t_cutoff", 0.95))
    tolerance = model.sample_atol if solver == "dopri5" else None
    for seed in seeds:
        for weights in selected:
            noisy, clean = generate_mri_stage2_endpoints(
                model, batch, num_steps=args.num_steps, seed=seed, use_ema=weights == "ema",
                generation_batch_size=args.generation_batch_size, solver=solver)
            stem = f"{tag}_{weights}_step{step:08d}_seed{seed}"
            montage_path = output_dir / f"diffuserecon_{stem}.svg"
            save_mri_stage2_montage(
                batch, noisy, clean, montage_path, step=step, num_steps=args.num_steps, seed=seed,
                use_ema=weights == "ema", cutoff=cutoff, solver=solver, tolerance=tolerance)
            paper_path = output_dir / f"paper_{stem}.svg"
            info = save_mri_paper_figure(
                batch, noisy, clean, paper_path,
                panels_dir=paper_path.with_suffix("") if args.panels else None)
            paper_path.with_suffix(".json").write_text(json.dumps(
                {"step": step, "weights": weights, "seed": seed, "solver": solver, **info}, indent=2) + "\n")
            print(f"Wrote {montage_path} and {paper_path} (+ .json)", flush=True)


if __name__ == "__main__":
    main()
