"""Check the noise term of the held-out k-space metric against the acquisition noise model.

    python scripts/evaluation/mri_noise_calibration_check.py logs/<run>/eval/checkpoint_sweep_stride2.json

Why: the held-out metric of `evaluate_mri_stage2.py` and `mri_stage2_checkpoint_sweep.py` subtracts
2P/a^2 as the noise power of Y1 on the unsampled columns. P is the Step-C *effective* spectrum: it is
fitted so that the S1 endpoint plus t*Sigma*q reproduces the NLM surrogate, so it absorbs NLM bias and
S1 model error and is not the acquisition noise (noise note, section 5.4). The metric is unbiased
only if that term equals the true noise power. Stage-2 checkpoint *rankings* do not depend on the
term (it shifts every checkpoint equally); the stage-1 vs stage-2 comparison does.

What it computes, per validation example of the sweep (same stride, slices and deterministic masks):

* N: the expected noise spectrum of Y1 on the cropped grid under the Step-A acquisition model, which
  uses no network and no NLM. `estimate_mri_covariance` fits the noise level and k-space
  autocorrelation from the four native k-space corners exactly as the precomputation does; the
  noise is then sampled (--draws Monte-Carlo draws per slice) as stationary k-space noise with that
  autocovariance, restricted to the acquired support, inverse transformed, centre-cropped to
  320x320 and transformed back, i.e. the data loader's own path.
* the held-out sums of |Y1|^2, 2P/a^2 and N/a^2, checked against the sums stored in the sweep JSON
  (they must agree, or the slices/masks differ);
* a model-free anchor: the power of Y1 in the four 32x32 corners of the cropped k-space, where the
  signal is weakest, relative to N and to 2P/a^2. |Y1|^2 / noise >= 1 there for the true noise;
  a ratio well below 1 shows that term is too large;
* the stage-1 and stage-2 held-out NMSE re-scored with N in place of 2P/a^2, from the per-volume
  error sums in the sweep JSON (no network is run). Stage 1 still assumes its sample carries noise
  of power N; stage 2 needs no such assumption.

Writes `noise_calibration_stride<n>.json` and `.png` (power vs phase-encoding frequency) next to the
sweep JSON. Needs a node with the data and covariance cache; a GPU is optional (--device).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import fiddle as fdl
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from evaluate_mri_stage2 import acquisitions  # sibling modules; run this file as a script
from mri_stage2_checkpoint_sweep import BOOTSTRAP_DRAWS, group_names
from src.config.mri.stage2 import build_config
from src.datasets.mri_covariance import _support_mask, covariance_profile, estimate_mri_covariance
from src.datasets.mri_dataset import complex_center_crop, fft2c, ifft2c
from src.datasets.mri_noise import acquired_column_bounds

NOISE_PATCH_SIZE = 32  # Step A, as in precompute_mri_oracle_covariance_fast.py


def acquisition_noise_spectrum(native, bounds, crop_size, draws, generator, device):
    """Expected |noise|^2 per cropped-grid frequency (complex power, raw units) under Step A.

    Returns two spectra stacked as [2, H, W]: the full Step-A model (level and autocorrelation),
    and a white model with the same Step-A level but no correlation. Step A keeps its estimated
    readout correlations unshrunk; their estimation noise moves the noise level of the central
    crop by a few percent, so the white model is a check on that.
    """
    metadata = estimate_mri_covariance(native, acquired_columns=bounds, crop_size=crop_size,
                                       patch_size=NOISE_PATCH_SIZE)
    params = metadata["corruption_params"]
    profile, _ = covariance_profile(params["covariance_kernel"], native.shape)  # mean one
    sigma = float(params["sigma_kspace"])
    support = _support_mask(native.shape, params["support_bounds"].tolist(), device)
    # Stationary k-space noise with autocovariance sigma^2 rho is the unitary FFT of uncorrelated
    # image noise with per-real-component variance sigma^2 p(x) (Wiener-Khinchin, note eq. 7).
    shape = (draws, *native.shape)
    spectra = []
    for std in (sigma * profile.to(device).sqrt(), sigma):
        image_noise = std * torch.complex(torch.randn(shape, generator=generator, device=device),
                                          torch.randn(shape, generator=generator, device=device))
        kspace_noise = fft2c(image_noise) * support
        cropped = fft2c(complex_center_crop(ifft2c(kspace_noise), crop_size))
        spectra.append(cropped.abs().square().mean(0))
    return torch.stack(spectra), sigma


def corner_mask(size, corner, device):
    mask = torch.zeros(size, size, dtype=torch.bool, device=device)
    for rows in (slice(0, corner), slice(size - corner, size)):
        for columns in (slice(0, corner), slice(size - corner, size)):
            mask[rows, columns] = True
    return mask


def paired_interval(e1, e2, noise, signal, picks):
    """95% volume-bootstrap interval of (stage-1 NMSE - stage-2 NMSE) with noise term `noise`."""
    numerator = (e1 - e2 - noise)[picks].sum(axis=1)
    denominator = (signal - noise)[picks].sum(axis=1)
    draws = numerator / denominator
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("sweep_json", type=Path)
    parser.add_argument("--draws", type=int, default=16, help="Monte-Carlo noise draws per slice")
    parser.add_argument("--corner", type=int, default=32, help="Corner block size on the cropped grid")
    parser.add_argument("--rows", nargs="*", default=[],
                        help="Extra sweep rows to re-score, as step:weights (e.g. 120000:ema 180000:current)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    sweep = json.loads(args.sweep_json.read_text())
    stride, device = int(sweep["stride"]), torch.device(args.device)

    datamodule = fdl.build(build_config().data_module)
    datamodule.setup("fit")
    dataset = datamodule.val_dataset
    labels = acquisitions(dataset)
    factors = len(dataset.accelerations)
    subset = Subset(dataset, [slice_index * factors + factor
                              for slice_index in range(0, len(dataset) // factors, stride)
                              for factor in range(factors)])
    if len(subset) != sweep["num_examples"]:
        raise SystemExit(f"Subset has {len(subset)} examples, the sweep had {sweep['num_examples']}")
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers)
    crop = dataset.crop_size
    corners = corner_mask(crop, args.corner, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    # Rows: |Y1|^2, 2P/a^2 (metric), N/a^2 (Step A), Nw/a^2 (Step-A level, white).
    held = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))  # group -> file -> rows
    corner = defaultdict(lambda: np.zeros(4))  # acquisition -> rows, raw units, once per slice
    profile = defaultdict(lambda: np.zeros((4, crop)))  # acquisition -> rows per column, once per slice
    slices_per_label = defaultdict(int)
    spectra = {}
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            for row in range(len(batch["noisy"])):
                filename, slice_index = batch["filename"][row], int(batch["slice_index"][row])
                acquisition, acceleration = labels[filename], int(batch["acceleration"][row])
                key = (filename, slice_index)
                if key not in spectra:
                    spectra.clear()  # both accelerations of a slice are consecutive
                    with h5py.File(dataset.root / filename, "r") as handle:
                        native = np.asarray(handle["kspace"][slice_index], dtype=np.complex64)
                        bounds = acquired_column_bounds(handle)
                    spectra[key], _ = acquisition_noise_spectrum(
                        native, bounds, crop, args.draws, generator, device)
                    first_visit = True
                else:
                    first_visit = False
                noise_raw = spectra[key]
                scale = float(batch["corruption_params"]["scale"][row])
                power_p_raw = 2.0 * batch["corruption_params"]["raw_spectral_power"][row].to(device).double()
                y1 = batch["noisy"][row].to(device)
                observed = fft2c(torch.complex(y1[0], y1[1])).abs().square().double()  # normalized
                normalized = torch.cat((observed[None], power_p_raw[None] / scale**2,
                                        noise_raw.double() / scale**2))
                unsampled = (batch["mask"][row].reshape(-1) < 0.5).to(device)
                values = normalized[:, :, unsampled].sum((1, 2)).cpu().numpy()
                for group in group_names(acquisition, acceleration):
                    held[group][filename] += values
                if first_visit:  # mask-independent summaries, once per slice, in raw units
                    raw = normalized * scale**2
                    corner[acquisition] += raw[:, corners].sum(1).cpu().numpy()
                    profile[acquisition] += raw.sum(1).cpu().numpy()
                    slices_per_label[acquisition] += 1
            if (index + 1) % 20 == 0:
                print(f"{index + 1}/{len(loader)} batches", flush=True)

    # 1. Agreement with the sweep's stored sums (same slices, masks and P).
    reference = sweep["stage1_reference"]
    worst = 0.0
    for group, values in reference.items():
        stored = dict(zip(values["volumes"], np.array(values["volume_sums"])))
        for filename, (signal, power_p, _, _) in held[group].items():
            worst = max(worst, abs(signal / stored[filename][2] - 1), abs(power_p / stored[filename][1] - 1))
    print(f"\nMax relative difference to the sweep's held-out |Y1|^2 and P sums: {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("The recomputed held-out sums do not match the sweep; slices or masks differ")

    # 2. Calibration on the held-out columns.
    groups = [name for name in ("all", "4x", "8x", "PD", "PD-FS", "PD 4x", "PD 8x", "PD-FS 4x", "PD-FS 8x")
              if name in held]
    summary = {}
    print("\nHeld-out columns: Step-A acquisition noise N vs the metric's 2P/a^2 (sums over all examples)")
    print(f"{'group':<10}{'N / 2P':>9}{'Nw / 2P':>9}{'|Y1|^2/N':>10}{'|Y1|^2/2P':>11}{'N/2P per volume':>18}")
    for group in groups:
        sums = np.array(list(held[group].values()))
        ratio_volumes = sums[:, 2] / sums[:, 1]
        total = sums.sum(0)
        summary[group] = {"noise_over_p": total[2] / total[1], "white_noise_over_p": total[3] / total[1],
                          "signal_over_noise": total[0] / total[2], "signal_over_p": total[0] / total[1],
                          "noise_over_p_volume_range": [ratio_volumes.min(), ratio_volumes.max()]}
        print(f"{group:<10}{total[2] / total[1]:>9.3f}{total[3] / total[1]:>9.3f}"
              f"{total[0] / total[2]:>10.3f}{total[0] / total[1]:>11.3f}"
              f"{ratio_volumes.min():>9.3f}-{ratio_volumes.max():.3f}")

    # 3. Model-free anchor in the cropped k-space corners.
    print(f"\nCropped k-space corners ({args.corner}x{args.corner} x 4), once per slice: "
          "|Y1|^2 relative to each noise term (true noise: >= 1, about 1 where the signal is negligible)")
    print(f"{'acquisition':<12}{'slices':>7}{'|Y1|^2/N':>10}{'|Y1|^2/Nw':>11}{'|Y1|^2/2P':>11}")
    corner_summary = {}
    for acquisition, (signal, power_p, noise, white) in sorted(corner.items()):
        corner_summary[acquisition] = {"signal_over_noise": signal / noise, "signal_over_white_noise": signal / white,
                                       "signal_over_p": signal / power_p}
        print(f"{acquisition:<12}{slices_per_label[acquisition]:>7}{signal / noise:>10.3f}"
              f"{signal / white:>11.3f}{signal / power_p:>11.3f}")

    # 4. Re-score stage 1 and stage 2 with N, from the sweep's per-volume error sums.
    rows = {(row["step"], row["weights"]): row for row in sweep["rows"]}
    wanted = [(sweep["best"]["step"], sweep["best"]["weights"])]
    for item in args.rows:
        step, weights = item.split(":")
        if (int(step), weights) not in rows:
            raise SystemExit(f"Row {item} is not in the sweep")
        wanted.append((int(step), weights))
    generator_np = np.random.default_rng(0)
    rescored = {}
    print("\nHeld-out NMSE re-scored with the Step-A noise N (metric's 2P/a^2 in brackets). "
          "s1 - s2 > 0: stage 2 lower; interval: paired volume bootstrap; last columns: s1 - s2 "
          "with the white model Nw and with 2P.")
    for step, weights in wanted:
        row = rows[(step, weights)]
        print(f"\nstage 2 = step {step} ({weights})")
        print(f"{'group':<10}{'stage 1':>18}{'stage 2':>18}{'s1 - s2 [95% CI]':>30}{'(e1-e2)/N':>11}"
              f"{'Nw: s1-s2':>11}{'2P: s1-s2':>11}")
        rescored[f"{step}:{weights}"] = {}
        for group in groups:
            files = reference[group]["volumes"]
            e1 = np.array(reference[group]["volume_sums"])[:, 0]
            e2 = np.array(row["groups"][group]["volume_sums"])[:, 0]
            signal = np.array([held[group][name][0] for name in files])
            power_p = np.array([held[group][name][1] for name in files])
            noise = np.array([held[group][name][2] for name in files])
            white = np.array([held[group][name][3] for name in files])
            picks = generator_np.integers(len(files), size=(BOOTSTRAP_DRAWS, len(files)))
            values = {}
            for label, term in (("acquisition_noise", noise), ("white_noise", white), ("metric_p", power_p)):
                stage1 = (e1.sum() - 2 * term.sum()) / (signal.sum() - term.sum())
                stage2 = (e2.sum() - term.sum()) / (signal.sum() - term.sum())
                values[label] = {"stage1": stage1, "stage2": stage2, "difference": stage1 - stage2,
                                 "ci95_volume_bootstrap": paired_interval(e1, e2, term, signal, picks)}
            values["raw_drop_over_noise"] = (e1.sum() - e2.sum()) / noise.sum()
            rescored[f"{step}:{weights}"][group] = values
            n, p = values["acquisition_noise"], values["metric_p"]
            low, high = n["ci95_volume_bootstrap"]
            print(f"{group:<10}{n['stage1']:>8.4f} [{p['stage1']:.4f}]{n['stage2']:>8.4f} [{p['stage2']:.4f}]"
                  f"{n['difference']:>+12.4f} [{low:+.4f}, {high:+.4f}]{values['raw_drop_over_noise']:>11.3f}"
                  f"{values['white_noise']['difference']:>+11.4f}{p['difference']:>+11.4f}")

    output = args.sweep_json.parent / f"noise_calibration_stride{stride}"
    report = {"sweep": str(args.sweep_json), "draws": args.draws, "corner": args.corner, "seed": args.seed,
              "max_relative_difference_to_sweep": worst, "heldout": summary, "corners": corner_summary,
              "rescored": rescored,
              "profile_by_column": {label: {"slices": slices_per_label[label],
                                            "mean_power_raw": (values / slices_per_label[label]).tolist(),
                                            "rows": ["|Y1|^2", "2P", "N", "Nw"]}
                                    for label, values in profile.items()}}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    plotted = plot(profile, slices_per_label, crop, output.with_suffix(".png"))
    print(f"\nWrote {output}.json" + (" and .png" if plotted else ""))


def plot(profile, counts, crop, path):
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        print("matplotlib unavailable; skipped the plot")
        return False
    labels = sorted(profile)
    figure = Figure(figsize=(5.2 * len(labels), 6.4), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, len(labels), squeeze=False, sharex=True)
    frequency = np.abs(np.arange(crop) - crop // 2)
    for column, label in enumerate(labels):
        mean = profile[label] / counts[label]
        # Fold +/- frequencies: average the two columns at each distance from the centre.
        folded = np.stack([np.bincount(frequency, weights=values) / np.bincount(frequency) for values in mean])
        distance = np.arange(folded.shape[1])
        top, bottom = axes[0, column], axes[1, column]
        for values, name, color in zip(folded, ("|Y1|^2 (observed)", "2P (metric's noise term)",
                                                "N (Step-A acquisition noise)", "Nw (Step-A level, white)"),
                                       ("black", "tab:red", "tab:blue", "tab:cyan")):
            top.plot(distance, values, color=color, linewidth=1.2, label=name)
        top.set_yscale("log")
        top.set_title(f"{label} ({counts[label]} slices): mean power per column", fontsize=9)
        bottom.plot(distance, folded[2] / folded[1], color="tab:purple", linewidth=1.2, label="N / 2P")
        bottom.plot(distance, folded[3] / folded[1], color="tab:cyan", linewidth=1.2, label="Nw / 2P")
        bottom.plot(distance, folded[0] / folded[2], color="black", linewidth=1.0, alpha=.6,
                    label="|Y1|^2 / N")
        bottom.axhline(1.0, color="gray", linewidth=0.8, linestyle="--")
        bottom.set_xlabel("phase-encoding distance from k-space centre (columns)", fontsize=8)
        bottom.set_ylim(0, 3)
        for axis in (top, bottom):
            axis.grid(alpha=.3)
            axis.tick_params(labelsize=7)
            axis.legend(fontsize=7)
    figure.suptitle("Noise spectrum on the cropped 320x320 grid: metric term 2P vs Step-A acquisition model",
                    fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, .95))
    figure.savefig(path, dpi=130)
    return True


if __name__ == "__main__":
    main()
