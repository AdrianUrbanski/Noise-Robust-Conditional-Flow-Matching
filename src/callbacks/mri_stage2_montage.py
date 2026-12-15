"""Fixed PD/PD-FS magnitude comparisons for conditional MRI stage two."""

from contextlib import nullcontext
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import torch
from torch.utils.data import default_collate

from src.callbacks.mri_montage import MRIMontageCallback, _batch_value, _errors
from src.datasets.mri_oracle_covariance import MRI_ORACLE_COVARIANCE_VERSION
from src.datasets.mri_oracle_covariance_cache import (
    MRIOracleCovarianceCache, refresh_batch_oracle_noise_metadata,
)


def select_pd_fatsat_batch(datamodule, previous_inputs_path: str | Path | None = None) -> dict:
    """Select one held-out PD and one PD-FS central slice at both mask factors.

    The original first PD slice is retained when available. Acquisitions come
    from the HDF5 attribute, never a filename guess. Selection only considers
    validation volumes and uses the validation dataset's deterministic masks.
    """
    datamodule.setup("fit")
    dataset = datamodule.val_dataset
    preferred = None
    if previous_inputs_path is not None and Path(previous_inputs_path).exists():
        previous = torch.load(previous_inputs_path, map_location="cpu", weights_only=True)
        preferred = (str(_batch_value(previous, "filename", 0)),
                     int(_batch_value(previous, "slice_index", 0)))

    acquisitions = []
    for volume in dataset.volumes:
        with h5py.File(dataset.root / volume["filename"], "r") as handle:
            acquisition = handle.attrs.get("acquisition", "")
        if isinstance(acquisition, bytes):
            acquisition = acquisition.decode("utf-8")
        acquisitions.append(str(acquisition))
    pd_indices = [i for i, name in enumerate(acquisitions) if name == "CORPD_FBK"]
    fs_indices = [i for i, name in enumerate(acquisitions) if name == "CORPDFS_FBK"]
    if not pd_indices or not fs_indices:
        raise ValueError("MRI stage-2 montage requires held-out CORPD_FBK and CORPDFS_FBK volumes.")

    pd_index = pd_indices[0]
    pd_slice = dataset.volumes[pd_index]["num_slices"] // 2
    if preferred is not None:
        for index in pd_indices:
            if dataset.volumes[index]["filename"] == preferred[0]:
                pd_index, pd_slice = index, preferred[1]
                if not 0 <= pd_slice < dataset.volumes[index]["num_slices"]:
                    raise ValueError("The saved PD slice is outside its validation volume.")
                break
    fs_index = fs_indices[0]
    fs_slice = dataset.volumes[fs_index]["num_slices"] // 2
    offsets = np.cumsum([0] + [volume["num_slices"] for volume in dataset.volumes])
    items = []
    for volume_index, slice_index, label in ((pd_index, pd_slice, "PD"),
                                              (fs_index, fs_slice, "PD-FS")):
        example_index = int(offsets[volume_index]) + slice_index
        for factor_index in range(len(dataset.accelerations)):
            item = dataset[example_index * len(dataset.accelerations) + factor_index]
            item["acquisition"] = acquisitions[volume_index]
            item["acquisition_label"] = label
            items.append(item)
    return default_collate(items)


def save_mri_stage2_montage(
    batch: dict,
    noisy_endpoint: torch.Tensor,
    clean_endpoint: torch.Tensor,
    output_path: str | Path,
    *,
    step: int,
    num_steps: int = 30,
    seed: int = 42,
    use_ema: bool = False,
    cutoff: float = 0.95,
    solver: str = "heun",
    tolerance: float | None = None,
) -> dict:
    """Compare same-trajectory endpoint estimates against acquired noisy Y1.

    No clean target exists for these scans: the fully sampled panel and all
    reported reference errors include acquisition noise. The clean panel is
    the model's approximate X1, not a measured noise-free ground truth.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    target, condition, noisy_endpoint, clean_endpoint = (
        tensor.detach().float().cpu()
        for tensor in (batch["noisy"], batch["condition"], noisy_endpoint, clean_endpoint)
    )
    if target.ndim != 4 or target.shape[1] != 2:
        raise ValueError("MRI montage expects [batch, real/imaginary channels, height, width].")
    if any(tensor.shape != target.shape for tensor in (condition, noisy_endpoint, clean_endpoint)):
        raise ValueError("MRI montage target, condition, and endpoint shapes must match.")
    if not all(torch.isfinite(tensor).all() for tensor in (target, condition, noisy_endpoint, clean_endpoint)):
        raise ValueError("MRI montage received nonfinite images.")
    if not 0 < cutoff < 1:
        raise ValueError("Endpoint cutoff must be strictly between zero and one.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = target.shape[0]
    weights = "EMA" if use_ema else "current"
    figure_height = 3.3 * rows + 1.2
    figure = Figure(figsize=(13.6, figure_height), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, 4, squeeze=False)
    records = []
    for row in range(rows):
        images = [condition[row], noisy_endpoint[row], clean_endpoint[row], target[row]]
        magnitudes = [torch.linalg.vector_norm(tensor, dim=0).numpy() for tensor in images]
        display_max = max(float(np.quantile(magnitudes[-1], 0.995)), 1e-12)
        acceleration = int(_batch_value(batch, "acceleration", row, 0))
        filename = str(_batch_value(batch, "filename", row, "unknown"))
        slice_index = int(_batch_value(batch, "slice_index", row, row))
        sigma = float(_batch_value(batch, "sigma", row, 0.0))
        label = str(_batch_value(batch, "acquisition_label", row, "unknown"))
        errors = [_errors(tensor, target[row]) for tensor in images[:-1]]
        for col, magnitude in enumerate(magnitudes):
            axis = axes[row, col]
            axis.imshow(magnitude, cmap="gray", vmin=0, vmax=display_max, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row == 0:
                axis.set_title([
                    "Zero-filled\nreconstruction",
                    "Frozen stage 1\napproximate noisy Y1",
                    "Stage 2\napproximate clean X1",
                    "Fully sampled Y1\n(noisy target)",
                ][col], fontsize=11, pad=12)
            if col < 3:
                axis.set_xlabel(f"NMSE vs noisy Y1: {errors[col]['magnitude_nmse']:.4f}", fontsize=9)
        axes[row, 0].set_ylabel(
            f"{label} | {acceleration}x | slice {slice_index}\nsigma = {sigma:.3g}", fontsize=10)
        axes[row, 3].set_xlabel(filename, fontsize=7)
        records.append({
            "filename": filename,
            "slice_index": slice_index,
            "acquisition": str(_batch_value(batch, "acquisition", row, "unknown")),
            "acquisition_label": label,
            "acceleration": acceleration,
            "center_fraction": float(_batch_value(batch, "center_fraction", row, 0.0)),
            "sigma_normalized": sigma,
            "noise_estimator": _batch_value(batch, "noise_estimator", row),
            "sigma_image_raw": _batch_value(batch, "sigma_image_raw", row),
            "normalization_scale": float(_batch_value(batch, "scale", row, 1.0)),
            "display_magnitude_min": 0.0,
            "display_magnitude_max": display_max,
            "zf_vs_noisy_target": errors[0],
            "stage1_vs_noisy_target": errors[1],
            "stage2_vs_noisy_target": errors[2],
            "complex_correction_rms": float((clean_endpoint[row] - noisy_endpoint[row]).square().mean().sqrt()),
        })
    integration = (f"dopri5 (tol={tolerance:g})" if solver == "dopri5"
                   else f"{num_steps - 1} {solver.capitalize()} steps")
    figure.suptitle(
        f"Complex MRI stage 2 | step {step:,} | {weights} auxiliary weights | {integration} to t={cutoff:g} + endpoint estimate\n"
        "Magnitude; same-trajectory endpoint estimates; shared grayscale per row; acquired target contains noise",
        fontsize=11, y=1 - 0.12 / figure_height)
    figure.subplots_adjust(left=0.085, right=0.99, top=1 - 1.2 / figure_height, bottom=0.03,
                           wspace=0.04, hspace=0.15)
    figure.savefig(output_path, dpi=125, facecolor="white")
    figure.clear()
    metrics = {
        "stage": 2,
        "step": int(step),
        "weights": weights,
        "solver": solver,
        **({"tolerance": tolerance} if solver == "dopri5" else
           {"num_steps": num_steps, "dense_integration_steps": num_steps - 1}),
        "seed": seed,
        "cutoff": cutoff,
        "endpoint_approximation": {"noisy": "y_t + (1-t) v(y_t,t,ZF)",
                                   "clean": "y_t + (1-t) v(y_t,t,ZF) + t g(y_t,t,ZF)"},
        "reference": "fully sampled noisy Y1; no clean ground truth is available",
        "display": "[0, target magnitude 99.5th percentile], identical for all four panels in each row",
        "examples": records,
    }
    output_path.with_suffix(".json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


def generate_mri_stage2_endpoints(
    model,
    batch: dict,
    *,
    num_steps: int = 30,
    seed: int = 42,
    use_ema: bool = False,
    generation_batch_size: int = 2,
    precision_context=None,
    solver: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return approximate noisy and clean endpoints from identical flow paths, on the CPU.

    Minibatch ``i`` (starting at row ``start``) uses seed ``seed + start``.
    """
    if generation_batch_size < 1:
        raise ValueError("generation_batch_size must be positive.")
    if use_ema and not getattr(model, "_aux_ema_weights", None):
        raise ValueError("EMA montage requested, but auxiliary EMA weights are unavailable.")
    solver = model.sample_method if solver is None else solver
    was_training = model.training
    noisy, clean = [], []
    try:
        model.eval()
        with torch.inference_mode(), precision_context or nullcontext():
            for start in range(0, len(batch["condition"]), generation_batch_size):
                condition = batch["condition"][start:start + generation_batch_size].to(model.device)
                components = model.generate_components(
                    condition=condition, n_steps=num_steps, solver=solver, seed=seed + start,
                    use_ema=use_ema,
                )
                noisy.append(components["noisy_endpoint"].detach().float().cpu())
                clean.append(components["clean_endpoint"].detach().float().cpu())
    finally:
        model.train(was_training)
    return torch.cat(noisy), torch.cat(clean)


def generate_mri_stage2_montage(
    model,
    batch: dict,
    output_path: str | Path,
    *,
    step: int,
    num_steps: int = 30,
    seed: int = 42,
    use_ema: bool = False,
    generation_batch_size: int = 2,
    precision_context=None,
    solver: str | None = None,
) -> dict:
    """Render approximate noisy and clean endpoints from identical flow paths."""
    solver = model.sample_method if solver is None else solver
    noisy, clean = generate_mri_stage2_endpoints(
        model, batch, num_steps=num_steps, seed=seed, use_ema=use_ema,
        generation_batch_size=generation_batch_size, precision_context=precision_context, solver=solver)
    return save_mri_stage2_montage(
        batch, noisy, clean, output_path, step=step,
        num_steps=num_steps, seed=seed, use_ema=use_ema,
        cutoff=float(getattr(model, "sample_t_cutoff", 0.95)),
        solver=solver, tolerance=model.sample_atol if solver == "dopri5" else None,
    )


PAPER_PANEL_KINDS = ("zf", "cfm", "nrcfm")
PAPER_PANEL_TITLES = ("Zero-filled", "CFM", "NR-CFM")


def save_mri_paper_figure(
    batch: dict,
    noisy_endpoint: torch.Tensor,
    clean_endpoint: torch.Tensor,
    output_path: str | Path,
    *,
    panels_dir: str | Path | None = None,
    display_quantile: float = 0.995,
) -> dict:
    """Write the paper's fastMRI figure: one row per slice, then per acceleration
    zero-filled | CFM | NR-CFM, then the fully sampled noisy target once per row.

    Batch rows must be grouped by slice, with the same accelerations in the same
    order for every slice (as built by ``plot_mri_stage2_diffuserecon.py``).
    Magnitudes are shown in raw acquisition units, so one gray scale per row,
    ``[0, display_quantile of the target magnitude]``, covers both accelerations
    (the montage's per-row display range). The target does not depend on the
    acceleration; this is checked. If ``panels_dir`` is given, every panel is
    also written there as an 8-bit grayscale PNG at native resolution, named
    ``<slice>_<acceleration>x_<kind>.png`` with slice ``pd``/``pdfs`` and kind
    ``zf``/``cfm``/``nrcfm``; the target is ``<slice>_<first acceleration>x_target.png``.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    import matplotlib
    from PIL import Image

    target, condition, noisy_endpoint, clean_endpoint = (
        tensor.detach().float().cpu()
        for tensor in (batch["noisy"], batch["condition"], noisy_endpoint, clean_endpoint)
    )
    if target.ndim != 4 or target.shape[1] != 2:
        raise ValueError("MRI figure expects [batch, real/imaginary channels, height, width].")
    if any(tensor.shape != target.shape for tensor in (condition, noisy_endpoint, clean_endpoint)):
        raise ValueError("MRI figure target, condition, and endpoint shapes must match.")

    # Group rows by slice, keeping first-appearance order.
    slices: dict[tuple, list[int]] = {}
    for row in range(target.shape[0]):
        key = (str(_batch_value(batch, "acquisition_label", row, "unknown")),
               str(_batch_value(batch, "filename", row, "unknown")),
               int(_batch_value(batch, "slice_index", row, -1)))
        slices.setdefault(key, []).append(row)
    accelerations = [int(_batch_value(batch, "acceleration", row)) for row in next(iter(slices.values()))]
    for rows in slices.values():
        if [int(_batch_value(batch, "acceleration", row)) for row in rows] != accelerations:
            raise ValueError("Every slice needs the same accelerations, in the same order.")

    def raw_magnitude(tensor, row):
        scale = float(_batch_value(batch, "scale", row, 1.0))
        return torch.linalg.vector_norm(tensor[row], dim=0).numpy() * scale

    grid, labels, display_max = [], [], []
    for (label, filename, slice_index), rows in slices.items():
        target_raw = raw_magnitude(target, rows[0])
        for row in rows[1:]:
            if not np.allclose(raw_magnitude(target, row), target_raw, rtol=1e-4,
                               atol=1e-6 * float(target_raw.max())):
                raise ValueError(f"The target of {filename} slice {slice_index} differs between accelerations.")
        panels = []
        for row in rows:
            panels += [raw_magnitude(tensor, row) for tensor in (condition, noisy_endpoint, clean_endpoint)]
        grid.append(panels + [target_raw])
        labels.append(label)
        display_max.append(max(float(np.quantile(target_raw, display_quantile)), 1e-12))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows, n_groups = len(grid), len(accelerations)
    gap = 0.12  # spacer between groups, in panel widths
    width_ratios = []
    for _ in range(n_groups):
        width_ratios += [1, 1, 1, gap]
    width_ratios += [1]
    panel_inches = 1.0
    left, right, top, bottom = 0.6, 0.05, 0.6, 0.05  # margins in inches
    fig_width = left + right + panel_inches * sum(width_ratios)
    fig_height = top + bottom + panel_inches * n_rows
    figure = Figure(figsize=(fig_width, fig_height), facecolor="white")
    FigureCanvasAgg(figure)
    spec = figure.add_gridspec(
        n_rows, len(width_ratios), width_ratios=width_ratios, wspace=0.03, hspace=0.03,
        left=left / fig_width, right=1 - right / fig_width,
        top=1 - top / fig_height, bottom=bottom / fig_height)
    columns = [g * 4 + k for g in range(n_groups) for k in range(3)] + [n_groups * 4]
    titles = [title for _ in range(n_groups) for title in PAPER_PANEL_TITLES] + ["Target"]
    axes = [[figure.add_subplot(spec[r, c]) for c in columns] for r in range(n_rows)]
    for r, panels in enumerate(grid):
        for c, magnitude in enumerate(panels):
            axis = axes[r][c]
            axis.imshow(magnitude, cmap="gray", vmin=0, vmax=display_max[r], interpolation="none")
            axis.set_axis_off()
            if r == 0:
                axis.set_title(titles[c], fontsize=9, pad=3)
        box = axes[r][0].get_position()
        figure.text(box.x0 - 0.08 / fig_width, (box.y0 + box.y1) / 2, labels[r],
                    ha="right", va="center", fontsize=9)
    line_y = axes[0][0].get_position().y1 + 0.24 / fig_height
    for g, acceleration in enumerate(accelerations):
        x0 = axes[0][3 * g].get_position().x0
        x1 = axes[0][3 * g + 2].get_position().x1
        figure.add_artist(Line2D([x0, x1], [line_y, line_y], transform=figure.transFigure,
                                 color="black", linewidth=0.6))
        figure.text((x0 + x1) / 2, line_y + 0.04 / fig_height, f"{acceleration}$\\times$",
                    ha="center", va="bottom", fontsize=9)
    # Keep each panel a separate, unresampled image in the SVG.
    with matplotlib.rc_context({"image.composite_image": False, "svg.fonttype": "none"}):
        figure.savefig(output_path, facecolor="white")
    figure.clear()

    names = []
    for (label, _, _), panels, vmax in zip(slices, grid, display_max):
        slug = label.lower().replace("-", "")
        names.append([f"{slug}_{a}x_{kind}" for a in accelerations for kind in PAPER_PANEL_KINDS]
                     + [f"{slug}_{accelerations[0]}x_target"])
        if panels_dir is not None:
            panels_dir = Path(panels_dir)
            panels_dir.mkdir(parents=True, exist_ok=True)
            for name, magnitude in zip(names[-1], panels):
                pixels = np.clip(magnitude / vmax, 0, 1) * 255
                Image.fromarray(np.round(pixels).astype(np.uint8), mode="L").save(panels_dir / f"{name}.png")
    return {
        "accelerations": accelerations,
        "slices": [{"acquisition_label": label, "filename": filename, "slice_index": slice_index,
                    "display_magnitude_max_raw": vmax, "panels": panel_names}
                   for (label, filename, slice_index), vmax, panel_names in zip(slices, display_max, names)],
    }


class MRIStage2MontageCallback(MRIMontageCallback):
    """Render explicit current/EMA comparisons on fixed held-out PD/PD-FS inputs."""

    def __init__(self, output_dir: str, *, stage1_inputs_path: str | Path | None = None,
                 weights: str = "both", **kwargs):
        if weights not in {"current", "ema", "both"}:
            raise ValueError("MRI stage-2 montage weights must be 'current', 'ema', or 'both'.")
        super().__init__(output_dir, **kwargs)
        self.stage1_inputs_path = stage1_inputs_path
        self.weights = weights
        self._oracle_metadata_validated = False

    def _render(self, trainer, pl_module, step: int) -> None:
        if self.weights in {"ema", "both"} and not getattr(pl_module, "_aux_ema_weights", None):
            raise ValueError("EMA montage requested, but auxiliary EMA weights are unavailable.")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        inputs_path = self.output_dir / "fixed_inputs.pt"
        save_inputs = False
        if self._fixed_batch is None:
            if inputs_path.exists():
                self._fixed_batch = torch.load(inputs_path, map_location="cpu", weights_only=True)
            else:
                self._fixed_batch = select_pd_fatsat_batch(trainer.datamodule, self.stage1_inputs_path)
                save_inputs = True
        labels = set(self._fixed_batch.get("acquisition_label", []))
        if labels != {"PD", "PD-FS"}:
            raise ValueError("Saved stage-2 montage inputs must contain both labeled PD and PD-FS examples.")
        versions = self._fixed_batch.get("noise_estimator", [])
        dataset_kwargs = getattr(getattr(trainer, "datamodule", None), "dataset_kwargs", {})
        if not self._oracle_metadata_validated or len(versions) != len(self._fixed_batch["noisy"]) or any(
            version != MRI_ORACLE_COVARIANCE_VERSION for version in versions
        ):
            cache = MRIOracleCovarianceCache(
                dataset_kwargs["oracle_covariance_cache_dir"],
                crop_size=self._fixed_batch["noisy"].shape[-1],
                expected_primary_checkpoint=dataset_kwargs.get("expected_primary_checkpoint"))
            self._fixed_batch = refresh_batch_oracle_noise_metadata(
                self._fixed_batch, trainer.datamodule.root, cache)
            self._oracle_metadata_validated = True
            save_inputs = True
        if save_inputs:
            temporary_path = inputs_path.with_suffix(".tmp")
            torch.save(self._fixed_batch, temporary_path)
            temporary_path.replace(inputs_path)
        # Keep the selected weight type stable throughout training. In paired
        # mode both renders use identical inputs, per-minibatch seeds and solver
        # settings; the inherited EMA age threshold does not select weights.
        selected = ("current", "ema") if self.weights == "both" else (self.weights,)
        outputs = {}
        for weights in selected:
            output_path = self.output_dir / f"step_{step:09d}_{weights}.png"
            generate_mri_stage2_montage(
                pl_module, self._fixed_batch, output_path, step=step,
                num_steps=self.num_steps, seed=self.seed, use_ema=weights == "ema",
                generation_batch_size=self.generation_batch_size,
                precision_context=trainer.precision_plugin.forward_context(),
            )
            outputs[weights] = output_path
            print(f"MRI stage-2 {weights} montage written: {output_path}", flush=True)
        aliases = {f"latest_{weights}": path for weights, path in outputs.items()}
        aliases["latest"] = outputs["current"] if "current" in outputs else outputs["ema"]
        for stem, output_path in aliases.items():
            for extension in (".png", ".json"):
                latest_path = self.output_dir / f"{stem}{extension}"
                temporary_path = latest_path.with_suffix(f"{extension}.tmp")
                shutil.copyfile(output_path.with_suffix(extension), temporary_path)
                temporary_path.replace(latest_path)
