"""Fixed held-out magnitude comparisons for complex MRI stage-1 training."""

import json
import math
import shutil
from contextlib import nullcontext
from pathlib import Path

import lightning as L
import numpy as np
import torch



def _batch_value(batch: dict, name: str, index: int, default=None):
    value = batch.get(name)
    if value is None:
        return default
    value = value[index]
    return value.item() if isinstance(value, torch.Tensor) and value.numel() == 1 else value


def _errors(image: torch.Tensor, target: torch.Tensor) -> dict:
    image, target = image.double(), target.double()
    image_mag = torch.linalg.vector_norm(image, dim=0)
    target_mag = torch.linalg.vector_norm(target, dim=0)
    mse = (image_mag - target_mag).square().mean().item()
    peak = target_mag.max().item()
    return {
        "complex_nmse": (
            (image - target).square().sum() / target.square().sum().clamp_min(1e-30)
        ).item(),
        "magnitude_nmse": (
            (image_mag - target_mag).square().sum() / target_mag.square().sum().clamp_min(1e-30)
        ).item(),
        "magnitude_rmse": math.sqrt(mse),
        # JSON null denotes the infinite PSNR of an exact match (or a zero peak).
        "magnitude_psnr_db": 10 * math.log10(peak * peak / mse) if mse > 0 and peak > 0 else None,
    }


def save_mri_montage(
    batch: dict,
    reconstruction: torch.Tensor,
    output_path: str | Path,
    *,
    step: int,
    num_steps: int = 30,
    seed: int = 42,
    use_ema: bool = False,
) -> dict:
    """Save grayscale panels with one target-derived display range per row.

    Metrics compare against the *noisy* fully sampled complex target. They are
    reconstruction diagnostics, not an estimate of clean-image denoising quality.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    target = batch["noisy"].detach().float().cpu()
    condition = batch["condition"].detach().float().cpu()
    reconstruction = reconstruction.detach().float().cpu()
    if target.shape != condition.shape or target.shape != reconstruction.shape:
        raise ValueError("MRI target, ZF condition, and reconstruction must have matching shapes.")
    if target.ndim != 4 or target.shape[1] != 2:
        raise ValueError("MRI montage expects [batch, real/imaginary channels, height, width].")
    if not all(torch.isfinite(tensor).all() for tensor in (target, condition, reconstruction)):
        raise ValueError("MRI montage received nonfinite images.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = target.shape[0]
    weights = "EMA" if use_ema else "current"
    figure_height = 3.3 * rows + 1.2
    figure = Figure(figsize=(10.2, figure_height), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, 3, squeeze=False)
    records = []
    for row in range(rows):
        images = [condition[row], reconstruction[row], target[row]]
        magnitudes = [torch.linalg.vector_norm(tensor, dim=0).numpy() for tensor in images]
        # A shared target-derived scale makes over/under-bright reconstructions
        # visible, instead of hiding amplitude errors with independent stretching.
        display_max = max(float(np.quantile(magnitudes[2], 0.995)), 1e-12)
        acceleration = int(_batch_value(batch, "acceleration", row, 0))
        filename = str(_batch_value(batch, "filename", row, "unknown"))
        slice_index = int(_batch_value(batch, "slice_index", row, row))
        zf_errors = _errors(condition[row], target[row])
        reconstruction_errors = _errors(reconstruction[row], target[row])
        for col, magnitude in enumerate(magnitudes):
            axis = axes[row, col]
            axis.imshow(magnitude, cmap="gray", vmin=0, vmax=display_max, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row == 0:
                axis.set_title(
                    ["Zero-filled\nreconstruction", "Stage 1 reconstruction\n(noisy sample)", "Fully sampled Y1\n(noisy target)"][col],
                    fontsize=11,
                    pad=12,
                )
        axes[row, 0].set_ylabel(f"{acceleration}x | slice {slice_index}", fontsize=10)
        axes[row, 0].set_xlabel(f"Magnitude NMSE: {zf_errors['magnitude_nmse']:.4f}", fontsize=9)
        axes[row, 1].set_xlabel(f"Magnitude NMSE: {reconstruction_errors['magnitude_nmse']:.4f}", fontsize=9)
        axes[row, 2].set_xlabel(filename, fontsize=7)
        records.append({
            "filename": filename,
            "slice_index": slice_index,
            "acceleration": acceleration,
            "center_fraction": float(_batch_value(batch, "center_fraction", row, 0.0)),
            "normalization_scale": float(_batch_value(batch, "scale", row, 1.0)),
            "display_magnitude_min": 0.0,
            "display_magnitude_max": display_max,
            "zf_vs_noisy_target": zf_errors,
            "stage1_vs_noisy_target": reconstruction_errors,
        })
    figure.suptitle(
        f"Complex MRI | step {step:,} | {weights} weights | {num_steps} Heun steps\n"
        "Magnitude; shared grayscale range within each row; target includes acquisition noise",
        fontsize=11,
        y=1 - 0.12 / figure_height,
    )
    figure.subplots_adjust(left=0.10, right=0.99, top=1 - 1.2 / figure_height, bottom=0.03,
                           wspace=0.04, hspace=0.15)
    figure.savefig(output_path, dpi=125, facecolor="white")
    figure.clear()
    metrics = {
        "step": int(step),
        "weights": weights,
        "solver": "heun",
        "num_steps": num_steps,
        "seed": seed,
        "reference": "fully sampled noisy Y1; no clean ground truth is available",
        "display": "[0, target magnitude 99.5th percentile], identical for all three panels in each row",
        "examples": records,
    }
    output_path.with_suffix(".json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


def generate_mri_montage(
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
) -> dict:
    """Generate reproducible conditional samples while preserving training mode."""
    was_training = model.training
    reconstructions = []
    try:
        model.eval()
        with torch.inference_mode(), precision_context or nullcontext():
            for start in range(0, len(batch["condition"]), generation_batch_size):
                condition = batch["condition"][start:start + generation_batch_size].to(model.device)
                samples = model.generate(
                    condition=condition,
                    n_steps=num_steps,
                    solver="heun",
                    seed=seed + start,
                    use_ema=use_ema,
                )
                reconstructions.append(samples.detach().float().cpu())
        return save_mri_montage(
            batch, torch.cat(reconstructions), output_path,
            step=step, num_steps=num_steps, seed=seed, use_ema=use_ema,
        )
    finally:
        model.train(was_training)


class MRIMontageCallback(L.Callback):
    """Rank-zero PNG/JSON diagnostics, with all DDP workers synchronized.

    Fixed validation inputs are persisted once so resumed training and later
    expansion of the source dataset retain exactly the same visual examples.
    """

    run_dir_relative = True  # `output_dir` is a sub-directory of the run (see src.utils.trainer.bind_run_dir)

    def __init__(
        self,
        output_dir: str,
        first_step: int = 100,
        every_n_steps: int = 1000,
        num_slices: int = 2,
        num_steps: int = 30,
        seed: int = 42,
        generation_batch_size: int = 2,
        ema_start_step: int = 5000,
    ):
        super().__init__()
        if min(first_step, every_n_steps, num_slices, num_steps, generation_batch_size) <= 0:
            raise ValueError("MRI montage step intervals and batch sizes must be positive.")
        self.output_dir = Path(output_dir)
        self.first_step = first_step
        self.every_n_steps = every_n_steps
        self.num_slices = num_slices
        self.num_steps = num_steps
        self.seed = seed
        self.generation_batch_size = generation_batch_size
        self.ema_start_step = ema_start_step
        self._last_step = -1
        self._fixed_batch = None

    def state_dict(self) -> dict:
        return {"last_step": self._last_step}

    def load_state_dict(self, state_dict: dict) -> None:
        self._last_step = state_dict.get("last_step", -1)

    def _render(self, trainer, pl_module, step: int) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        inputs_path = self.output_dir / "fixed_inputs.pt"
        save_inputs = False
        if self._fixed_batch is None:
            if inputs_path.exists():
                self._fixed_batch = torch.load(inputs_path, map_location="cpu", weights_only=True)
            else:
                self._fixed_batch = trainer.datamodule.montage_batch(num_slices=self.num_slices)
                save_inputs = True
        if save_inputs:
            temporary_path = inputs_path.with_suffix(".tmp")
            torch.save(self._fixed_batch, temporary_path)
            temporary_path.replace(inputs_path)
        use_ema = step >= self.ema_start_step and getattr(pl_module, "_ema_weights", None) is not None
        output_path = self.output_dir / f"step_{step:09d}.png"
        generate_mri_montage(
            pl_module, self._fixed_batch, output_path, step=step,
            num_steps=self.num_steps, seed=self.seed, use_ema=use_ema,
            generation_batch_size=self.generation_batch_size,
            precision_context=trainer.precision_plugin.forward_context(),
        )
        for extension in (".png", ".json"):
            latest_path = self.output_dir / f"latest{extension}"
            temporary_path = latest_path.with_suffix(f"{extension}.tmp")
            shutil.copyfile(output_path.with_suffix(extension), temporary_path)
            temporary_path.replace(latest_path)
        print(f"MRI montage written: {output_path}", flush=True)

    def _synchronized_render(self, trainer, pl_module, step: int) -> None:
        # Calling a rank-zero-only model forward through the bare Lightning
        # module avoids DDP collectives. Other ranks wait until sampling ends.
        trainer.strategy.barrier("mri_montage_start")
        error_message = None
        original_error = None
        if trainer.is_global_zero:
            try:
                self._render(trainer, pl_module, step)
            except Exception as error:
                original_error = error
                error_message = f"{type(error).__name__}: {error}"
        # Broadcast failures too, so a plotting error does not leave peer ranks
        # training while rank zero exits and eventually deadlock in all-reduce.
        error_message = trainer.strategy.broadcast(error_message, src=0)
        trainer.strategy.barrier("mri_montage_end")
        if error_message is not None:
            raise RuntimeError(f"MRI montage failed at step {step}: {error_message}") from original_error
        self._last_step = step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step <= self._last_step or step == 0:
            return
        if step == self.first_step or step % self.every_n_steps == 0:
            self._synchronized_render(trainer, pl_module, step)

    def on_train_end(self, trainer, pl_module):
        if trainer.global_step > 0 and trainer.global_step != self._last_step:
            self._synchronized_render(trainer, pl_module, trainer.global_step)
