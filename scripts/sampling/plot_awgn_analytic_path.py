"""Plot the sampling trajectory of AnalyticCorrectionCFMModel or AuxCorrectionCFMModel at fixed snapshots.

Rows: y_t  |  x_t_hat  |  x1_hat
Columns: fixed snapshot timestamps [0.25, 0.5, 0.75, 0.95, 0.98, 0.99]

Schedule: 200 uniform steps from t=0 to t=1 (linspace).
No t_cutoff, so the near-t=1 degradation (1/(1-t) blowup) is visible.

Usage:
    python scripts/sampling/plot_awgn_analytic_path.py <run_name> [OPTIONS]

Examples:
    python scripts/sampling/plot_awgn_analytic_path.py my_run --num_images 4
    python scripts/sampling/plot_awgn_analytic_path.py my_run \\
        --config_file src/config/lsun/awgn_analytic.py
"""

from pathlib import Path

import click
import fiddle as fdl
import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.analytic_correction_cfm import AnalyticCorrectionCFMModel
from src.models.aux_correction_cfm import AuxCorrectionCFMModel
from src.utils.config import get_run_config, parse_fiddle_config

SNAPSHOT_TS = [0.25, 0.5, 0.75, 0.95, 0.975, 0.995]
N_STEPS = 200

SCHEDULE = torch.linspace(0.0, 1.0, N_STEPS + 1, dtype=torch.float64)

# Pre-compute snap→step mapping (snapshot timestamps are exact multiples of 1/N_STEPS)
_SNAP_STEP_MAP: dict[int, float] = {
    round(t * N_STEPS): t for t in SNAPSHOT_TS
}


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


def to_hwc_uint8(img: torch.Tensor) -> np.ndarray:
    """Convert (C,H,W) tensor in [-1,1] to (H,W,C) uint8 numpy array."""
    return img.clamp(-1, 1).add(1).div(2).mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()


@torch.no_grad()
def collect_trajectory(model) -> dict[float, dict]:
    """Run one sample on the fixed schedule and capture snapshots at SNAPSHOT_TS."""
    ts = SCHEDULE.to(model.device).float()
    n_steps = len(ts) - 1

    y = torch.randn(1, *model.image_shape, device=model.device)
    records: dict[float, dict] = {}

    for i in range(n_steps):
        t = ts[i].expand(1)
        t_next = ts[i + 1].expand(1)
        dt = float((ts[i + 1] - ts[i]).item())
        tb = t.view(-1, 1, 1, 1)

        v1 = model._predict_velocity(y, t)
        g1 = model._compute_correction(y, t, v1)

        x_t_hat = y + (tb ** 2) * g1
        x1_proposed = x_t_hat + (1.0 - tb) * (v1 + tb * g1)

        if i in _SNAP_STEP_MAP:
            records[_SNAP_STEP_MAP[i]] = {
                "y": y[0].cpu(),
                "x_t_hat": x_t_hat[0].cpu(),
                "x1_hat": x1_proposed[0].cpu(),
            }

        if model.sample_method == "heun":
            y_pred = y + dt * v1
            v2 = model._predict_velocity(y_pred, t_next)
            y = y + (dt / 2.0) * (v1 + v2)
        else:
            y = y + dt * v1

    return records


IMAGE_ROWS = [
    "y",
    "x_t_hat",
    "x1_hat",
    ]
IMAGE_LABELS = [
    "$y_t$",
    r"$\hat{x}_t$",
    r"$\hat{x}_1$",
]


def save_path_plot(records: dict[float, dict], run_name: str, out_path: Path):
    n_rows = len(IMAGE_ROWS)
    cols = len(SNAPSHOT_TS)

    fig, axes = plt.subplots(n_rows, cols, figsize=(cols * 1.8, n_rows * 2.2))
    fig.suptitle(f"Sampling trajectory — {run_name}", fontsize=14, y=1.01)

    for col, t_val in enumerate(SNAPSHOT_TS):
        rec = records[t_val]
        for row, key in enumerate(IMAGE_ROWS):
            ax = axes[row, col]
            ax.imshow(to_hwc_uint8(rec[key]))
            ax.axis("off")
            if row == 0:
                ax.set_title(f"t={t_val}", fontsize=24)

    # ax.axis("off") disables set_ylabel, so use text() in axes coordinates instead
    for row, label in enumerate(IMAGE_LABELS):
        axes[row, 0].text(
            -0.08, 0.5, label,
            transform=axes[row, 0].transAxes,
            fontsize=24, ha="right", va="center", rotation=0,
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


@click.command()
@click.argument("run_name")
@click.option("--config_file", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--num_images", default=4, show_default=True, help="Number of path plots to generate.")
@click.option("--output_dir", default=None, help="Directory to save images [default: outputs/<run_name>].")
@click.option("--seed", default=0, type=int, show_default=True)
def main(run_name, config_file, num_images, output_dir, seed):
    """Plot y_t / x_t_hat / x1_hat at fixed snapshot timestamps, one SVG per sample."""
    fabric = L.Fabric(accelerator="auto")
    print(f"Using device: {fabric.device}")

    if config_file:
        print(f"Loading config from: {config_file}")
        cfg = parse_fiddle_config(config_file)
    else:
        print(f"Loading config for run: {run_name}")
        cfg = get_run_config(run_name)

    model = fdl.build(cfg.model)
    if not isinstance(model, (AnalyticCorrectionCFMModel, AuxCorrectionCFMModel)):
        raise TypeError(
            f"Expected AnalyticCorrectionCFMModel or AuxCorrectionCFMModel, got {type(model).__name__}"
        )

    log_dir = Path("logs") / run_name
    ckpt_path = find_checkpoint(log_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found in {log_dir}")
    print(f"Loading checkpoint: {ckpt_path}")
    load_checkpoint(model, str(ckpt_path))

    model = fabric.setup_module(model)

    out_dir = Path(output_dir) if output_dir else Path("outputs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {num_images} path plots (schedule: {N_STEPS} steps, {len(SNAPSHOT_TS)} snapshots)...")
    print(f"Snapshots at t = {SNAPSHOT_TS}")

    torch.manual_seed(seed)
    model.eval()
    with model._use_ema_weights():
        for idx in range(num_images):
            records = collect_trajectory(model)
            out_path = out_dir / f"{idx:05d}_path.svg"
            save_path_plot(records, run_name, out_path)
            print(f"  Saved {idx + 1}/{num_images}: {out_path}")

    print(f"Done. Saved {num_images} path plots to: {out_dir}")


if __name__ == "__main__":
    main()
