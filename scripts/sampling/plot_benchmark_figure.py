"""Generate benchmark figure with all noise types.

Creates a grid figure showing comparisons across different corruption modes.
Each row shows one corruption type with corrupted (left) and generated (right) images.

Usage:
    python scripts/sampling/plot_benchmark_figure.py [OPTIONS]

Examples:
    python scripts/sampling/plot_benchmark_figure.py --run brown=<run_name> --run local_gaussian=<run_name>

    # Grids for the paper's Appendix F and Online Appendix 1, written as
    # <paper_name>_corrupted.png (4x2) and <paper_name>_generated.png (4x8):
    python scripts/sampling/plot_benchmark_figure.py --run brown=<run_name> \
        --grids_dir outputs/grids --skip_figure
"""

from pathlib import Path
from dataclasses import dataclass, replace

import click
import fiddle as fdl
import lightning as L
import matplotlib.pyplot as plt
import torch
from PIL import Image

from src.models.cfm import CFMModel
from src.utils.config import get_run_config, parse_fiddle_config
from src.utils.image import to_grid


def format_label(label: str, max_line_length: int = 40) -> str:
    """Split label into multiple lines if any line is longer than max_line_length."""
    words = label.split()
    lines = []
    current_line = []

    for word in words:
        # Check if adding this word would exceed the limit
        test_line = " ".join(current_line + [word])
        if len(test_line) <= max_line_length:
            current_line.append(word)
        else:
            # Start a new line
            if current_line:
                lines.append(" ".join(current_line))
            current_line = [word]

    # Add the last line
    if current_line:
        lines.append(" ".join(current_line))

    return "\n".join(lines)


@dataclass
class ExperimentConfig:
    """Experiment configuration."""
    label: str
    config_name: str
    run_name: str = ""  # given with --run
    config_file: str | None = None
    paper_name: str | None = None  # file stem in the paper's figures/appendix/


# Benchmark experiments — CIFAR10 rows restricted to the corruption settings
# (A-L) shown in the paper's main table.
EXPERIMENTS = {
    "awgn_cifar10": ExperimentConfig("(A) Additive Gaussian, fixed (std=0.05)", "awgn", paper_name="cifar_awgn_0_05"),
    "awgn_cifar10_std_0_1": ExperimentConfig("Additive Gaussian, fixed (std=0.1)", "awgn", paper_name="cifar_awgn_0_1"),
    "awgn_cifar10_std_0_2": ExperimentConfig("Additive Gaussian, fixed (std=0.2)", "awgn", paper_name="cifar_awgn_0_2"),
    "awgn_variable": ExperimentConfig("(B) Additive Gaussian, variable", "awgn_variable", paper_name="cifar_B"),
    "local_gaussian": ExperimentConfig("(C) Local Gaussian, fixed patch", "local_gaussian", paper_name="cifar_C"),
    "local_gaussian_variable": ExperimentConfig("(D) Local Gaussian, variable patch", "local_gaussian_variable", paper_name="cifar_D"),
    "brown": ExperimentConfig("(G) Brown Gaussian", "brown", paper_name="cifar_G"),
    "additive_brown": ExperimentConfig("(H) Additive Gaussian + Brown Gaussian", "additive_brown", paper_name="cifar_H"),
    "multiplicative_gaussian": ExperimentConfig("(I) Multiplicative Gaussian, fixed", "multiplicative_gaussian", paper_name="cifar_I"),
    "multiplicative_gaussian_variable": ExperimentConfig("(J) Multiplicative Gaussian, variable", "multiplicative_gaussian_variable", paper_name="cifar_J"),
    "additive_multiplicative_gaussian_low_additive": ExperimentConfig("(K) Additive Gaussian + multiplicative Gaussian, few additive", "additive_multiplicative_gaussian_low_additive", paper_name="cifar_K"),
    "additive_multiplicative_gaussian_high_additive": ExperimentConfig("(L) Additive Gaussian + multiplicative Gaussian, much additive", "additive_multiplicative_gaussian_high_additive", paper_name="cifar_L"),

    # CelebA-HQ.
    "awgn_celeba": ExperimentConfig("(A) Additive Gaussian, fixed (std=0.05) — CelebA-HQ", "awgn", paper_name="celeb_awgn_0_05"),
    "awgn_celeba_std_0_1": ExperimentConfig("Additive Gaussian, fixed (std=0.1) — CelebA-HQ", "awgn", paper_name="celeb_awgn_0_1"),
    "awgn_celeba_std_0_2": ExperimentConfig("Additive Gaussian, fixed (std=0.2) — CelebA-HQ", "awgn", paper_name="celeb_awgn_0_2"),

    # LSUN — only the settings matching the A-L letters in the main table.
    "lsun_awgn_fixed": ExperimentConfig("(A) Additive Gaussian, fixed — LSUN", "awgn", config_file="src/config/lsun/awgn_analytic.py", paper_name="lsun_A"),
    "lsun_awgn_variable": ExperimentConfig("(B) Additive Gaussian, variable — LSUN", "awgn_variable", paper_name="lsun_B"),
    "lsun_brown": ExperimentConfig("(G) Brown Gaussian — LSUN", "brown", paper_name="lsun_G"),
    "lsun_multiplicative_gaussian": ExperimentConfig("(I) Multiplicative Gaussian, fixed — LSUN", "multiplicative_gaussian", paper_name="lsun_I"),
    "lsun_additive_multiplicative_gaussian": ExperimentConfig("(K/L) Additive Gaussian + multiplicative Gaussian — LSUN", "additive_multiplicative_gaussian", paper_name="lsun_L"),

    # FFHQ.
    "ffhq_awgn_fixed": ExperimentConfig("(A) Additive Gaussian, fixed — FFHQ", "awgn", config_file="src/config/ffhq/awgn_analytic.py", paper_name="ffhq_A"),
    "ffhq_multiplicative_gaussian": ExperimentConfig("(I) Multiplicative Gaussian, fixed — FFHQ", "multiplicative_gaussian", paper_name="ffhq_I"),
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


def generate_comparison(experiment: ExperimentConfig, fabric, fallback_data_module):
    """Generate corrupted (2x4) and generated (8x4) image grids for an experiment.

    Sampling always uses the dopri5 adaptive solver (atol=rtol=1e-5, the
    torchdiffeq default), matching the FID evaluation protocol.
    """
    print(f"  Processing {experiment.label}...")

    # Load config
    if experiment.config_file:
        cfg = parse_fiddle_config(experiment.config_file)
    else:
        cfg = get_run_config(experiment.run_name)

    # Build dataset (use fallback if config doesn't have one)
    if cfg.data_module is None:
        data_module = fallback_data_module
    else:
        data_module = fdl.build(cfg.data_module)
        data_module.setup(stage="fit")

    # Build model
    model = fdl.build(cfg.model)

    # AuxCorrectionCFMModel builds self.model lazily in setup() when the config
    # uses primary_run_name (e.g. CIFAR10 stage2) instead of embedding the
    # primary architecture directly; must run before load_state_dict (see
    # compute_fid.py). No-op for other model classes / configs.
    model.setup("test")

    # Load checkpoint from run_name
    log_dir = Path("logs") / experiment.run_name
    ckpt_path = find_checkpoint(log_dir)
    if ckpt_path is not None:
        load_checkpoint(model, str(ckpt_path))
    else:
        raise FileNotFoundError(f"No checkpoint found in {log_dir}")

    model.eval()

    # Force the dopri5 adaptive solver, matching the FID sweep protocol exactly:
    # the base CFMModel takes `solver` via generate(), while the correction
    # subclasses (AnalyticCorrectionCFMModel / AuxCorrectionCFMModel) read
    # sample_method off the instance instead (see compute_fid.py).
    is_base_cfm = type(model).generate is CFMModel.generate
    if is_base_cfm:
        gen_kwargs = {"solver": "dopri5"}
    else:
        model.sample_method = "dopri5"
        gen_kwargs = {}

    model = fabric.setup_module(model)

    # Get corrupted images: 8 images (4 rows x 2 columns)
    train_loader = data_module.train_dataloader()
    batch = next(iter(train_loader))
    noisy_batch = batch["noisy"][:8]
    noisy_grid = to_grid(noisy_batch.cpu(), nrow=2)  # 4 rows, 2 columns

    # Generate images: 32 images (4 rows x 8 columns)
    with torch.no_grad():
        generated = model.generate(batch_size=32, **gen_kwargs)
    generated_grid = to_grid(generated.cpu(), nrow=8)  # 4 rows, 8 columns

    return noisy_grid, generated_grid


def save_grids(noisy_grid: torch.Tensor, generated_grid: torch.Tensor, grids_dir: Path, name: str) -> None:
    """Save the corrupted and generated grids (C, H, W uint8, black padding) as lossless PNGs."""
    grids_dir.mkdir(parents=True, exist_ok=True)
    for suffix, grid in (("corrupted", noisy_grid), ("generated", generated_grid)):
        path = grids_dir / f"{name}_{suffix}.png"
        Image.fromarray(grid.permute(1, 2, 0).numpy()).save(path)
        print(f"    Saved {path}")


@click.command()
@click.option("--output_dir", default="outputs/benchmark", show_default=True, help="Directory to save figure.")
@click.option("--run", "runs", multiple=True, required=True, metavar="NOISE_TYPE=RUN_NAME",
              help="A row of the figure: a key of EXPERIMENTS and the trained run to sample (repeatable).")
@click.option("--dpi", default=300, show_default=True, help="DPI for output.")
@click.option("--figsize_width", default=40, show_default=True, help="Figure width in inches.")
@click.option("--figsize_height", default=5, show_default=True, help="Figure height in inches.")
@click.option("--grids_dir", default=None, type=click.Path(file_okay=False), help="Also save each setting's grids as <paper_name>_corrupted.png and <paper_name>_generated.png here.")
@click.option("--skip_figure", is_flag=True, default=False, help="Do not assemble the overview SVG (use with --grids_dir).")
def main(output_dir, runs, dpi, figsize_width, figsize_height, grids_dir, skip_figure):
    """Generate benchmark figure with multiple noise types."""
    fabric = L.Fabric(accelerator="auto")
    print(f"Using device: {fabric.device}")

    # Select experiments
    selected_experiments = {}
    for spec in runs:
        noise_type, _, run_name = spec.partition("=")
        if noise_type not in EXPERIMENTS or not run_name:
            raise click.UsageError(f"Bad --run {spec!r}; expected NOISE_TYPE=RUN_NAME with NOISE_TYPE in {list(EXPERIMENTS)}.")
        selected_experiments[noise_type] = replace(EXPERIMENTS[noise_type], run_name=run_name)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Extract fallback dataset from first experiment config that has data_module
    print("Extracting fallback dataset from a run's config...")
    fallback_data_module = None
    for exp in selected_experiments.values():
        try:
            cfg = parse_fiddle_config(exp.config_file) if exp.config_file else get_run_config(exp.run_name)
            if cfg.data_module is not None:
                fallback_data_module = fdl.build(cfg.data_module)
                fallback_data_module.setup(stage="fit")
                print(f"  Extracted data_module from {exp.label}")
                break
        except Exception:
            continue

    if fallback_data_module is None:
        raise RuntimeError("Could not extract data_module from any config")

    # Generate one comparison per noise type
    all_comparisons = []
    for noise_type, exp in selected_experiments.items():
        print(f"\nNoise type: {noise_type}")
        try:
            noisy_grid, generated_grid = generate_comparison(
                exp, fabric, fallback_data_module
            )
            if grids_dir is not None:
                save_grids(noisy_grid, generated_grid, Path(grids_dir), exp.paper_name or noise_type)
            all_comparisons.append({
                "label": exp.label,
                "noisy": noisy_grid,
                "generated": generated_grid,
            })
        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue

    if not all_comparisons:
        raise RuntimeError("No comparisons generated successfully")
    if skip_figure:
        return

    # Create figure with custom layout: one row per noise type
    num_rows = len(all_comparisons)
    # GridSpec: 11 columns (1 for label, 2 for noisy, 8 for generated)
    fig = plt.figure(figsize=(figsize_width + 1, figsize_height * num_rows))
    gs = fig.add_gridspec(
        nrows=num_rows, ncols=11,
        left=0.08, right=0.95, top=0.92, bottom=0.05,
        hspace=0.4, wspace=0.2,
        height_ratios=[1] * num_rows,
        width_ratios=[0.8, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]  # Adjust widths
    )

    # Add column headers
    ax_header_noisy = fig.add_subplot(gs[0, 1:3])
    ax_header_noisy.text(0.5, 0.5, "Noisy", ha="center", va="center", fontsize=11, fontweight="bold")
    ax_header_noisy.axis("off")

    ax_header_generated = fig.add_subplot(gs[0, 3:11])
    ax_header_generated.text(0.5, 0.5, "Generated", ha="center", va="center", fontsize=11, fontweight="bold")
    ax_header_generated.axis("off")

    for row_idx, comparison in enumerate(all_comparisons):
        # Convert to PIL
        noisy_pil = Image.fromarray(comparison["noisy"].permute(1, 2, 0).numpy())
        generated_pil = Image.fromarray(comparison["generated"].permute(1, 2, 0).numpy())

        # Left: rotated label
        ax_label = fig.add_subplot(gs[row_idx, 0])
        formatted_label = format_label(comparison["label"])
        ax_label.text(
            0.5, 0.5, formatted_label,
            rotation=90, ha="center", va="center",
            fontsize=9, fontweight="bold",
            transform=ax_label.transAxes
        )
        ax_label.axis("off")

        # Noisy grid: span columns 1-2
        ax_noisy = fig.add_subplot(gs[row_idx, 1:3])
        ax_noisy.imshow(noisy_pil)
        ax_noisy.axis("off")

        # Generated grid: span columns 3-10
        ax_generated = fig.add_subplot(gs[row_idx, 3:11])
        ax_generated.imshow(generated_pil)
        ax_generated.axis("off")

    plt.tight_layout()

    # Save
    output_path = out_dir / "benchmark_figure.svg"
    print(f"\nSaving to: {output_path}")
    plt.savefig(output_path, format="svg", dpi=dpi, bbox_inches="tight")
    print(f"✓ Saved: {output_path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
