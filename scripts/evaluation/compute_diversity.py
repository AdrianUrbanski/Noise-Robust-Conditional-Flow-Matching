"""Diversity/fidelity of generated images vs. a real-vs-real baseline.

Posterior-mean denoising may contract the generated distribution. FID cannot
separate that from a fidelity loss, so this script scores generations with
precision/recall, density/coverage, energy score and SCRPS (see
``src/utils/diversity_metrics.py``) and puts them next to a baseline that shows
what "perfect" looks like at this sample size.

Protocol:
    1. Randomly split the clean images into two half-sets A and B (``--split_seed``).
    2. B is the fixed reference.
    3. Baseline row:  A (n_half real images) vs B.
    4. Model row:     n_half generated images vs B.
Features are clean-fid's InceptionV3 pool3 through the same resize/normalisation
path the FID numbers use. The file list is sorted before splitting, so the split
depends only on ``--split_seed`` and the dataset, not on zip ordering.

Usage:
    python scripts/evaluation/compute_diversity.py <run_name> \\
        data/cifar_10/cifar10-32x32.zip --devices 4

    # score images that already exist
    python scripts/evaluation/compute_diversity.py <run_name> \\
        data/cifar_10/cifar10-32x32.zip --gen_dir out/samples
"""

import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import click
import fiddle as fdl
import lightning as L
import numpy as np
import torch
import torch.distributed as dist
from cleanfid import fid
from cleanfid.utils import EXTENSIONS

from scripts.evaluation.compute_fid import (
    _build_base_cfm_gen_kwargs,
    find_checkpoint,
    generate_to_dir,
    load_checkpoint,
)
from src.models.cfm import CFMModel
from src.utils.config import get_run_config, parse_fiddle_config
from src.utils.diversity_metrics import diversity_report

# (key, label, higher_is_better) in print order.
_ROWS = [
    ("precision", "Precision", True),
    ("recall", "Recall", True),
    ("density", "Density", None),    # ideal ~1; >1 means over-concentrated on modes
    ("coverage", "Coverage", True),
    ("energy_score", "Energy score", False),
    ("scrps", "SCRPS", False),
    ("mean_pairwise_dist", "E||X-X'||", None),
]


def list_images(path: str) -> list[str]:
    """Sorted image paths in a folder, or entry names in a zip."""
    if path.endswith(".zip"):
        names = set(zipfile.ZipFile(path).namelist())
        return sorted(x for x in names if os.path.splitext(x)[1].lower()[1:] in EXTENSIONS)
    return sorted(str(p) for ext in EXTENSIONS for p in Path(path).rglob(f"*.{ext}"))


def validate_inputs(real_path, num_images, k, gen_dir, output) -> int:
    """Fail fast, before the model is loaded or any image is generated. Returns the resolved num_images."""
    if not Path(real_path).exists():
        raise click.UsageError(f"REAL_PATH does not exist: {real_path}")
    n_real = len(list_images(real_path))
    if n_real < 2:
        raise click.UsageError(f"Found {n_real} images in {real_path}; need at least 2 to form two half-sets.")
    n_half = n_real // 2
    if num_images is None:
        num_images = n_half
    elif num_images > n_half:
        raise click.UsageError(
            f"--num_images is the size of EACH set (generated and each real half), not the total. "
            f"{real_path} has {n_real} images -> half-sets of {n_half}, so --num_images <= {n_half}."
        )
    if k >= num_images:
        raise click.UsageError(f"--k ({k}) must be smaller than --num_images ({num_images}).")
    if gen_dir is not None:
        n_gen = len(list_images(gen_dir))
        if n_gen < num_images:
            raise click.UsageError(
                f"--gen_dir has {n_gen} images but {num_images} are needed; pass --num_images {n_gen} "
                f"or fewer (unequal set sizes bias precision/recall).")
    if output is not None and not Path(output).resolve().parent.is_dir():
        raise click.UsageError(f"--output directory does not exist: {Path(output).resolve().parent}")
    return num_images


def real_feature_halves(real_path: str, feat_model, mode: str, device, split_seed: int):
    """Inception features of all real images, split into two random halves (A, B)."""
    files = list_images(real_path)
    print(f"Found {len(files)} real images in {real_path}")

    feats = fid.get_files_features(
        files, feat_model, mode=mode, device=device, description="real", fdir=real_path, verbose=True,
    )
    perm = np.random.default_rng(split_seed).permutation(len(feats))
    n_half = len(feats) // 2
    return feats[perm[:n_half]], feats[perm[n_half:2 * n_half]]


def _print_table(results: dict[str, dict[str, float]]):
    names = list(results)
    print(f"\n{'':<16}" + "".join(f"{n:>16}" for n in names))
    for key, label, hib in _ROWS:
        arrow = {True: " ↑", False: " ↓", None: ""}[hib]
        print(f"{label + arrow:<16}" + "".join(f"{results[n][key]:>16.4f}" for n in names))


def _worker(fabric, model, *, num_images, batch_size, seed, gen_kwargs, real_path, mode, k,
            split_seed, gen_dir_override, output):
    model = fabric.setup_module(model)
    model.mark_forward_method("generate")
    if fabric.world_size > 1:
        ema = [model._ema_weights]
        dist.broadcast_object_list(ema, src=0)
        model._ema_weights = ema[0]
        if hasattr(model, "_aux_ema_weights"):
            aux = [model._aux_ema_weights]
            dist.broadcast_object_list(aux, src=0)
            model._aux_ema_weights = aux[0]
    model.eval()

    owns_dir = gen_dir_override is None
    if owns_dir:
        gen_dir = tempfile.mkdtemp() if fabric.is_global_zero else None
        dir_list = [gen_dir]
        if fabric.world_size > 1:
            dist.broadcast_object_list(dir_list, src=0)
        gen_dir = dir_list[0]
    else:
        gen_dir = gen_dir_override

    try:
        if owns_dir:
            if fabric.is_global_zero:
                print(f"Generating {num_images} images into {gen_dir}...")
            generate_to_dir(fabric, model, num_images, batch_size, gen_dir, seed, gen_kwargs)

        if fabric.is_global_zero:
            device = fabric.device
            feat_model = fid.build_feature_extractor(mode, device)
            feats_a, feats_b = real_feature_halves(real_path, feat_model, mode, device, split_seed)
            feats_a = feats_a[:num_images]

            feats_gen = fid.get_folder_features(
                gen_dir, feat_model, num=num_images, mode=mode,
                device=device, description="generated", verbose=True,
            )
            ref = torch.from_numpy(feats_b).float().to(device)
            sets = {"real (A)": feats_a, "generated": feats_gen}
            results = {
                name: diversity_report(torch.from_numpy(f).float().to(device), ref, k=k)
                for name, f in sets.items()
            }

            print(f"\nk={k}, reference |B|={len(feats_b)}, "
                  + ", ".join(f"|{n}|={len(f)}" for n, f in sets.items()))
            _print_table(results)
            if output:
                Path(output).write_text(json.dumps(
                    {"k": k, "split_seed": split_seed, "seed": seed, "results": results}, indent=2))
                print(f"\nSaved {output}")
    finally:
        if owns_dir and fabric.is_global_zero and gen_dir is not None:
            shutil.rmtree(gen_dir, ignore_errors=True)


@click.command()
@click.argument("run_name")
@click.argument("real_path")
@click.option("--config_file", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--devices", default="auto", show_default=True)
@click.option("--num_images", default=None, type=int,
              help="Size of EACH set: number of generated images and of the real half-set A used "
                   "(not the total). Max and default: half of the real images.")
@click.option("--batch_size", default=128, show_default=True)
@click.option("--seed", default=42, show_default=True, type=int, help="Generation seed.")
@click.option("--split_seed", default=0, show_default=True, type=int,
              help="Seed of the real A/B split. Keep fixed to compare runs against the same reference B.")
@click.option("--k", default=5, show_default=True, type=int,
              help="k-NN ball size for precision/recall/density/coverage; 5 is Naeem et al.'s default.")
@click.option("--mode", default="legacy_tensorflow", show_default=True,
              type=click.Choice(["clean", "legacy_pytorch", "legacy_tensorflow"]),
              help="clean-fid preprocessing; must match how the FID numbers were produced.")
@click.option("--t_cutoff", default=None, type=float)
@click.option("--num_steps", default=None, type=int)
@click.option("--solver", default=None, type=click.Choice(["euler", "heun", "dopri5"]))
@click.option("--sampler", default=None, type=click.Choice(["default_sampler", "anchored_sampler"]))
@click.option("--atol", default=1e-5, show_default=True, type=float)
@click.option("--rtol", default=1e-5, show_default=True, type=float)
@click.option("--ckpt_path", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--use_ema/--no_ema", "use_ema", default=True, show_default=True)
@click.option("--ema_decay", default=None, type=float)
@click.option("--gen_dir", "gen_dir_override", default=None, type=click.Path(exists=True, file_okay=False),
              help="Score images already on disk instead of generating.")
@click.option("--output", default=None, type=click.Path(dir_okay=False), help="Write the results as JSON.")
def main(run_name, real_path, config_file, devices, num_images, batch_size, seed, split_seed, k,
         mode, t_cutoff, num_steps, solver, sampler, atol, rtol, ckpt_path, use_ema, ema_decay,
         gen_dir_override, output):
    """Diversity metrics for RUN_NAME's samples vs. a real-vs-real baseline on REAL_PATH (clean zip/folder)."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    num_images = validate_inputs(real_path, num_images, k, gen_dir_override, output)

    cfg = parse_fiddle_config(config_file) if config_file else get_run_config(run_name)
    model = fdl.build(cfg.model)
    model.setup("test")

    if ckpt_path is None:
        ckpt_path = find_checkpoint(Path("logs") / run_name)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint found in logs/{run_name}")
    if local_rank == 0:
        print(f"Loading checkpoint: {ckpt_path}")
    load_checkpoint(model, str(ckpt_path))

    if not use_ema:
        model._ema_weights = None
        if hasattr(model, "_aux_ema_weights"):
            model._aux_ema_weights = None
    elif ema_decay is not None and local_rank == 0:
        model.select_ema(ema_decay)

    if num_steps is not None:
        model.sample_n_steps = num_steps
    if t_cutoff is not None and hasattr(model, "sample_t_cutoff"):
        model.sample_t_cutoff = t_cutoff

    is_base_cfm = type(model).generate is CFMModel.generate
    if is_base_cfm:
        gen_kwargs = _build_base_cfm_gen_kwargs(solver, sampler, num_steps, atol, rtol)
    else:
        gen_kwargs = {}
        if solver is not None:
            model.sample_method = solver
        if model.sample_method == "dopri5":
            model.sample_atol, model.sample_rtol = atol, rtol

    fabric = L.Fabric(accelerator="auto", devices=int(devices) if devices != "auto" else "auto")
    fabric.launch(
        _worker, model,
        num_images=num_images, batch_size=batch_size, seed=seed, gen_kwargs=gen_kwargs,
        real_path=real_path, mode=mode, k=k, split_seed=split_seed,
        gen_dir_override=gen_dir_override, output=output,
    )


if __name__ == "__main__":
    main()
