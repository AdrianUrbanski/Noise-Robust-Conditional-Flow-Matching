"""Materialise a denoised dataset by streaming a source zip through a trained denoiser.

Step 2 of the *pre-processing* arm of the matched denoiser baseline (see
:mod:`src.models.denoiser`; SCSI restoration maps from :mod:`src.models.scsi`
are accepted too). A self-supervised denoiser trained on the noisy
observations is applied to the whole dataset once, offline; the result is written
as a ZIP_STORED archive of PNGs in the layout ``ZipImageDataModule`` expects. An
ordinary clean-data CFM is then trained on it.

The source zip is read with the **same corruption** the denoiser was trained
under, so ``batch['noisy']`` here is the same observation the denoiser saw. No
transform is applied: augmentation belongs in the downstream training run, not
baked into a materialised dataset. Output ordering follows the source file list,
so image *i* of the denoised zip corresponds to image *i* of the source.

Usage:
    python scripts/utilities/build_denoised_zip.py \\
        denoiser_cifar10_awgn_0_2_n2n_<jobid> \\
        data/cifar_10/cifar10-32x32-denoised-n2n-0_2.zip \\
        --config_file src/config/cifar_10/baselines/awgn_0_2/denoiser_n2n.py \\
        --devices 4
"""

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import click
import fiddle as fdl
import lightning as L
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from scripts.evaluation.compute_fid import _save_uint8, find_checkpoint, load_checkpoint
from src.datasets.image_dataset import ZipImageDataset
from src.models.denoiser import SelfSupervisedDenoiser
from src.models.scsi import SCSIRestorer
from src.utils.config import get_run_config, parse_fiddle_config


def zip_directory(src_dir: str, out_path: str) -> int:
    """Pack PNGs into a stored (uncompressed) zip, flat, sorted by filename.

    ZIP_STORED matches what compute_fid_stats.py writes and keeps random access
    cheap for the dataloader — PNGs are already compressed, so deflating again
    only costs CPU.
    """
    files = sorted(Path(src_dir).glob("*.png"))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as zf:
        for path in files:
            zf.write(path, arcname=path.name)
    return len(files)


def _worker(fabric, model, *, zip_path, size, corruption, batch_size, num_images,
            num_workers, out_path):
    model = fabric.setup_module(model)
    model.mark_forward_method("denoise")
    model.eval()

    dataset = ZipImageDataset(zip_path, size=size, corruption=corruption)
    total = len(dataset) if num_images is None else min(num_images, len(dataset))
    if num_images is not None and num_images > len(dataset):
        raise click.UsageError(
            f"--num_images {num_images} exceeds the {len(dataset)} images in {zip_path}"
        )

    # Contiguous shards, so the output index of each image is start + offset and
    # the denoised zip keeps the source ordering.
    rank, world = fabric.global_rank, fabric.world_size
    n_local = total // world + (1 if rank < total % world else 0)
    start = rank * (total // world) + min(rank, total % world)

    loader = DataLoader(
        Subset(dataset, list(range(start, start + n_local))),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )

    gen_dir = tempfile.mkdtemp() if fabric.is_global_zero else None
    dir_list = [gen_dir]
    if fabric.world_size > 1:
        dist.broadcast_object_list(dir_list, src=0)
    gen_dir = dir_list[0]

    try:
        if fabric.is_global_zero:
            print(f"Denoising {total} images from {zip_path} into {gen_dir}...")
        idx = 0
        pbar = tqdm(total=n_local, disable=(rank != 0), desc="Denoising")
        for batch in loader:
            noisy = batch["noisy"].to(fabric.device)
            params = {k: v.to(fabric.device) for k, v in batch.get("corruption_params", {}).items()}
            denoised = model.denoise(noisy, params)
            _save_uint8(denoised, gen_dir, start + idx)
            idx += noisy.shape[0]
            pbar.update(noisy.shape[0])
        pbar.close()
        fabric.barrier()

        if fabric.is_global_zero:
            n = zip_directory(gen_dir, out_path)
            size_mb = Path(out_path).stat().st_size / 1e6
            print(f"Wrote {n} images to {out_path} ({size_mb:.1f} MB)")
            print("\nNext: point a clean-CFM config at this zip (corruption unset) and train.")
    finally:
        if fabric.is_global_zero and gen_dir is not None:
            shutil.rmtree(gen_dir, ignore_errors=True)


@click.command()
@click.argument("run_name")
@click.argument("out_path", type=click.Path(dir_okay=False))
@click.option("--config_file", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Denoiser config. Falls back to the run's saved config.")
@click.option("--zip_path", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Source zip. Defaults to the denoiser config's own data module zip.")
@click.option("--devices", default="auto", show_default=True)
@click.option("--batch_size", default=128, show_default=True)
@click.option("--num_workers", default=8, show_default=True)
@click.option("--num_images", default=None, type=int,
              help="Denoise only the first N images (smoke tests). Default: the whole zip.")
@click.option("--ckpt_path", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--use_ema/--no_ema", "use_ema", default=True, show_default=True)
@click.option("--ema_decay", default=None, type=float)
@click.option("--overwrite", is_flag=True, default=False,
              help="Replace OUT_PATH if it already exists.")
def main(run_name, out_path, config_file, zip_path, devices, batch_size,
         num_workers, num_images, ckpt_path, use_ema, ema_decay, overwrite):
    """Denoise every image in a source zip with RUN_NAME's denoiser into OUT_PATH."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if Path(out_path).exists() and not overwrite:
        raise click.UsageError(f"{out_path} already exists; pass --overwrite to replace it.")

    cfg = parse_fiddle_config(config_file) if config_file else get_run_config(run_name)
    model = fdl.build(cfg.model)
    if not isinstance(model, (SelfSupervisedDenoiser, SCSIRestorer)):
        raise click.UsageError(
            f"{run_name} is a {type(model).__name__}, not a SelfSupervisedDenoiser or "
            "SCSIRestorer."
        )

    # The source data and its corruption come from the denoiser's own data module,
    # so the observations here are exactly the ones it was trained on.
    data_cfg = cfg.data_module
    if zip_path is None:
        zip_path = fdl.build(data_cfg.zip_file) if isinstance(data_cfg.zip_file, fdl.Config) \
            else data_cfg.zip_file
    size = getattr(data_cfg, "size", None)
    corruption = fdl.build(data_cfg.corruption) if getattr(data_cfg, "corruption", None) is not None \
        else None
    if corruption is None:
        raise click.UsageError(
            f"The data module of {run_name} has no corruption, so batch['noisy'] would "
            "already be clean. Pass a config whose data module carries the corruption "
            "the denoiser was trained under."
        )

    if ckpt_path is None:
        ckpt_path = find_checkpoint(Path("logs") / run_name)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint found in logs/{run_name}")
    if local_rank == 0:
        print(f"Loading checkpoint: {ckpt_path}")
    load_checkpoint(model, str(ckpt_path))

    if not use_ema:
        model._ema_weights = None
        if local_rank == 0:
            print("Using raw checkpoint weights (EMA disabled).")
    else:
        if ema_decay is not None:
            model.select_ema(ema_decay)
        # Fold EMA in once rather than deep-copying the state dict per batch.
        model.bake_ema()
        if local_rank == 0:
            print(f"Using EMA weights{f' (decay={ema_decay})' if ema_decay is not None else ''}.")

    fabric = L.Fabric(accelerator="auto", devices=int(devices) if devices != "auto" else "auto")
    fabric.launch(
        _worker, model,
        zip_path=zip_path, size=size, corruption=corruption, batch_size=batch_size,
        num_images=num_images, num_workers=num_workers, out_path=out_path,
    )


if __name__ == "__main__":
    main()
