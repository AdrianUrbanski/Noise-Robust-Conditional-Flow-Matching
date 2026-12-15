"""Register dataset statistics with clean-fid for FID evaluation during training.

Usage:
    python scripts/evaluation/compute_fid_stats.py <dataset_name> <data_path> [OPTIONS]

Examples:
    # Clean images directly from a zip:
    python scripts/evaluation/compute_fid_stats.py celeba_hq_32 data/celeba_hq/celeba_hq-32x32.zip

    # Corrupted images via a training config (data path taken from the config):
    python scripts/evaluation/compute_fid_stats.py celeba_hq_32_awgn_variable \\
        --corruption_config src/config/celeba_hq/stage1/awgn_variable.py

    # Corrupted images via a config, overriding the zip path (e.g. a test split):
    python scripts/evaluation/compute_fid_stats.py celeba_hq_32_awgn_variable \\
        --corruption_config src/config/celeba_hq/stage1/awgn_variable.py \\
        data/celeba_hq/celeba_hq-32x32-test.zip

    # CIFAR-10 from a raw batch file:
    python scripts/evaluation/compute_fid_stats.py cifar10_test \\
        ~/cifar10/cifar-10-batches-py/test_batch --cifar-batch
"""

import io
import tempfile
import zipfile

import click
import torch
import torchvision.transforms.functional as TF
from cleanfid import fid
from tqdm import tqdm

from src.utils.image import normalize_to_uint8


@click.command()
@click.argument("dataset_name", required=False, default=None)
@click.argument("data_path", required=False, default=None, type=click.Path())
@click.option("--list", "list_stats", is_flag=True, default=False,
              help="List all registered clean-fid stats and exit (no registration).")
@click.option("--corruption_config", "corruption_config", default=None,
              type=click.Path(exists=True, dir_okay=False),
              help="Fiddle config .py file whose data module defines the corruption. "
                   "Iterates the train dataloader and uses the 'noisy' batch key.")
@click.option("--batch_size",  default=128, show_default=True, help="Batch size for feature extraction.")
@click.option("--num_workers", default=8,   show_default=True, help="DataLoader worker count.")
@click.option("--device",      default="cuda", show_default=True, help="Device (cuda or cpu).")
@click.option("--mode",        default="legacy_tensorflow", show_default=True, help="clean-fid mode.")
@click.option("--cifar-batch", is_flag=True, default=False, help="Treat data_path as a CIFAR-10 pickle batch file.")
@click.option("--max_samples", default=None, type=int, show_default=True, help="Limit to this many images.")
@click.option("--size",        default=None, type=int, show_default=True, help="Resize images to size×size (non-config path only).")
@click.option("--overwrite",   is_flag=True, default=False, help="Recompute and overwrite existing stats.")
def main(dataset_name, data_path, list_stats, corruption_config, batch_size, num_workers, device, mode,
         cifar_batch, max_samples, size, overwrite):
    """Register a dataset as a named clean-fid stats entry."""
    if list_stats:
        _list_stats()
        return

    if dataset_name is None:
        raise click.UsageError("dataset_name is required (omit it only with --list).")
    if corruption_config is None and not cifar_batch and data_path is None:
        raise click.UsageError("data_path is required when --corruption_config is not specified.")

    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    print(f"Using device: {device}")

    if fid.test_stats_exists(dataset_name, mode):
        if not overwrite:
            raise RuntimeError(
                f"Stats for '{dataset_name}' (mode='{mode}') already exist. "
                "Pass --overwrite to recompute."
            )
        print(f"Overwriting existing stats for '{dataset_name}' (mode='{mode}').")
        fid.remove_custom_stats(dataset_name, mode=mode)

    if corruption_config is not None:
        _make_stats_from_config(dataset_name, corruption_config, data_path,
                                batch_size, num_workers, device, mode, max_samples)
    elif cifar_batch:
        _make_stats_from_cifar_batch(dataset_name, data_path, batch_size, num_workers, device, mode, max_samples)
    elif max_samples is not None or size is not None:
        _make_stats_from_zip(dataset_name, data_path, batch_size, num_workers, device, mode,
                             max_samples, size)
    else:
        fid.make_custom_stats(
            dataset_name, data_path,
            mode=mode,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        )

    print(f"Registered '{dataset_name}' (mode='{mode}') with clean-fid.")


def _list_stats():
    """Print all registered clean-fid custom stats (name + mode) and the dir."""
    import glob
    import os
    import re
    import sys

    import cleanfid

    stats_dir = os.path.join(os.path.dirname(cleanfid.__file__), "stats")
    files = sorted(glob.glob(os.path.join(stats_dir, "*.npz")))
    # Stats are stored inside the active env's cleanfid package, so this lists
    # only THIS interpreter's stats — print it to avoid cross-env confusion.
    print(f"python:        {sys.executable}")
    print(f"env (prefix):  {sys.prefix}")
    print(f"clean-fid stats dir: {stats_dir}")
    if not files:
        print("  (no registered stats)")
        return

    # clean-fid names custom files "<name>_<mode>_custom_na.npz"; recover name+mode.
    print(f"  {'NAME':<40} MODE")
    for f in files:
        base = os.path.basename(f)[: -len(".npz")]
        m = re.match(r"^(.*)_(clean|legacy_tensorflow|legacy_pytorch)_custom_na$", base)
        if m:
            print(f"  {m.group(1):<40} {m.group(2)}")
        else:
            print(f"  {base}  (unrecognised pattern)")


def _make_stats_from_config(dataset_name, config_path, data_path_override,
                             batch_size, num_workers, device, mode, max_samples):
    import fiddle as fdl

    from src.utils.config import parse_fiddle_config

    cfg = parse_fiddle_config(config_path)
    if data_path_override is not None:
        cfg.data_module.zip_file = data_path_override
    data_module = fdl.build(cfg.data_module)

    loader = data_module.train_dataloader()
    n_total = len(loader.dataset) if max_samples is None else min(max_samples, len(loader.dataset))
    print(f"Collecting {n_total} corrupted images from {config_path}...")

    with tempfile.TemporaryDirectory() as tmp_dir:
        zip_path = f"{tmp_dir}/corrupted.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            idx = 0
            for batch in tqdm(loader, total=-(-n_total // loader.batch_size)):
                for img in normalize_to_uint8(batch["noisy"]):
                    if max_samples is not None and idx >= max_samples:
                        break
                    buf = io.BytesIO()
                    TF.to_pil_image(img).save(buf, format="PNG")
                    zf.writestr(f"{idx:06d}.png", buf.getvalue())
                    idx += 1
                if max_samples is not None and idx >= max_samples:
                    break

        fid.make_custom_stats(
            dataset_name, zip_path,
            mode=mode,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        )


def _make_stats_from_zip(dataset_name, data_path, batch_size, num_workers, device, mode,
                          max_samples=None, size=None):
    from torch.utils.data import DataLoader, Subset

    from src.datasets.image_dataset import ZipImageDataset

    dataset = ZipImageDataset(data_path, size=size)
    if max_samples is not None and max_samples < len(dataset):
        dataset = Subset(dataset, range(max_samples))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    print(f"Using {len(dataset)} images from {data_path}" + (f" resized to {size}×{size}" if size else ""))

    with tempfile.TemporaryDirectory() as tmp_dir:
        zip_path = f"{tmp_dir}/images.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            idx = 0
            for batch in tqdm(loader):
                for img in normalize_to_uint8(batch["clean"]):
                    buf = io.BytesIO()
                    TF.to_pil_image(img).save(buf, format="PNG")
                    zf.writestr(f"{idx:06d}.png", buf.getvalue())
                    idx += 1

        fid.make_custom_stats(
            dataset_name, zip_path,
            mode=mode,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        )


def _make_stats_from_cifar_batch(dataset_name, batch_path, batch_size, num_workers, device, mode, max_samples=None):
    import pickle

    from PIL import Image

    with open(batch_path, "rb") as f:
        batch = pickle.load(f, encoding="bytes")

    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # (N, 32, 32, 3) uint8
    if max_samples is not None:
        images = images[:max_samples]
    print(f"Loaded {len(images)} images from {batch_path}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        zip_path = f"{tmp_dir}/images.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for i, img in enumerate(tqdm(images)):
                buf = io.BytesIO()
                Image.fromarray(img).save(buf, format="PNG")
                zf.writestr(f"{i:05d}.png", buf.getvalue())

        fid.make_custom_stats(
            dataset_name, zip_path,
            mode=mode,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        )


if __name__ == "__main__":
    main()
