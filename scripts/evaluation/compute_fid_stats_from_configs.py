"""Register dataset statistics with clean-fid for FID evaluation during training.

Usage:
    python scripts/evaluation/compute_fid_stats_from_configs.py <config_dir> <dataset_name> [OPTIONS]

Examples:
    # Register noisy stats for each corruption config, using the train split from the config:
    python scripts/evaluation/compute_fid_stats_from_configs.py \\
        src/config/lsun/stage1 lsun_bedroom

    # Override the zip path to use the smaller test split instead:
    python scripts/evaluation/compute_fid_stats_from_configs.py \\
        src/config/lsun/stage1 lsun_bedroom \\
        --data_path data/lsun_bedroom/lsun_bedroom_test.zip
"""

import io
import tempfile
import zipfile
from pathlib import Path

import click
import fiddle as fdl
import torch
import torchvision.transforms.functional as TF
from cleanfid import fid
from tqdm import tqdm

from src.utils.config import parse_fiddle_config


@click.command()
@click.argument("config_dir", type=click.Path(exists=True))
@click.argument("dataset_name", type=str)
@click.option("--data_path",   default=None, show_default=True, help="Override the zip_file path in the data module config (e.g. point at the test split).")
@click.option("--batch_size",  default=128, show_default=True, help="Batch size for feature extraction.")
@click.option("--num_workers", default=8,   show_default=True, help="DataLoader worker count.")
@click.option("--device",      default="cuda", show_default=True, help="Device to use (cuda or cpu).")
@click.option("--mode",        default="legacy_tensorflow", show_default=True, help="clean-fid mode.")
@click.option("--overwrite",   is_flag=True, default=False, help="Recompute and overwrite stats that already exist.")
def main(config_dir, dataset_name, data_path, batch_size, num_workers, device, mode, overwrite):
    """Register a zip or folder of images as a named clean-fid dataset."""
    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    print(f"Using device: {device}")

    config_dir = Path(config_dir)
    for config_file in config_dir.glob("*.py"):
        dataset_name_registed = f"{dataset_name}_{config_file.stem}"
        print(f"Processing {dataset_name_registed}")

        if fid.test_stats_exists(dataset_name_registed, mode):
            if not overwrite:
                print(f"Stats for '{dataset_name_registed}' (mode='{mode}') already exist, skipping.")
                continue
            print(f"Stats for '{dataset_name_registed}' (mode='{mode}') already exist, overwriting.")
            fid.remove_custom_stats(dataset_name_registed, mode=mode)

        cfg = parse_fiddle_config(config_file)
        if data_path is not None:
            cfg.data_module.zip_file = data_path
        data_module = fdl.build(cfg.data_module)


        loader = data_module.train_dataloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = tmp_dir + "/corrupted.zip"
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
                idx = 0
                for batch in tqdm(loader):
                    imgs = batch['noisy'].clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
                    for img in imgs:
                        pil = TF.to_pil_image(img)
                        buf = io.BytesIO()
                        pil.save(buf, format="PNG")
                        zf.writestr(f"{idx:06d}.png", buf.getvalue())
                        idx += 1

            fid.make_custom_stats(
                dataset_name_registed, zip_path,
                mode=mode,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
            )

        print(f"Registered '{dataset_name_registed}' (mode='{mode}') with clean-fid.")


if __name__ == "__main__":
    main()
