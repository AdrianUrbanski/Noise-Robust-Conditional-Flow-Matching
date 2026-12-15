#!/usr/bin/env python3
"""Download LSUN bedroom (256x256) from HuggingFace (raw LMDB) and save 99:1 train/test zips.

Source: https://huggingface.co/datasets/konpat/lsun-bedroom-256-lmdb

Dependencies:
    pip install huggingface_hub lmdb tqdm pillow

Usage:
    python scripts/utilities/download_lsun.py
    python scripts/utilities/download_lsun.py --output_dir data/lsun_bedroom
    python scripts/utilities/download_lsun.py --size 128          # resize to 128x128
    python scripts/utilities/download_lsun.py --max_images 10000  # dry run
"""

import argparse
import io
import zipfile
from pathlib import Path

import lmdb
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

REPO_ID = "konpat/lsun-bedroom-256-lmdb"
LMDB_DIR = "bedroom256.lmdb"


def download_lmdb(local_dir: Path) -> Path:
    lmdb_path = local_dir / LMDB_DIR
    if (lmdb_path / "data.mdb").exists() and (lmdb_path / "lock.mdb").exists():
        print(f"Using existing LMDB at {lmdb_path}")
        return lmdb_path
    print("Downloading LMDB files from HuggingFace...")
    for filename in (f"{LMDB_DIR}/data.mdb", f"{LMDB_DIR}/lock.mdb"):
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=filename,
            local_dir=str(local_dir),
        )
    return lmdb_path


def main():
    parser = argparse.ArgumentParser(description="Download LSUN bedroom and save train/test zips")
    parser.add_argument(
        "--output_dir", type=Path, default=Path("data/lsun_bedroom"),
        help="Directory to save lsun_bedroom_train.zip and lsun_bedroom_test.zip",
    )
    parser.add_argument(
        "--lmdb_dir", type=Path, default=None,
        help="Path to an already-downloaded bedroom256.lmdb directory (skips download)",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for the 99:1 split")
    parser.add_argument(
        "--size", type=int, default=128,
        help="Resize images to this square size before writing (0 = no resize)",
    )
    parser.add_argument(
        "--max_images", type=int, default=None,
        help="Cap total images processed (useful for dry runs)",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    lmdb_path = args.lmdb_dir if args.lmdb_dir else download_lmdb(args.output_dir / "hf_lmdb")

    env = lmdb.open(
        str(lmdb_path),
        readonly=True,
        lock=False,
        readahead=True,
        meminit=False,
    )

    with env.begin(write=False) as txn:
        total = txn.stat()["entries"]

    if args.max_images is not None:
        total = min(total, args.max_images)

    test_remainder = args.seed % 100
    n_train = n_test = 0

    train_path = args.output_dir / "lsun_bedroom_train.zip"
    test_path = args.output_dir / "lsun_bedroom_test.zip"

    print(f"Total images: {total:,}  |  Writing zips to {args.output_dir} ...")
    with (
        zipfile.ZipFile(train_path, "w", compression=zipfile.ZIP_STORED) as train_zip,
        zipfile.ZipFile(test_path, "w", compression=zipfile.ZIP_STORED) as test_zip,
        env.begin(write=False) as txn,
    ):
        cursor = txn.cursor()
        for i, img_bytes in enumerate(tqdm(cursor.iternext(keys=False, values=True), total=total)):
            if i >= total:
                break
            if args.size:
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                if img.width != args.size or img.height != args.size:
                    img = img.resize((args.size, args.size), Image.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=95)
                img_bytes = buf.getvalue()
            fname = f"{i:08d}.jpg"
            if i % 100 == test_remainder:
                test_zip.writestr(fname, img_bytes)
                n_test += 1
            else:
                train_zip.writestr(fname, img_bytes)
                n_train += 1

    train_gb = train_path.stat().st_size / 1e9
    test_gb = test_path.stat().st_size / 1e9
    print(f"\nDone.  Train: {n_train:,} ({train_gb:.2f} GB)  |  Test: {n_test:,} ({test_gb:.2f} GB)")
    print(f"  {train_path}")
    print(f"  {test_path}")


if __name__ == "__main__":
    main()
