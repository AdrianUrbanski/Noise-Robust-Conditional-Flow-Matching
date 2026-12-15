"""Remove unreadable image entries from a zip archive and write a clean copy.

Usage:
    python scripts/utilities/clean_zip.py data/ffhq/ffhq-128x128.zip
    python scripts/utilities/clean_zip.py data/ffhq/ffhq-128x128.zip --output data/ffhq/ffhq-128x128-clean.zip
"""

import io
import zipfile
from pathlib import Path

import click
from PIL import Image
from tqdm import tqdm

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


@click.command()
@click.argument("zip_path", type=click.Path(exists=True))
@click.option(
    "--output",
    default=None,
    help="Output path. Defaults to <input>.clean.zip; use the input path to overwrite in-place.",
)
def main(zip_path: str, output: str | None):
    zip_path = Path(zip_path)
    out_path = Path(output) if output else zip_path.with_suffix(".clean.zip")

    with zipfile.ZipFile(zip_path, "r") as src:
        all_entries = src.infolist()
        image_entries = [e for e in all_entries if Path(e.filename).suffix.lower() in IMAGE_EXTS]
        other_entries = [e for e in all_entries if Path(e.filename).suffix.lower() not in IMAGE_EXTS]

        print(f"Total entries : {len(all_entries)}")
        print(f"Image entries : {len(image_entries)}")
        print(f"Other entries : {len(other_entries)}")

        bad = []
        good_image_entries = []
        for entry in tqdm(image_entries, desc="Validating"):
            data = src.read(entry.filename)
            try:
                img = Image.open(io.BytesIO(data))
                img.verify()
                good_image_entries.append(entry)
            except Exception as e:
                bad.append((entry.filename, len(data), e))

        if not bad:
            print("No bad entries found. Nothing to do.")
            return

        print(f"\nFound {len(bad)} bad entry/entries:")
        for name, size, err in bad:
            print(f"  {name}  ({size} bytes)  {err}")

        print(f"\nWriting {len(good_image_entries) + len(other_entries)} entries to {out_path} ...")
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as dst:
            for entry in tqdm(other_entries + good_image_entries, desc="Copying"):
                dst.writestr(entry, src.read(entry.filename))

    if out_path == zip_path:
        print("Done. Archive updated in-place.")
    else:
        print(f"Done. Clean archive written to {out_path}")
        print(f"Replace the original with:\n  mv {out_path} {zip_path}")


if __name__ == "__main__":
    main()
