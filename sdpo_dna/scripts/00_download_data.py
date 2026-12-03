"""
Step 0: download the authors' data package (DRAKES_data.zip, about 5.7 GB) and unpack it.

It contains the training data, the pretrained diffusion model and the three oracles.

    python scripts/00_download_data.py --root /content/drive/MyDrive/sdpo_runs

If the download is blocked, download the zip yourself from the link in the upstream
README, put it in <root>/data/, and run this script again: it will just unpack it.
"""

import shutil
import urllib.request
import zipfile

from _common import base_parser

from sdpo_dna.jax_sdpo.config import DATA_FILE_NAMES, Paths

# From the upstream SDPO_dna README ("dl=1" asks Dropbox for the file itself, not a web page).
DATA_URL = ("https://www.dropbox.com/scl/fi/zi6egfppp0o78gr0tmbb1/DRAKES_data.zip"
            "?rlkey=yf7w0pm64tlypwsewqc01wmfq&st=xe8dzn8k&dl=1")


def download(url, destination):
    print(f"Downloading {url}\n  -> {destination}")
    partial = destination.with_suffix(".part")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as file:
        total = int(response.headers.get("Content-Length", 0))
        copied = 0
        while chunk := response.read(16 * 1024 * 1024):
            file.write(chunk)
            copied += len(chunk)
            if total:
                print(f"  {copied / 1e9:.2f} / {total / 1e9:.2f} GB", end="\r")
    partial.rename(destination)
    print("\nDownload finished.")


def main():
    args = base_parser(__doc__).parse_args()
    data_dir = Paths(root=args.root).data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    def missing_files():
        return [name for name in DATA_FILE_NAMES.values() if not any(data_dir.rglob(name))]

    if not missing_files():
        print("All data files are already present. Nothing to do.")
        return

    zip_path = data_dir / "DRAKES_data.zip"
    if not zip_path.is_file():
        free_gb = shutil.disk_usage(data_dir).free / 1e9
        if free_gb < 15:
            print(f"Warning: only {free_gb:.1f} GB free; the zip plus its contents need about 15 GB.")
        download(DATA_URL, zip_path)

    print("Unpacking (this takes a few minutes) ...")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_dir)

    still_missing = missing_files()
    if still_missing:
        raise SystemExit(f"These files were not found after unpacking: {still_missing}")
    print("All required files are present:")
    for name in DATA_FILE_NAMES.values():
        print("  ", next(data_dir.rglob(name)))
    print(f"You may now delete {zip_path} to save space.")


if __name__ == "__main__":
    main()
