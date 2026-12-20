"""Download & extract the official Harvard-FairVLMed dataset (CC BY-NC-ND 4.0) from Hugging Face.

Works identically on your local PC (d:\\Thesis\\data\\raw\\Harvard-FairVLMed) and on Google Colab
(/content/Harvard-FairVLMed, where datacenter bandwidth downloads all 2.55 GB in ~20-30 seconds).
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://huggingface.co/datasets/harvardairobotics/FairVLMed/resolve/main"
FILES = [
    ("ReadMe/data_description.txt", "data_description.txt"),
    ("ReadMe/data_summary.csv", "data_summary.csv"),
    ("ReadMe/gpt-4_summarized_notes.csv", "gpt-4_summarized_notes.csv"),
    ("Dataset/dataset.zip", "dataset.zip"),
]


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest} ({dest.stat().st_size / (1024**2):.1f} MB)", flush=True)
        return
    print(f"[download] {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_printed_mb = -1

    def _hook(blocks: int, block_size: int, total_size: int) -> None:
        nonlocal last_printed_mb
        done_mb = int((blocks * block_size) / (1024**2))
        if done_mb - last_printed_mb >= 100:
            last_printed_mb = done_mb
            if total_size > 0:
                pct = min(100.0, 100.0 * (blocks * block_size) / total_size)
                print(f"  ... {done_mb} MB ({pct:.1f}%)", flush=True)
            else:
                print(f"  ... {done_mb} MB", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=_hook)
    tmp.replace(dest)
    print(f"[done] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official Harvard-FairVLMed dataset.")
    parser.add_argument("--out-dir", type=str, default="/content/Harvard-FairVLMed")
    parser.add_argument("--keep-zip", action="store_true", help="Keep dataset.zip after extracting.")
    parser.add_argument("--metadata-only", action="store_true", help="Download CSV metadata/notes only (skip 2.55 GB image zip; for Stage 1).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_files = [f for f in FILES if not (args.metadata_only and f[1] == "dataset.zip")]
    for remote, local_name in target_files:
        _download(f"{BASE_URL}/{remote}", out_dir / local_name)

    if args.metadata_only:
        print(f"[done] Metadata-only download complete in {out_dir}.", flush=True)
        return

    zip_path = out_dir / "dataset.zip"
    existing_npzs = list(out_dir.rglob("*.npz"))
    if len(existing_npzs) >= 10000:
        print(f"[skip] Already extracted ({len(existing_npzs)} .npz files).", flush=True)
    elif zip_path.exists():
        print(f"[extract] Extracting {zip_path} -> {out_dir}...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
        npzs = list(out_dir.rglob("*.npz"))
        print(f"[done] Extracted {len(npzs)} .npz files into {out_dir}.", flush=True)
        if not args.keep_zip:
            zip_path.unlink()


if __name__ == "__main__":
    main()
