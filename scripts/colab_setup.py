"""Remote Colab VM bootstrapper: verifies CUDA GPU & VRAM, unpacks code, checks libraries."""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path


def main() -> None:
    import torch

    print("=== Google Colab Runtime Check ===")
    print(f"Python:        {sys.version.split()[0]}")
    print(f"PyTorch:       {torch.__version__}")
    print(f"CUDA ready:    {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        print(f"GPU Device:    {props.name}")
        print(f"Total VRAM:    {total_b / (1024**3):.2f} GB")
        print(f"Free VRAM:     {free_b / (1024**3):.2f} GB")
    else:
        print("WARNING: No CUDA GPU detected! Provision a GPU runtime with `colab new -s thesis --gpu T4`.")

    bundle = Path("/content/thesis_bundle.zip")
    work_dir = Path("/content/thesis")
    if bundle.exists():
        work_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle, "r") as zf:
            zf.extractall(work_dir)
        print(f"Extracted {bundle} -> {work_dir}")

    req_file = work_dir / "requirements-colab.txt"
    if req_file.exists():
        print("Installing thesis dependencies via uv/pip...", flush=True)
        uv_bin = subprocess.run(["which", "uv"], capture_output=True, text=True)
        if uv_bin.returncode == 0:
            cmd = ["uv", "pip", "install", "--system", "-q", "-r", str(req_file)]
        else:
            cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Dependency install failed with exit code {rc}")
        print("Dependencies installed successfully.", flush=True)

    os.chdir(work_dir if work_dir.exists() else Path("/content"))
    print(f"Ready in {Path.cwd()}")


if __name__ == "__main__":
    main()
