<#
.SYNOPSIS
    Package d:\Thesis and push/monitor/pull strictly PRIVATE GPU runs on Kaggle via the official `kaggle` CLI.
    Raw Harvard-FairVLMed data is downloaded into `/tmp/Harvard-FairVLMed` inside the private runtime so it is
    never stored in Kaggle outputs (CC BY-NC-ND 4.0 / ADR-011 compliant).

.EXAMPLE
    # Push a single-command Stage 2 or Stage 3 private GPU kernel:
    .\scripts\kaggle_launch.ps1 -Action push -Slug fair-bangla-vlm-p5-clip -Commands @(
        "python scripts/run_stage3_train.py --data-dir /tmp/Harvard-FairVLMed --method plain_lora --seed 42"
    )

.EXAMPLE
    # Push 2 commands in parallel across Kaggle T4 x2 (cuda:0 and cuda:1):
    .\scripts\kaggle_launch.ps1 -Action push -Slug fair-bangla-vlm-dual -ParallelDualGpu -Commands @(
        "python scripts/run_stage3_train.py --data-dir /tmp/Harvard-FairVLMed --method plain_lora --seed 42",
        "python scripts/run_stage3_train.py --data-dir /tmp/Harvard-FairVLMed --method plain_lora --seed 123"
    )

.EXAMPLE
    # Check status or download outputs back into d:\Thesis\outputs:
    .\scripts\kaggle_launch.ps1 -Action status -Slug fair-bangla-vlm-p5-clip
    .\scripts\kaggle_launch.ps1 -Action pull   -Slug fair-bangla-vlm-p5-clip
#>
param(
    [ValidateSet("push", "status", "pull")]
    [string]$Action = "status",
    [string]$Slug = "fair-bangla-vlm-run",
    [string]$Title = "",
    [string]$Username = "",
    [string]$Accelerator = "NvidiaTeslaT4",
    [string[]]$Commands = @(),
    [string[]]$KernelSources = @(),
    [switch]$SkipDownloadDataset,
    [switch]$MetadataOnly,
    [switch]$ParallelDualGpu,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$KaggleExe = Join-Path $RepoRoot ".venv\Scripts\kaggle.exe"

if (-not (Test-Path $KaggleExe)) {
    throw "Kaggle CLI not found at $KaggleExe. Install with: uv pip install --python .venv\Scripts\python.exe kaggle six"
}

if (-not $Username) {
    $Username = (& $VenvPython -c "import io, contextlib; buf=io.StringIO(); from kaggle.api.kaggle_api_extended import KaggleApi; a=KaggleApi(); ctx=contextlib.redirect_stdout(buf); ctx.__enter__(); a.authenticate(); ctx.__exit__(None,None,None); print(a.config_values.get('username', ''))" 2>$null | Select-Object -Last 1).Trim()
    if (-not $Username) {
        throw "Could not determine Kaggle username from C:\Users\$env:USERNAME\.kaggle\access_token or kaggle.json. Pass -Username explicitly."
    }
}

$KernelRef = "$Username/$Slug"

if ($Action -eq "status") {
    Write-Host "[Kaggle] Checking status of private kernel '$KernelRef'..." -ForegroundColor Cyan
    & $KaggleExe kernels status $KernelRef
    exit $LASTEXITCODE
}

if ($Action -eq "pull") {
    $PullTmp = Join-Path $env:TEMP "kaggle_pull_$Slug"
    if (Test-Path $PullTmp) { Remove-Item $PullTmp -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $PullTmp | Out-Null

    Write-Host "[Kaggle] Downloading outputs from '$KernelRef' -> $PullTmp..." -ForegroundColor Cyan
    & $KaggleExe kernels output $KernelRef -p $PullTmp
    if ($LASTEXITCODE -ne 0) { throw "Failed to download Kaggle outputs for $KernelRef." }

    $OutZip = Join-Path $PullTmp "thesis_outputs.zip"
    $LocalOut = Join-Path $RepoRoot "outputs"
    New-Item -ItemType Directory -Force -Path $LocalOut | Out-Null
    if (Test-Path $OutZip) {
        Expand-Archive -Path $OutZip -DestinationPath $LocalOut -Force
        Write-Host "[Kaggle] Extracted thesis_outputs.zip -> $LocalOut" -ForegroundColor Green
    } else {
        Write-Host "[Kaggle] No thesis_outputs.zip found; downloaded files remain in $PullTmp" -ForegroundColor Yellow
        Get-ChildItem $PullTmp
    }
    exit 0
}

# Action == push
if (-not $Commands -or $Commands.Count -eq 0) {
    throw "Pass at least one command via -Commands @('python scripts/...') when using -Action push."
}

if (-not $Title) {
    $Title = ($Slug -replace "-", " ").Trim()
}

$StageDir = Join-Path $env:TEMP "kaggle_kernel_$Slug"
if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$BundlePath = Join-Path $StageDir "thesis_bundle.zip"
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($BundlePath, [System.IO.Compression.ZipArchiveMode]::Create)
try {
    $gitCommit = (git -C $RepoRoot rev-parse HEAD 2>$null)
    $gitDirty = [bool](git -C $RepoRoot status --porcelain 2>$null)
    if ($gitCommit) {
        $provJson = @{
            git_commit = $gitCommit.Trim()
            git_commit_short = $gitCommit.Trim().Substring(0, [Math]::Min(7, $gitCommit.Trim().Length))
            git_dirty = $gitDirty
        } | ConvertTo-Json -Compress
        $provTmp = Join-Path $StageDir ".git_provenance.json"
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($provTmp, $provJson, $utf8NoBom)
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $provTmp, ".git_provenance.json") | Out-Null
        Remove-Item $provTmp -Force
    }

    $includePaths = @("src", "configs", "scripts", "data\glossary", "requirements-colab.txt", "pyproject.toml")
    foreach ($rel in $includePaths) {
        $full = Join-Path $RepoRoot $rel
        if (-not (Test-Path $full)) { continue }
        if ((Get-Item $full).PSIsContainer) {
            Get-ChildItem -Path $full -Recurse -File | Where-Object {
                $_.FullName -notmatch "__pycache__|\.pyc$"
            } | ForEach-Object {
                $entryName = $_.FullName.Substring($RepoRoot.Length + 1).Replace("\", "/")
                [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $_.FullName, $entryName) | Out-Null
            }
        } else {
            $entryName = $rel.Replace("\", "/")
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $full, $entryName) | Out-Null
        }
    }
} finally {
    $zip.Dispose()
}

$BundleB64 = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($BundlePath))
Remove-Item $BundlePath -Force

$CmdsJson = ConvertTo-Json -InputObject @($Commands) -Compress
$KernelSourcesArr = @($KernelSources | Where-Object { $_ -and $_.Trim() -ne "" })
$DownloadFlag = if ($SkipDownloadDataset) { "False" } else { "True" }
$MetadataOnlyFlag = if ($MetadataOnly) { "True" } else { "False" }
$ParallelFlag = if ($ParallelDualGpu) { "True" } else { "False" }

$RunnerScript = @"
# Auto-generated private Kaggle GPU runner for Fair for Whom? thesis pipeline
import base64
import json
import os
import pathlib
import shlex
import subprocess
import sys
import zipfile

BUNDLE_B64 = "$BundleB64"
COMMANDS = json.loads(r'''$CmdsJson''')
DOWNLOAD_DATASET = $DownloadFlag
METADATA_ONLY = $MetadataOnlyFlag
PARALLEL_DUAL_GPU = $ParallelFlag

WORK_DIR = pathlib.Path("/tmp/thesis")
DATA_DIR = pathlib.Path("/tmp/Harvard-FairVLMed")
OUT_ZIP = pathlib.Path("/kaggle/working/thesis_outputs.zip")

def run_stream(cmd, env=None, cwd=None):
    print(f"[KaggleRunner] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=cwd)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit={rc}): {' '.join(cmd)}")

def main():
    import torch
    print("=== Kaggle GPU Runtime Check ===", flush=True)
    print(f"Python:  {sys.version.split()[0]}", flush=True)
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPUs: {torch.cuda.device_count()}", flush=True)
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU[{i}]: {p.name} ({p.total_memory / (1024**3):.2f} GB)", flush=True)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = pathlib.Path("/tmp/thesis_bundle.zip")
    zip_path.write_bytes(base64.b64decode(BUNDLE_B64))
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(WORK_DIR)
    print(f"[KaggleRunner] Extracted thesis repo -> {WORK_DIR}", flush=True)

    # Install thesis dependencies (skipping torch/torchvision already preinstalled on Kaggle)
    pkgs = [
        "peft>=0.12.0",
        "open-clip-torch>=2.26.0",
        "geomloss>=0.2.6",
        "fairlearn>=0.10.0",
        "sacrebleu>=2.4.0",
        "sentence-transformers>=3.0.0",
        "sentencepiece>=0.2.0",
        "protobuf>=5.29.0",
        "pyyaml>=6.0.1",
        "huggingface_hub>=0.24.0",
    ]
    run_stream([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    run_stream([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "sentencepiece", "protobuf"])
    # Remove Kaggle's stale preinstalled torchao (<0.16) that conflicts with peft>=0.20 LoRA dispatch
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    run_stream([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(WORK_DIR)])

    if DOWNLOAD_DATASET:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        dl_cmd = [sys.executable, "scripts/download_fairvlmed.py", "--out-dir", str(DATA_DIR)]
        if METADATA_ONLY:
            dl_cmd.append("--metadata-only")
        run_stream(dl_cmd, cwd=str(WORK_DIR))

    # Automatically mount any paired Stage 1 manifest attached via private Kaggle kernel_sources
    k_input = pathlib.Path("/kaggle/input")
    if k_input.exists():
        for z_in in sorted(k_input.rglob("thesis_outputs.zip")):
            with zipfile.ZipFile(z_in, "r") as zf_in:
                for member in zf_in.namelist():
                    if member.endswith("fairvlmed_paired_en_bn.csv"):
                        target_m = WORK_DIR / "data" / "processed" / "fairvlmed_paired_en_bn.csv"
                        target_m.parent.mkdir(parents=True, exist_ok=True)
                        target_m.write_bytes(zf_in.read(member))
                        print(f"[KaggleRunner] Mounted paired manifest from {z_in}:{member} -> {target_m}", flush=True)
                        break

    if PARALLEL_DUAL_GPU and torch.cuda.device_count() >= 2 and len(COMMANDS) >= 2:
        import time as _time
        print(f"[KaggleRunner] Launching {len(COMMANDS)} commands across 2 GPUs in waves of 2...", flush=True)
        for wave_start in range(0, len(COMMANDS), 2):
            wave = COMMANDS[wave_start:wave_start + 2]
            procs = []
            for gpu_idx, raw_cmd in enumerate(wave):
                parts = shlex.split(raw_cmd)
                if parts[0] in ("python", "python3"):
                    parts[0] = sys.executable
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
                env["HF_HOME"] = f"/tmp/hf_cache_gpu{gpu_idx}"
                print(f"[KaggleRunner][GPU {gpu_idx}] Start: {' '.join(parts)}", flush=True)
                procs.append((gpu_idx, parts, subprocess.Popen(parts, cwd=str(WORK_DIR), env=env)))
                if gpu_idx == 0 and len(wave) > 1:
                    _time.sleep(3)
            for gpu_idx, parts, p in procs:
                rc = p.wait()
                if rc != 0:
                    raise RuntimeError(f"[GPU {gpu_idx}] Failed (exit={rc}): {' '.join(parts)}")
    else:
        for raw_cmd in COMMANDS:
            parts = shlex.split(raw_cmd)
            if parts[0] in ("python", "python3"):
                parts[0] = sys.executable
            run_stream(parts, cwd=str(WORK_DIR))

    # Pack outputs strictly excluding bulky full_model_state.pt and raw dataset files
    out_root = WORK_DIR / "outputs"
    if out_root.exists():
        with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in out_root.rglob("*"):
                if not fp.is_file() or fp.name == "full_model_state.pt":
                    continue
                zf.write(fp, fp.relative_to(out_root).as_posix())
        size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
        print(f"[KaggleRunner] Packed outputs -> {OUT_ZIP} ({size_mb:.2f} MB)", flush=True)
    else:
        print("[KaggleRunner] WARNING: no outputs directory produced.", flush=True)

if __name__ == "__main__":
    main()
"@

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText((Join-Path $StageDir "run_thesis.py"), $RunnerScript, $utf8NoBom)

$Metadata = [ordered]@{
    id = $KernelRef
    title = $Title
    code_file = "run_thesis.py"
    language = "python"
    kernel_type = "script"
    is_private = "true"
    enable_gpu = "true"
    enable_tpu = "false"
    enable_internet = "true"
    dataset_sources = @()
    competition_sources = @()
    kernel_sources = $KernelSourcesArr
    model_sources = @()
} | ConvertTo-Json -Depth 4

[System.IO.File]::WriteAllText((Join-Path $StageDir "kernel-metadata.json"), $Metadata, $utf8NoBom)

Write-Host "[Kaggle] Prepared PRIVATE GPU kernel '$KernelRef' in $StageDir" -ForegroundColor Cyan
if ($DryRun) {
    Write-Host "[Kaggle] DryRun enabled -- not pushing. Inspect $StageDir" -ForegroundColor Yellow
    Get-ChildItem $StageDir | Select-Object Name, Length
    exit 0
}

Write-Host "[Kaggle] Pushing private GPU kernel '$KernelRef' (accelerator=$Accelerator)..." -ForegroundColor Cyan
if ($Accelerator -and $Accelerator -ne "None") {
    & $KaggleExe kernels push -p $StageDir --accelerator $Accelerator
} else {
    & $KaggleExe kernels push -p $StageDir
}
if ($LASTEXITCODE -ne 0) { throw "Failed to push Kaggle kernel '$KernelRef'." }
Write-Host "[Kaggle] Submitted! Monitor with: .\scripts\kaggle_launch.ps1 -Action status -Slug $Slug" -ForegroundColor Green
