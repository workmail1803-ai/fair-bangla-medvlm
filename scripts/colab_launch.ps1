<#
.SYNOPSIS
    Package d:\Thesis, sync to a Google Colab GPU runtime via `colab` CLI, run a thesis stage on Colab VRAM,
    and optionally download results back to d:\Thesis\outputs.

.EXAMPLE
    # Quick end-to-end GPU verification test on Colab T4 (auto-provisions & stops VM):
    .\scripts\colab_launch.ps1 -Stage stage3 -ExtraArgs "--smoke-test --run-explainability" -StopAfter

.EXAMPLE
    # Train Stage 3 proposed method on a persistent session with Harvard-FairVLMed on Google Drive:
    .\scripts\colab_launch.ps1 -Session thesis -Gpu T4 -Stage stage3 -ExtraArgs "--data-dir /content/drive/MyDrive/Harvard-FairVLMed --manifest /content/drive/MyDrive/Harvard-FairVLMed/fairvlmed_paired_en_bn.csv --method proposed --rank 8 --placement both --seed 42"
#>
param(
    [string]$Session = "thesis",
    [ValidateSet("T4", "L4", "A100", "H100", "CPU")]
    [string]$Gpu = "T4",
    [ValidateSet("setup", "stage1", "stage2", "stage3")]
    [string]$Stage = "stage3",
    [string]$ExtraArgs = "--smoke-test",
    [string]$ManifestPath = "",
    [switch]$SkipProvision,
    [switch]$SkipInstall,
    [switch]$DownloadDataset,
    [switch]$StopAfter
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BundlePath = Join-Path $env:TEMP "thesis_bundle.zip"

Write-Host "[1/5] Packaging project from $RepoRoot -> $BundlePath" -ForegroundColor Cyan
if (Test-Path $BundlePath) { Remove-Item $BundlePath -Force }

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($BundlePath, [System.IO.Compression.ZipArchiveMode]::Create)
try {
    # Inject local git provenance snapshot so remote Colab runs record exact commit & dirty flag
    $gitCommit = (git -C $RepoRoot rev-parse HEAD 2>$null)
    $gitDirty = [bool](git -C $RepoRoot status --porcelain 2>$null)
    if ($gitCommit) {
        $provJson = @{
            git_commit = $gitCommit.Trim()
            git_commit_short = $gitCommit.Trim().Substring(0, [Math]::Min(7, $gitCommit.Trim().Length))
            git_dirty = $gitDirty
        } | ConvertTo-Json -Compress
        $provTmp = Join-Path $env:TEMP "thesis_git_provenance.json"
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($provTmp, $provJson, $utf8NoBom)
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $provTmp, ".git_provenance.json") | Out-Null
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

if (-not $SkipProvision) {
    Write-Host "[2/5] Provisioning Colab session '$Session' ($Gpu)..." -ForegroundColor Cyan
    if ($Gpu -eq "CPU") {
        colab new -s $Session
    } else {
        colab new -s $Session --gpu $Gpu
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to provision Colab session '$Session'." }
}

Write-Host "[3/5] Uploading code bundle to Colab /content/thesis_bundle.zip..." -ForegroundColor Cyan
colab upload -s $Session $BundlePath /content/thesis_bundle.zip
if ($LASTEXITCODE -ne 0) { throw "Failed to upload bundle." }

if (-not $SkipInstall) {
    Write-Host "[4/5] Bootstrapping Colab GPU runtime & installing packages..." -ForegroundColor Cyan
    colab exec --timeout 1800 -s $Session -f (Join-Path $RepoRoot "scripts\colab_setup.py")
    if ($LASTEXITCODE -ne 0) { throw "Colab setup failed." }
} else {
    $unpackCode = "import zipfile, pathlib; zipfile.ZipFile('/content/thesis_bundle.zip').extractall('/content/thesis'); print('Synced /content/thesis')"
    $unpackCode | colab exec --timeout 600 -s $Session
}

if ($DownloadDataset) {
    Write-Host "[4.5/5] Downloading Harvard-FairVLMed directly on Colab (/content/Harvard-FairVLMed)..." -ForegroundColor Cyan
    $dlPy = @"
import os, subprocess, sys
os.chdir('/content/thesis')
proc = subprocess.Popen([sys.executable, 'scripts/download_fairvlmed.py', '--out-dir', '/content/Harvard-FairVLMed'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'Dataset download failed with exit code {rc}')
"@
    $dlPy | colab exec --timeout 1800 -s $Session
    if ($LASTEXITCODE -ne 0) { throw "Remote dataset download failed." }
}

if ($ManifestPath) {
    if (-not (Test-Path $ManifestPath)) { throw "ManifestPath not found: $ManifestPath" }
    Write-Host "[4.6/5] Uploading paired manifest $ManifestPath -> /content/thesis/data/processed/fairvlmed_paired_en_bn.csv..." -ForegroundColor Cyan
    "import pathlib; pathlib.Path('/content/thesis/data/processed').mkdir(parents=True, exist_ok=True)" | colab exec --timeout 120 -s $Session
    colab upload -s $Session $ManifestPath /content/thesis/data/processed/fairvlmed_paired_en_bn.csv
    if ($LASTEXITCODE -ne 0) { throw "Failed to upload paired manifest." }
}

if ($Stage -ne "setup") {
    $scriptMap = @{
        "stage1" = "scripts/run_stage1_translate.py"
        "stage2" = "scripts/run_stage2_eval.py"
        "stage3" = "scripts/run_stage3_train.py"
    }
    $targetScript = $scriptMap[$Stage]
    Write-Host "[5/5] Executing $targetScript $ExtraArgs on Colab $Gpu..." -ForegroundColor Cyan
    $execPy = @"
import os, shlex, subprocess, sys
os.chdir('/content/thesis')
cmd = [sys.executable, '$targetScript'] + shlex.split('$ExtraArgs')
print('Running:', ' '.join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'Remote script failed with exit code {rc}')
"@
    $execPy | colab exec --timeout 3600 -s $Session
    if ($LASTEXITCODE -ne 0) { throw "Remote execution failed." }

    # Pack and download outputs back to local d:\Thesis\outputs (skip bulky full_model_state.pt weights)
    $packPy = @"
import pathlib, zipfile
out = pathlib.Path('/content/thesis/outputs')
if out.exists():
    with zipfile.ZipFile('/content/thesis_outputs.zip', 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in out.rglob('*'):
            if not fp.is_file():
                continue
            if fp.name == 'full_model_state.pt':
                continue
            zf.write(fp, fp.relative_to(out).as_posix())
    print('Packed /content/thesis_outputs.zip (skipped bulky full_model_state.pt)')
"@
    $packPy | colab exec --timeout 600 -s $Session
    $localZip = Join-Path $RepoRoot "outputs\colab_outputs.zip"
    New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "outputs") | Out-Null
    colab download -s $Session /content/thesis_outputs.zip $localZip
    if (Test-Path $localZip) {
        Expand-Archive -Path $localZip -DestinationPath (Join-Path $RepoRoot "outputs") -Force
        Remove-Item $localZip -Force
        Write-Host "Downloaded Colab results -> $RepoRoot\outputs" -ForegroundColor Green
    }
}

if ($StopAfter) {
    Write-Host "Stopping Colab session '$Session' to release GPU resources..." -ForegroundColor Yellow
    colab stop -s $Session
}
