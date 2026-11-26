<#
=============================================================================
run_af.ps1 - SAR autofocus application on MSTAR (grid "af"), Windows PowerShell version of run_af.sh
=============================================================================

QUESTION
  Uncompensated platform motion leaves an azimuth phase error in a SAR image, which defocuses it.
  (1) How much does that hurt target recognition?
  (2) Does an exact autofocus canonicaliser built into the network make recognition immune, and how
      does it compare with classical autofocus (PGA) and with training on blurred images?
  Details: experiments/mstar/README.md, section "Application: SAR autofocus".

USAGE (from the repo root, in PowerShell 5.1 or 7)
  powershell -ExecutionPolicy Bypass -File experiments\run_af.ps1              # everything, in order
  powershell -ExecutionPolicy Bypass -File experiments\run_af.ps1 probe        # only some steps
  powershell -ExecutionPolicy Bypass -File experiments\run_af.ps1 train -Shard 0/2   # half the grid
                                                                   (other machine: -Shard 1/2)

STEPS                                                                time (laptop GPU, 8 GB)
  setup   git lfs pull (39 saved weights) + uv sync                 a few minutes
  check   exactness check of the canonicaliser, CPU                 seconds
  data    download MSTAR from Kaggle (needs a Kaggle API token)     ~580 MB download
  prepare build the data cache                                      a few minutes, CPU, ~860 MB on disk
  probe   afeval on the 39 saved models: does blur hurt them?       ~30-60 min
  train   train the 36 "af" models (6 models x 2 fractions x 3 seeds)   ~5-7 h (resumable)
  eval    afeval again: adds the newly trained models               ~20-40 min

RESTARTABLE: every step can be re-run. Training checkpoints every 250 steps and skips finished runs;
  afeval skips models already in results_af.jsonl. If anything stops, run the same command again.

PREREQUISITES: git with git-lfs, uv, and the Kaggle CLI with an API token (only for "data").

OUTPUT (send these back, or commit them):
  experiments\mstar\results\AF_RESULTS.md       tables: accuracy under each phase error, per axis
  experiments\mstar\results\results_af.jsonl    raw numbers
  experiments\mstar\results\results.jsonl       training runs (standard metrics)
  experiments\logs\run_af.log                   full log

HOW TO READ THE RESULT: in AF_RESULTS.md, look at Real-Amp first. If its accuracy drops clearly
  from "clean" to quad8pi / rw1pi, motion blur matters; then compare the +afcanon, +pga and +defaug
  rows. One of the two axes should hurt much more: that one is azimuth.
=============================================================================
#>
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Steps = @("setup", "check", "data", "prepare", "probe", "train", "eval"),
    [string]$Shard = "0/1"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"   # Windows consoles default to cp1252, which cannot print the result tables
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:MSTAR_OUT = "experiments/mstar/results"
$Log = Join-Path $Root "experiments\logs\run_af.log"
New-Item -ItemType Directory -Force -Path (Join-Path $Root "experiments\logs"), (Join-Path $Root "experiments\mstar\results") | Out-Null
$MS = "experiments/mstar/mstar.py"

function Say([string]$msg) {
    $line = "`n=== $msg ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) ==="
    $line | Tee-Object -FilePath $Log -Append
}

# run a native command, send stdout+stderr to the console and the log (without warning lines), stop on failure
function Run([string]$exe, [string[]]$argv) {
    & $exe @argv 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch "(?i)warn" } |
        Tee-Object -FilePath $Log -Append
    if ($LASTEXITCODE -ne 0) { Write-Error "'$exe $($argv -join ' ')' failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }
}

function Need([string]$cmd, [string]$hint) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { Write-Error "$cmd not found: $hint"; exit 1 }
}

Need "git" "install Git for Windows (includes git-lfs)"
Need "uv" "install uv: https://docs.astral.sh/uv/"

foreach ($step in $Steps) {
    switch ($step) {
        "setup" {
            Say "setup: LFS weights + environment"
            Run "git" @("lfs", "install", "--local")
            Run "git" @("lfs", "pull")
            $n = @(Get-ChildItem experiments\mstar\weights -Recurse -Filter final.pt -ErrorAction SilentlyContinue |
                   Where-Object { $_.Length -gt 100KB }).Count
            "saved weights present: $n / 39" | Tee-Object -FilePath $Log -Append
            Run "uv" @("sync")
        }
        "check" {
            Say "check: autofocus canonicaliser exactness (CPU)"
            $old = $env:CUDA_VISIBLE_DEVICES
            $env:CUDA_VISIBLE_DEVICES = ""
            Run "uv" @("run", "python", "-u", "checks/check_10_autofocus_canon.py")
            $env:CUDA_VISIBLE_DEVICES = $old
        }
        "data" {
            $mat = Get-ChildItem experiments\mstar\data -Recurse -Filter *.mat -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($mat) {
                "data: already downloaded" | Tee-Object -FilePath $Log -Append
            } else {
                Say "data: download MSTAR (scream11/mstar-complex-mat)"
                Need "kaggle" "install the Kaggle CLI (uv tool install kaggle) and put your API token in %USERPROFILE%\.kaggle"
                Run "kaggle" @("datasets", "download", "scream11/mstar-complex-mat", "-p", "experiments/mstar/data", "--unzip")
            }
        }
        "prepare" {
            Say "prepare: data cache"
            Run "uv" @("run", "python", "-u", $MS, "prepare")
        }
        "probe" {
            Say "probe: saved models under motion phase errors"
            Run "uv" @("run", "python", "-u", $MS, "afeval")
        }
        "train" {
            Say "train: grid af, shard $Shard"
            Run "uv" @("run", "python", "-u", $MS, "grid", "--grid", "af", "--shard", $Shard, "--steps", "3000")
        }
        "eval" {
            Say "eval: all models under motion phase errors"
            Run "uv" @("run", "python", "-u", $MS, "afeval")
            "`nTables: experiments\mstar\results\AF_RESULTS.md" | Tee-Object -FilePath $Log -Append
        }
        default {
            Write-Error "unknown step: $step (setup check data prepare probe train eval)"
            exit 2
        }
    }
}
