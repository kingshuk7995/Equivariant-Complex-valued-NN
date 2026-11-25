<#
=============================================================================
run_s1.ps1 - multichannel test on real dual-pol SAR: S1SLC_CVDL (Windows PowerShell)
=============================================================================

QUESTION
  On two-channel SAR (Sentinel-1 StripMap SLC, HH + HV, 7 land-cover classes over Chicago, Houston and
  Sao Paulo), does the phase between the channels (kept exactly by the phase-invariant Hermitian
  features) improve classification over amplitude alone, especially for the four urban classes?
  And does a model trained on two cities work on the third (leave one city out)?
  Details: top of experiments/s1slc/s1.py.

BEFORE RUNNING
  1. Create a free IEEE account and download the dataset (12.24 GB) from
     https://ieee-dataport.org/open-access/s1slccvdl-complex-valued-annotated-single-look-complex-sentinel-1-sar-dataset-complex
  2. Free disk space: about 60 GB (archive + extracted data + the 4 GB subset). After "prepare"
     the archive and the extracted folder can be deleted.
  3. For a .rar archive, install 7-Zip (https://www.7-zip.org); a .zip also works without it.

USAGE (from the repo root)
  powershell -ExecutionPolicy Bypass -File experiments\run_s1.ps1 -Archive C:\Downloads\S1SLC_CVDL.rar
      runs everything: setup, extract, inspect, prepare, train, summary
  powershell -ExecutionPolicy Bypass -File experiments\run_s1.ps1 inspect -Src D:\S1SLC_extracted
      (already extracted elsewhere: point -Src at that folder and skip "extract")
  powershell -ExecutionPolicy Bypass -File experiments\run_s1.ps1 train summary -Shard 0/2
      half of the training grid (other machine or evening: -Shard 1/2)

STEPS                                                              time (laptop GPU, 8 GB)
  setup    uv sync                                                 a few minutes
  extract  unpack -Archive into -Src (7-Zip, or Windows tar)       10-30 min, needs ~45 GB
  inspect  list the .npy files found (names, shapes, labels)       seconds; reads no patch data
  prepare  class-balanced subset -> experiments\s1slc\data         10-20 min on SSD; ~4 GB output
  train    30 runs: 5 models x (3 seeds random split + 3 held-out cities), 6000 steps
                                                                   ~20-25 min each, ~10-13 h total
  summary  tables -> experiments\s1slc\results\S1_RESULTS.md       seconds

  If "inspect" says a scene was skipped (file names it could not match), stop and send its output:
  the loader then needs a small change.

RESTARTABLE: re-run the same command after any stop. "prepare" is skipped if its output exists
  (delete experiments\s1slc\data to redo it); training checkpoints every 250 steps and skips finished runs.

OPTIONS
  -Archive <file>   the downloaded archive (for "extract")
  -Src <folder>     extracted dataset folder (default experiments\s1slc\raw\extracted)
  -PerClass <n>     max patches per class per city (default 2400, i.e. up to ~50k patches, ~4 GB)
  -Shard i/n        train only every n-th configuration starting at i (default 0/1 = all)
  -TrainSteps <n>   training steps per run (default 6000)

OUTPUT (send these back, or commit them):
  experiments\s1slc\results\S1_RESULTS.md     tables (random split, per held-out city, per-class recall)
  experiments\s1slc\results\results.jsonl     raw numbers
  experiments\s1slc\data\meta.json            what the subset contains
  experiments\logs\run_s1.log                 full log
=============================================================================
#>
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Steps = @("setup", "extract", "inspect", "prepare", "train", "summary"),
    [string]$Archive = "",
    [string]$Src = "",
    [int]$PerClass = 2400,
    [string]$Shard = "0/1",
    [int]$TrainSteps = 6000
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"   # Windows consoles default to cp1252, which cannot print the result tables
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not $Src) { $Src = Join-Path $Root "experiments\s1slc\raw\extracted" }
$Data = Join-Path $Root "experiments\s1slc\data"
$env:S1_DATA = $Data
$env:S1_OUT = Join-Path $Root "experiments\s1slc\results"
$Log = Join-Path $Root "experiments\logs\run_s1.log"
New-Item -ItemType Directory -Force -Path (Join-Path $Root "experiments\logs"), $env:S1_OUT | Out-Null

function Say([string]$msg) {
    "`n=== $msg ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) ===" | Tee-Object -FilePath $Log -Append
}

# run a native command, mirror its output to the log (without warning lines), stop on failure
function Run([string]$exe, [string[]]$argv) {
    & $exe @argv 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch "(?i)warn" } |
        Tee-Object -FilePath $Log -Append
    if ($LASTEXITCODE -ne 0) { Write-Error "'$exe $($argv -join ' ')' failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }
}

function Need([string]$cmd, [string]$hint) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { Write-Error "$cmd not found: $hint"; exit 1 }
}

Need "uv" "install uv: https://docs.astral.sh/uv/"

foreach ($step in $Steps) {
    switch ($step) {
        "setup" {
            Say "setup: environment"
            Run "uv" @("sync")
        }
        "extract" {
            $have = Get-ChildItem $Src -Recurse -Filter *.npy -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($have) {
                "extract: $Src already contains .npy files, skipping" | Tee-Object -FilePath $Log -Append
                break
            }
            if (-not $Archive) { Write-Error "extract needs -Archive <downloaded file> (or pass -Src to an extracted folder and skip extract)"; exit 1 }
            if (-not (Test-Path $Archive)) { Write-Error "archive not found: $Archive"; exit 1 }
            Say "extract: $Archive -> $Src"
            New-Item -ItemType Directory -Force -Path $Src | Out-Null
            $sevenzip = (Get-Command 7z -ErrorAction SilentlyContinue).Source
            if (-not $sevenzip -and (Test-Path "C:\Program Files\7-Zip\7z.exe")) { $sevenzip = "C:\Program Files\7-Zip\7z.exe" }
            if ($sevenzip) {
                Run $sevenzip @("x", $Archive, "-o$Src", "-y")
            } elseif ($Archive -match "\.zip$") {
                Run "tar" @("-xf", $Archive, "-C", $Src)
            } else {
                Write-Error "a .rar archive needs 7-Zip: install it from https://www.7-zip.org and re-run"; exit 1
            }
            # some archives contain further archives (one per city): unpack those too
            Get-ChildItem $Src -Recurse -Include *.zip, *.rar -ErrorAction SilentlyContinue | ForEach-Object {
                $dest = Join-Path $_.DirectoryName $_.BaseName
                "  inner archive: $($_.Name) -> $dest" | Tee-Object -FilePath $Log -Append
                if ($sevenzip) { Run $sevenzip @("x", $_.FullName, "-o$dest", "-y") } else { Run "tar" @("-xf", $_.FullName, "-C", $_.DirectoryName) }
            }
        }
        "inspect" {
            Say "inspect: files found in $Src"
            Run "uv" @("run", "python", "-u", "experiments/s1slc/prepare_s1.py", "--src", $Src, "--inspect")
        }
        "prepare" {
            if (Test-Path (Join-Path $Data "meta.json")) {
                "prepare: $Data already prepared, skipping (delete it to redo)" | Tee-Object -FilePath $Log -Append
                break
            }
            Say "prepare: class-balanced subset, up to $PerClass patches per class per city"
            Run "uv" @("run", "python", "-u", "experiments/s1slc/prepare_s1.py", "--src", $Src, "--out", $Data,
                       "--per-class", "$PerClass")
        }
        "train" {
            Say "train: shard $Shard, $TrainSteps steps per run"
            Run "uv" @("run", "python", "-u", "experiments/s1slc/s1.py", "grid", "--shard", $Shard, "--steps", "$TrainSteps")
        }
        "summary" {
            Say "summary"
            Run "uv" @("run", "python", "-u", "experiments/s1slc/s1.py", "summarize")
            "`nTables: experiments\s1slc\results\S1_RESULTS.md" | Tee-Object -FilePath $Log -Append
        }
        default {
            Write-Error "unknown step: $step (setup extract inspect prepare train summary)"
            exit 2
        }
    }
}
