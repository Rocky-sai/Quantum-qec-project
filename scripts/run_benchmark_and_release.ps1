param(
    [string]$PythonExe = "c:/Users/saipi/OneDrive/Desktop/Projects/Quantum_research/.venv/Scripts/python.exe",
    [string]$ProjectRoot = "c:/Users/saipi/OneDrive/Desktop/Projects/Quantum_research/quantum-qec-project",
    [string]$Mode = "fast",
    [string]$QldpcFamily = "mixed",
    [int]$CiSeeds = 5,
    [switch]$DenseGrid
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RunScript = Join-Path $ProjectRoot "scripts/run_full_research.ps1"
$PkgScript = Join-Path $ProjectRoot "scripts/package_release.ps1"

$RunArgs = @(
    "-ExecutionPolicy", "Bypass",
    "-File", $RunScript,
    "-PythonExe", $PythonExe,
    "-ProjectRoot", $ProjectRoot,
    "-Mode", $Mode,
    "-QldpcFamily", $QldpcFamily,
    "-CiSeeds", "$CiSeeds"
)
if ($DenseGrid) {
    $RunArgs += "-DenseGrid"
}

powershell @RunArgs
powershell -ExecutionPolicy Bypass -File $PkgScript -ProjectRoot $ProjectRoot

$DateTag = Get-Date -Format "yyyyMMdd"
$ReleaseZip = Join-Path $ProjectRoot ("release/quantum-qec-project-release-" + $DateTag + ".zip")
$TagFile = Join-Path $ProjectRoot "release/LATEST_RELEASE_TAG.txt"

$TagContent = @(
    "release_date=$DateTag",
    "mode=$Mode",
    "qldpc_family=$QldpcFamily",
    "ci_seeds=$CiSeeds",
    "dense_grid=$($DenseGrid.IsPresent)",
    "release_zip=$ReleaseZip"
)
$TagContent | Set-Content -Path $TagFile -Encoding UTF8

Write-Output "Benchmark + release pipeline completed."
Write-Output "Release tag file: $TagFile"
Write-Output "Release zip: $ReleaseZip"
