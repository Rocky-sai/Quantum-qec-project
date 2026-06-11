param(
    [string]$PythonExe = "c:/Users/saipi/OneDrive/Desktop/Projects/Quantum_research/.venv/Scripts/python.exe",
    [string]$ProjectRoot = "c:/Users/saipi/OneDrive/Desktop/Projects/Quantum_research/quantum-qec-project",
    [string]$Mode = "full",
    [string]$QldpcFamily = "mixed",
    [int]$CiSeeds = 5,
    [switch]$DenseGrid
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($Mode -eq "tiny") {
    if ($DenseGrid) {
        & $PythonExe "$ProjectRoot/src/evaluation.py" --tiny --qldpc-family $QldpcFamily --ci-seeds $CiSeeds --dense-grid --project-root $ProjectRoot
    }
    else {
        & $PythonExe "$ProjectRoot/src/evaluation.py" --tiny --qldpc-family $QldpcFamily --ci-seeds $CiSeeds --project-root $ProjectRoot
    }
}
elseif ($Mode -eq "fast") {
    if ($DenseGrid) {
        & $PythonExe "$ProjectRoot/src/evaluation.py" --fast --qldpc-family $QldpcFamily --ci-seeds $CiSeeds --dense-grid --project-root $ProjectRoot
    }
    else {
        & $PythonExe "$ProjectRoot/src/evaluation.py" --fast --qldpc-family $QldpcFamily --ci-seeds $CiSeeds --project-root $ProjectRoot
    }
}
else {
    if ($DenseGrid) {
        & $PythonExe "$ProjectRoot/src/evaluation.py" --qldpc-family $QldpcFamily --ci-seeds $CiSeeds --dense-grid --project-root $ProjectRoot
    }
    else {
        & $PythonExe "$ProjectRoot/src/evaluation.py" --qldpc-family $QldpcFamily --ci-seeds $CiSeeds --project-root $ProjectRoot
    }
}
