param(
    [string]$ProjectRoot = "c:/Users/saipi/OneDrive/Desktop/Projects/Quantum_research/quantum-qec-project"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$DateTag = Get-Date -Format "yyyyMMdd"
$ReleaseName = "quantum-qec-project-release-$DateTag"
$OutRoot = Join-Path $ProjectRoot "release"
$ReleaseDir = Join-Path $OutRoot $ReleaseName
$ZipPath = "$ReleaseDir.zip"

if (Test-Path $ReleaseDir) {
    Remove-Item -Recurse -Force $ReleaseDir
}
if (Test-Path $ZipPath) {
    Remove-Item -Force $ZipPath
}

New-Item -ItemType Directory -Path $ReleaseDir | Out-Null

$Items = @(
    "README.md",
    "requirements.txt",
    "src",
    "scripts/run_full_research.ps1",
    "scripts/package_release.ps1",
    "docs/RESULTS_AND_DISCUSSION.md",
    "docs/arxiv/paper.tex",
    "results"
)

foreach ($Item in $Items) {
    $Src = Join-Path $ProjectRoot $Item
    $Dst = Join-Path $ReleaseDir $Item
    if (Test-Path $Src) {
        $DstParent = Split-Path -Parent $Dst
        if (-not (Test-Path $DstParent)) {
            New-Item -ItemType Directory -Path $DstParent -Force | Out-Null
        }
        Copy-Item -Path $Src -Destination $Dst -Recurse -Force
    }
}

Compress-Archive -Path (Join-Path $ReleaseDir "*") -DestinationPath $ZipPath -CompressionLevel Optimal
Write-Output "Release directory: $ReleaseDir"
Write-Output "Release zip: $ZipPath"
