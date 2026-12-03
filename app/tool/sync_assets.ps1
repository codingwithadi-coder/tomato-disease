# Copy the trained model + metadata into the Flutter bundle.
# Run from the repository root:  .\app\tool\sync_assets.ps1
$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$artifacts = Join-Path $root "artifacts"
$assets = Join-Path $root "app\assets"

foreach ($file in @("model.tflite", "metadata.json")) {
    $src = Join-Path $artifacts $file
    if (-not (Test-Path $src)) {
        throw "Missing $src - run training and export first (see README)."
    }
    Copy-Item $src (Join-Path $assets $file) -Force
    Write-Host "copied $file"
}

Write-Host "Flutter assets are up to date."
