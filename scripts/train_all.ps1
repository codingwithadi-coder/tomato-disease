# One-shot pipeline for Windows PowerShell.
#   .\scripts\train_all.ps1
#   .\scripts\train_all.ps1 -DataDir "C:\Users\me\Downloads\TomatoDataset"
param(
    [string]$DataDir = "",
    [string]$Backbone = "MobileNetV2",
    [string]$Quantization = "float16",
    [int]$ImgSize = 0,
    [int]$EpochsHead = 0,
    [int]$EpochsFinetune = 0
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

$python = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

$trainArgs = @("-m", "ml.train", "--backbone", $Backbone, "--no-prepare")
if ($ImgSize -gt 0) { $trainArgs += @("--img-size", "$ImgSize") }
if ($EpochsHead -gt 0) { $trainArgs += @("--epochs-head", "$EpochsHead") }
if ($EpochsFinetune -gt 0) { $trainArgs += @("--epochs-finetune", "$EpochsFinetune") }

Write-Host "== 1/5 dataset ==" -ForegroundColor Cyan
if ($DataDir) {
    & $python -m ml.dataset --data-dir $DataDir
} else {
    & $python -m ml.dataset
}

Write-Host "== 2/5 train ==" -ForegroundColor Cyan
& $python @trainArgs

Write-Host "== 3/5 evaluate ==" -ForegroundColor Cyan
& $python -m ml.evaluate

Write-Host "== 4/5 export TFLite ==" -ForegroundColor Cyan
& $python -m ml.export_tflite --quantization $Quantization

Write-Host "== 5/5 sync Flutter assets ==" -ForegroundColor Cyan
& (Join-Path $PSScriptRoot "..\app\tool\sync_assets.ps1")

Write-Host "`nDone. Start the API with:  cd api; uvicorn main:app --port 8000" -ForegroundColor Green
Write-Host "Run the app with:          cd app; flutter run --dart-define=API_BASE_URL=http://10.0.2.2:8000" -ForegroundColor Green
