# Package the project for submission (excludes the dataset, caches and builds).
#   .\scripts\package.ps1
#   .\scripts\package.ps1 -Out "C:\Users\me\Desktop\tomato-disease.zip"
param(
    [string]$Out = "",
    [switch]$AllApks
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $Out) { $Out = Join-Path (Split-Path $root -Parent) "tomato-disease.zip" }
$Out = [System.IO.Path]::GetFullPath($Out)

Add-Type -AssemblyName System.IO.Compression.FileSystem

# Top-level folders that never ship.
$skipTop = @("data", ".venv", "__pycache__", ".git", "node_modules", ".pytest_cache", ".idea")
# Relative-path prefixes that never ship (Flutter/Gradle caches and builds).
$skipPrefixes = @(
    "app\build", "app\.dart_tool", "app\.idea", "app\.flutter-plugins",
    "app\.flutter-plugins-dependencies", "app\android\build",
    "app\android\.gradle", "app\android\local.properties",
    "app\ios\Pods", "app\ios\.symlinks", "app\ios\Flutter\ephemeral",
    "app\ios\Flutter\Generated.xcconfig", "app\ios\Flutter\flutter_export_environment.sh",
    "release"
)
$skipSuffixes = @(".pyc", ".pyo", ".iml")

function Test-Skip([string]$rel) {
    $parts = $rel.Split([IO.Path]::DirectorySeparatorChar)
    if ($skipTop -contains $parts[0]) { return $true }
    foreach ($p in $skipPrefixes) {
        if ($rel.Equals($p, "OrdinalIgnoreCase") -or
            $rel.StartsWith($p + [IO.Path]::DirectorySeparatorChar, "OrdinalIgnoreCase")) { return $true }
    }
    foreach ($s in $skipSuffixes) {
        if ($rel.EndsWith($s, "OrdinalIgnoreCase")) { return $true }
    }
    return $false
}

if (Test-Path $Out) { Remove-Item $Out -Force }
$zip = [System.IO.Compression.ZipFile]::Open($Out, "Create")
try {
    Get-ChildItem -Path $root -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($root.Length).TrimStart([IO.Path]::DirectorySeparatorChar)
        if (Test-Skip $rel) { return }
        # Zip entries must use forward slashes, not Windows separators.
        $entryName = $rel -replace '\\', '/'
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $_.FullName, $entryName) | Out-Null
    }

    # Ship the installable release APK(s) alongside the sources when they exist.
    $apkDir = Join-Path $root "app\build\app\outputs\flutter-apk"
    $artifacts = @(
        @{ File = "app-arm64-v8a-release.apk"; Entry = "release/tomato-doctor-1.0.0-arm64-v8a.apk" },
        @{ File = "app-armeabi-v7a-release.apk"; Entry = "release/tomato-doctor-1.0.0-armeabi-v7a.apk" },
        @{ File = "app-x86_64-release.apk"; Entry = "release/tomato-doctor-1.0.0-x86_64.apk" },
        @{ File = "app-release.apk"; Entry = "release/tomato-doctor-1.0.0-universal.apk" }
    )
    # Default to the phone build so the zip stays small; -AllApks ships every ABI.
    if (-not $AllApks) { $artifacts = $artifacts[0..0] }
    $added = 0
    foreach ($a in $artifacts) {
        $path = Join-Path $apkDir $a.File
        if (Test-Path $path) {
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $path, $a.Entry) | Out-Null
            Write-Host "Included $($a.Entry)" -ForegroundColor Cyan
            $added++
        }
    }
    if ($added -eq 0) {
        Write-Host "No release APK found (run flutter build apk --release first)" -ForegroundColor Yellow
    } else {
        $note = @"
Tomato Doctor - installable app
================================

arm64-v8a    modern Android phones (included, recommended)

Install on a connected device with:
  adb install -r tomato-doctor-1.0.0-arm64-v8a.apk

Other ABIs are produced by the same source tree:
  cd app && flutter build apk --release --split-per-abi
    -> app-armeabi-v7a-release.apk  (older 32-bit phones)
    -> app-x86_64-release.apk       (Android emulators)
  cd app && flutter build apk --release
    -> app-release.apk              (universal, every ABI)

The app runs fully offline; the TFLite model is bundled.
Server mode additionally needs the FastAPI service reachable at the
API_BASE_URL compiled into the app (http://10.0.2.2:8000 by default).
"@
        $entry = $zip.CreateEntry("release/INSTALL.txt")
        $writer = New-Object System.IO.StreamWriter($entry.Open())
        try { $writer.Write($note) } finally { $writer.Dispose() }
    }
} finally {
    $zip.Dispose()
}

$size = [math]::Round((Get-Item $Out).Length / 1MB, 1)
Write-Host "Created $Out ($size MB)" -ForegroundColor Green
