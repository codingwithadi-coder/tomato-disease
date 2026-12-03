# Tomato Doctor — Flutter app

On-device (TFLite) and server (FastAPI) inference for 10 tomato leaf conditions.

## 1. Get the dependencies

The `android/` and `ios/` scaffolding is committed, so a fresh clone only needs:

```bash
cd app
flutter pub get
```

Requirements: Flutter 3.50+ (Dart 3.14), JDK 17, Android SDK 36 + build-tools 36.
`flutter doctor` must report a green Android toolchain before building.

> If you ever need to regenerate the platform folders, run
> `flutter create --project-name tomato_doctor --org com.example --platforms=android,ios .`
> It skips files that already exist, so `lib/`, `pubspec.yaml` and
> `android/app/src/main/AndroidManifest.xml` are kept.

## 2. Add the model

```bash
# from the repository root, after `python -m ml.export_tflite`
./app/tool/sync_assets.sh        # macOS/Linux
.\app\tool\sync_assets.ps1       # Windows
```

This copies `artifacts/model.tflite` and `artifacts/metadata.json` into
`app/assets/`. The app will not build until `model.tflite` exists.

## 3. Run

```bash
# Android emulator, server mode -> host machine at 10.0.2.2
flutter run --dart-define=API_BASE_URL=http://10.0.2.2:8000

# Physical phone on the same Wi-Fi
flutter run --dart-define=API_BASE_URL=http://192.168.1.20:8000

# Release APK (on-device inference, no network required)
flutter build apk --release
# smaller per-architecture APKs
flutter build apk --release --split-per-abi
```

Output: `build/app/outputs/flutter-apk/app-release.apk` (universal) or
`app-arm64-v8a-release.apk` / `app-armeabi-v7a-release.apk` / `app-x86_64-release.apk`
when split. Install with `adb install -r build/app/outputs/flutter-apk/app-release.apk`.

The first Gradle run downloads Gradle, the Android Gradle Plugin and the Flutter
engine artifacts (~1–2 GB). On a slow link, keep the build going by re-running the
same command — Gradle resumes from its cache in `GRADLE_USER_HOME`.

### Built artifacts (reference build)

| APK | Size | Use |
| --- | --- | --- |
| `app-arm64-v8a-release.apk` | 24.8 MB | modern phones |
| `app-armeabi-v7a-release.apk` | 21.8 MB | older 32-bit phones |
| `app-x86_64-release.apk` | 27.5 MB | Android emulators |
| `app-release.apk` | 63.5 MB | universal, every ABI |

All four are release builds signed with the debug key, `minSdk 24`,
`targetSdk 36`, package `com.example.tomato_doctor`, and bundle
`assets/model.tflite` (4.89 MB) plus `assets/metadata.json`.

## 4. iOS notes

The camera and photo-library usage strings are already in
`ios/Runner/Info.plist`:

```xml
<key>NSCameraUsageDescription</key>
<string>Take a photo of a tomato leaf so the app can diagnose it on-device.</string>
<key>NSPhotoLibraryUsageDescription</key>
<string>Choose a tomato leaf photo from your library so the app can diagnose it.</string>
```

`ios/` is generated but has not been compiled here — building requires macOS +
Xcode (`flutter build ios`).

## 5. Android build notes

The release build works with Flutter 3.50 / AGP 9 / Gradle 9.5. Three
workarounds in `android/` keep it that way:

| Where | Setting | Why |
| --- | --- | --- |
| `android/gradle.properties` | `kotlin.jvm.target.validation.mode=warning` | `tflite_flutter` compiles Java at 1.8 but Kotlin at 17; Kotlin 2.4 rejects the mismatch |
| `android/gradle.properties` | `android.uniquePackageNames=false` | `tensorflow-lite`, `-api` and `-gpu` 2.11 AARs share the manifest package `org.tensorflow.lite` |
| `android/build.gradle.kts` | `compileSdkVersion(36)` on every `android` subproject | `tflite_flutter` declares compileSdk 31, but its AndroidX deps need 33+ |
| `android/app/build.gradle.kts` | excludes `tensorflow-lite-gpu(-api)` | the app runs on CPU; the GPU AAR references classes R8 can't resolve |

`android/gradle.properties` also raises Gradle's HTTP timeouts/retries and pins
TLS 1.2, which is what finally got the toolchain downloads through a flaky link.

## Structure

```
lib/
├── main.dart                 # theme + app entry
├── config.dart               # API URL, thresholds, top-K
├── models/prediction.dart    # Prediction / ScanResult
├── services/
│   ├── tflite_service.dart   # offline inference (tflite_flutter)
│   └── api_service.dart      # HTTP multipart upload
└── screens/
    ├── home_screen.dart      # camera/gallery, engine switch
    └── result_screen.dart    # diagnosis, confidence bars, advice
```

## Notes

- `android:usesCleartextTraffic="true"` is for local HTTP during development.
  Remove it (or use HTTPS) before shipping.
- The on-device path expects the exported model to take `float32` 0–255 input
  of shape `[1, H, W, 3]` (128×128 in the reference build; the exact size is
  read from `assets/metadata.json`) and return `[1, 10]` softmax probabilities.
  Both are produced by `ml/export_tflite.py`.
