# NSC Android (Source Skeleton)

**Status:** Source-complete skeleton, **NOT build-verified in this sandbox** (no Android SDK/JDK/Gradle available here).

This module is the Android-native path for Neural Signal Catcher (NSC) 0.1.0.
It follows the official BrainFlow Android integration pattern (Java API + `brainflow-android.aar`).

## What this provides
- Android Studio/Gradle project skeleton.
- BrainFlow Synthetic Board acquisition example (no hardware required).
- Basic UI showing acquisition state, sampling rate, channel names, and a simple live sample counter/log.
- Local-only behavior (no automatic upload).
- Manifest permissions for future BLE board use (runtime-requested on Android 12+).

## What this does NOT claim
- No APK built in this environment.
- No on-device runtime verification performed here.
- No real EEG hardware validation.
- No thought/emotion/memory decoding.

## Prerequisites (on a machine with Android toolchain)
- Android Studio (recent)
- Android SDK Platform 34+ (or as configured)
- JDK 17+
- A physical Android 12+ device for BLE hardware tests (not required for Synthetic Board)

## BrainFlow dependency
Download `brainflow-android.aar` from the official BrainFlow release assets and place it at:

```
android/app/libs/brainflow-android.aar
```

Reference (official):
- BrainFlow Android tutorial: https://brainflow.org/2026-09-26-brainflow-android-tutorial/
- BrainFlowAndroidTest repo: https://github.com/brainflow-dev/BrainFlowAndroidTest
- BrainFlow releases: https://github.com/brainflow-dev/brainflow/releases (5.23.0 contains `brainflow-android.aar`)

The Python desktop prototype in this repo was verified with BrainFlow 5.24.0 (PyPI). The Android AAR should be matched to a compatible BrainFlow release (5.23.0+).

## Build (on Android Studio machine)
1. Open `android/` in Android Studio.
2. Place `brainflow-android.aar` in `app/libs/`.
3. Let Gradle sync.
4. Build/run on an emulator or device.

Or from command line (where Android SDK/Java are installed):

```bash
cd android
./gradlew assembleDebug
```

## Permissions
Declared for future BLE use (Android 12+ runtime permissions):
- `BLUETOOTH_SCAN` (with `neverForLocation`)
- `BLUETOOTH_CONNECT`

Legacy Bluetooth permissions are included with `maxSdkVersion=30`.

Synthetic Board does not require Bluetooth, but the permission flow is included for real BLE board integration.

## Notes
- Min SDK is set to 31 to align with BrainFlow's prebuilt Android native library requirement (per official BrainFlow Android tutorial).
- Serial-port BrainFlow boards are not supported on Android (per BrainFlow docs/tutorial).
- This project is intentionally minimal; the Python desktop app is the verified NSC 0.1 reference implementation.