# EVA-Sonic Core — prototype 0.1

An independent six-output causal stereo neural separator research baseline. No external pretrained separator, model weights or paid separation SDK. Standard STFT, dense layers and softmax masks are established techniques, not a claim of a new invention. Training uses PyTorch; optional desktop file decoding uses FFmpeg. Native inference uses C++17 and its own FFT, dense-layer evaluation and overlap-add. No Android integration or APK is included.

**Do not use this as a working karaoke product yet.** Random weights are only used in the numerical self-test, never shipped as trained weights. No music quality or phone-speed results exist yet.

## Build and verify (Windows)

Install Python 3.11+, CMake, Visual Studio Build Tools (Desktop development with C++), and FFmpeg on PATH for file conversion. From this extracted folder in PowerShell:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy soundfile
cmake -S . -B build
cmake --build build --config Release
python tools/selftest.py build/Release/eva_sonic_cli.exe
```

Or upload this folder's contents to a **new** GitHub repository (including `.github/workflows/verify.yml`) and run **EVA-Sonic Core Verification**. This runs the numerical self-test, not a music-separation benchmark.

## Training inputs

Use aligned, legally licensed or self-recorded stems with rights for intended model training and commercial usage. Do not place the same song in train and val. All training stems must be stereo 44.1 kHz WAV, exact same length and alignment per song; absent instruments should have aligned silent WAVs. Assign any unlisted sound to `other`. No training data is bundled. Example:

```
data/train/song01/vocals.wav
data/train/song01/drums.wav
data/train/song01/bass.wav
data/train/song01/guitar.wav
data/train/song01/piano.wav
data/train/song01/other.wav
data/val/song99/vocals.wav
... (same six names for every song)
```

```powershell
python tools/train.py --train data/train --val data/val --out weights.eva
```

Training initializes from scratch. The best validation-loss checkpoint is exported to a simple little-endian native float32 format. CPU training may take substantial time. Representative data and held-out quality evaluation are required; no promise that this small architecture will separate well. The model uses shared stereo masks, preserving mixture phase and stereo channel differences within each bin, but overlapping sources and artifacts are possible. Mixture consistency is not evidence of source separation.

## Run with trained weights

```powershell
python tools/separate.py --cli build/Release/eva_sonic_cli.exe --weights weights.eva --input song.flac --out separated
```

Produces six stereo 44.1 kHz float WAVs and an instrumental mix. Desktop FFmpeg supports many formats (MP3, WAV, FLAC, AAC, ALAC, Ogg, Opus, etc., depending on build); not every proprietary codec or protected stream. This desktop adapter decodes the entire file to temporary PCM; the core itself runs incrementally in 256-frame hops. For live playback, the host must supply decoded PCM in that format, resample as needed, maintain delay alignment and flush/reset on track changes. Higher sample rates are resampled; the prototype does not promise bit-perfect hi-res output.

## Native runtime API

`eva_create(weights_path)`, `eva_process(ctx,in,out)`, `eva_reset(ctx)`, `eva_destroy(ctx)` are defined in `src/sonic.h`. Each hop takes 256 interleaved stereo float samples per channel and returns 256 frames of six stereo stems. Fixed algorithmic buffering delay 768 samples (~17.4 ms) excludes inference, decoding, resampling and playback queues. Feed three zero hops after the final padded hop and trim to the original length. API is synchronous and one context must not be called concurrently. No heap allocations inside the normal process loop. Model is approx. 1.9 MB decimal; target device latency, sustained thermal load, and speed must be measured. A 2x real-time speed or <1 s mic response is a target, not a measurement.

To cross-compile for Android after installing NDK and CMake:

```powershell
cmake -S . -B build-android -DCMAKE_TOOLCHAIN_FILE="$env:ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DCMAKE_BUILD_TYPE=Release
cmake --build build-android --target eva_sonic
```

Android cross-build has not been tested here. JNI, playback queue, model loading and end-to-end benchmarking are future integration steps. Do not replace the Echoryn workflow with this repo's workflow.

## Verification scope

The included self-test compares native output to independent NumPy FFT/overlap-add with the PyTorch model, checks output length, reconstruction and instrumental sum. Synthetic inputs and random weights are used only for mathematical checks. No claimed real-song separation quality. Next gate: train on authorized data and evaluate held-out songs, vocal leakage, per-stem SDR, inference real-time factor and temperature on target Android hardware. Only after that consider app integration.
