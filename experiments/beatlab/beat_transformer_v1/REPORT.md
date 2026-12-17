# Beat Transformer BeatLab integration report

## State

The adapter, per-recording cache command, checkpoint inference command, and swarm registration are implemented around pinned Beat Transformer revision `063667fc9e4e11507f9d76dc1154d9db953a85eb`. Upstream code is kept pinned and unchanged; a generated runtime overlay supplies BeatLab partition data and removes only the native entropy reseed in the stem-mixing augmentation path. Architecture, native target builder, RAdam/Lookahead, scheduler, loss, clipping, Spleeter feature extraction and DBN decoders remain native.

## Corpus coverage

The inventory includes **4,340** eligible recordings and excludes all 217 SMC plus 999 GTZAN recordings. All eligible rows have a Beat This spectrogram archive. **0** verified native 5-stem caches were found; **1,191** rows resolve to original audio; **3,149** require Beat This mel reconstruction; **0** are unavailable. The archives total 171.4 GB (0.156 TiB).

See `corpus-inventory.jsonl` and `corpus-coverage.json` for per-recording and per-dataset accounting. The inventory contains 30,184,799 Beat This source feature frames (about 194.7 audio hours at the native 44.1 kHz / 1024 hop). A float32 five-stem cache requires 77,273,085,440 bytes (71.96 GiB) for those frames, plus temporary reconstructed WAVs on the reconstruction route. Per-recording frame counts are in `corpus-inventory.jsonl`.

## Verified execution

- Original-audio Spleeter feature extraction produced native `(T,5,128)` tensors. Two samples took about 10–12 seconds each (CPU TensorFlow extraction; Spleeter graph disables TensorFlow GPU use).
- One short reconstruction plus Spleeter demix produced `(866,5,128)` in 34.4 seconds using fixed seed 1729 and smoke-only 8/20 iteration settings. Production defaults stay 64/80.
- Native model probe on GPU 0 completed forward, masked beat/downbeat and tempo losses, backward, gradient clipping, and an optimizer step on actual cached 5-stem data. Result is saved as `native-gpu-probe.json`.
- Three targeted adapter/cache tests passed.
- GPU host: four RTX A6000s; `analyze-smc` has CUDA 11.8/Torch 2.7.1, and the `wavebeat` environment has CUDA/Torch 1.7.1 plus madmom.

## Unresolved native loader and end-to-end smoke

The requested full native DataLoader training smoke did not complete. No existing environment contains both `madmom` and a compatible librosa/Numba under one Python runtime: `wavebeat` is Python 3.9 with Torch 1.7.1 and madmom but no librosa; `analyze-smc` is Python 3.10 with Torch 2.7.1, Spleeter, TensorFlow and librosa but no madmom. A cross-environment package bridge failed due incompatible NumPy/Numba binaries. The scheduler attempt correctly reported this import failure. No successful queued training checkpoint or checkpoint-based inference was produced.

## Throughput and estimates

The two original-audio measurements give a preliminary extraction baseline. The reconstruction smoke used fewer inversion iterations than production, so it is not a valid production throughput estimate. The cache storage total is computed from all archive frame counts. At the two original audio samples' measured 10–12 seconds each, original-audio demixing is provisionally about 3.9 hours for 1,191 recordings. At the single reconstruction smoke measurement (34.4 seconds, reduced 8/20 iterations), the reconstruction-route estimate is about 30.1 hours for 3,149 recordings; this is an optimistic lower-bound throughput proxy, not a production estimate for the default 64/80 iterations. Full production time must be benchmarked with the configured iteration budget. No full preprocessing or training was launched.

## Required next step

Provide or restore one compatible Beat Transformer research environment containing the pinned native dependencies (`madmom`, compatible librosa/Numba, Torch with RAdam, TensorFlow/Spleeter, and CUDA), then rerun native loader membership parity, one-epoch queued training, checkpoint load, and checkpoint inference.
