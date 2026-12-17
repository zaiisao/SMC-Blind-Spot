# Beat Transformer integration and runtime validation

## Implemented and verified

BeatLab integrates pinned Beat Transformer revision `063667fc9e4e11507f9d76dc1154d9db953a85eb` through a generated runtime overlay. The overlay replaces upstream hardcoded fold loading with explicit partition membership and shared recording-level feature paths. Native `train()` and `evaluate()` remain in use; the upstream `train()` AST is identical to the pinned source. The overlay preserves native RAdam, Lookahead, BCE losses, validation scheduler, clipping, target builder, and stem-mixing augmentation. It removes only the augmentation path's entropy reseed, allowing the BeatLab per-epoch seed to govern NumPy randomness. Evaluation skips the downbeat decoder when a validation sample has no downbeat labels.

The tempo-bin boundary now rejects invalid values before array indexing. Native loader fixtures with zero and one beat both produce all-masked tempo targets (`-1`) without writing into the final tempo bin. The adapter has no SMC/GTZAN blacklist; the controlled partition declares both exclusions in its policy and the adapter enforces that policy.

Feature loading uses shared per-recording NPY files with NumPy memory mapping. Native NPY files are read in place; native NPZ members are converted once into the shared cache because compressed members cannot be memory mapped. Production demix cache entries are reused only when cache identity, feature checksum, pipeline version, Spleeter provenance, and production profile validate. The cache key contains source audio SHA-256 or Beat This archive/member identity, reconstruction settings, preprocessing/dependency versions, pinned model revision, and Spleeter shard hashes. Large Beat This archives are not fully rehashed per recording: source identity uses archive stat provenance plus member CRC/size.

## Dedicated training environment

A dedicated environment is configured in `configs/environments/beat_transformer.yaml` and used by the queued validation runs:

- Python 3.10.20, NumPy 1.24.3, Torch 2.7.1+cu118, librosa 0.11.0, madmom 0.16.1, TensorFlow 2.12.1, Spleeter 2.4.2.
- CUDA is visible in the environment; four RTX A6000 devices were detected. The queued training and inference checks used GPU 0 (`NVIDIA RTX A6000`).
- Madmom 0.16.1 needs a `sitecustomize` compatibility shim for removed Python collections and NumPy aliases. This shim is installed only in the dedicated environment/runtime overlay.
- TensorFlow in the feature extraction environment does not see the host CUDA driver, so Spleeter demixing ran on CPU. Torch reconstruction/training/inference used CUDA. The feature extraction environment remains separate from the training environment.

See `results/environment-check.json` for versions and visible devices.

## Small mixed-source execution

A frozen three-recording smoke partition tests explicit native membership: ASAP and Simac train; Candombe validates. Simac is beat-only; ASAP and Candombe have downbeat annotations. The partition policy excludes SMC and GTZAN. Feature inputs mix reconstructed Beat This spectrogram sources (ASAP and Simac) with original audio (Candombe).

- Dedicated-environment queued epoch 1 succeeded on GPU 0. The native data loader's exact recording-key parity guard passed before training; native train and validation loops completed.
- A second queued job loaded the checkpoint, optimizer, scheduler, and RNG state and began at epoch 2; it succeeded on GPU 0.
- Native inference from the continued checkpoint succeeded on CUDA:0, producing 367 beat and 367 downbeat events from `(6224, 5, 128)` features.
- The checkpoint is kept in the runtime output directory, not committed. Its queue, logs, provenance, partition, and membership evidence are committed under `results/`.

## Production feature benchmark and corpus inventory

The original inventory resolved no Candombe or Simac audio because their files are stored under nested roots with normalized names. Reconciliation against the frozen reconstruction experiment manifest verified 100 matching original audio paths, including 10 Candombe and 22 Simac recordings. Across 4,340 eligible recordings, 1,223 have a resolved original audio file, 3,117 need spectrogram reconstruction if no cached native feature is available, and 3 production-profile recording caches are verified. SMC (217) and GTZAN (999) are excluded by controlled partition policy. Every eligible recording has a Beat This feature archive; none of those archives has native five-stem `(T,5,128)` features.

Production settings were benchmarked with fixed seed 1729, 64 Griffin–Lim iterations, and 80 mel inverse iterations:

| Recording | Route | Reconstruction | Spleeter demix | Output |
|---|---|---:|---:|---|
| ASAP Bach Fugue | Beat This reconstruction | 1.80 s | 8.10 s | `(6360,5,128)` |
| Simac Bernstein | Beat This reconstruction (warm Spleeter process) | 0.17 s | 0.69 s | `(866,5,128)` |
| Candombe Zavala | Original audio | — | 4.11 s | `(6224,5,128)` |

Reconstruction used CUDA; Spleeter used TensorFlow CPU in the feature environment. The large ASAP reconstruction ran at about 82x real-time; the 20-second warm Simac reconstruction was faster. Spleeter throughput was about 18x real-time on the cold ASAP process, 29x on warm reconstructed Simac, and 35x on Candombe. Extrapolating inventory durations at this mixed measured rate gives approximately 1.2 h reconstruction + 5.4 h reconstructed-route demixing + 1.8 h original-route demixing (about 8.5 serial hours). This uses three style-biased samples and includes one cold Spleeter process start; process startup frequency, clip duration, corpus I/O, and cache writing can change the estimate. Treat it as an initial planning estimate, not a measured full-corpus schedule.

At native 44.1 kHz / 1024-hop output cadence, the inventory implies approximately 61.99 GiB for float32 five-stem feature arrays, plus transient reconstructed WAVs. The estimate converts source feature frames using the Beat This 22.05 kHz / 441-hop and Beat Transformer 44.1 kHz / 1024-hop rates; edge-frame trimming may shift the final total. `corpus-inventory.jsonl` and `corpus-coverage.json` contain per-recording availability and estimates. Cache identity also carries source-code hashes, so the benchmark caches were refreshed after the provenance identity was strengthened; `results/provenance-reconciliation.json` confirms the feature tensor hashes used by queued training remain identical.

## Tests and remaining limits

The scoped BeatLab adapter/native integration tests pass: **6 passed**. They cover native NPZ conversion to shared mmap cache, exclusion policy, native training-function preservation, augmentation defaults, and zero/one-beat tempo masking. The full repository `pytest -q` attempt fails during collection in unrelated AlignBeat and Beat This submodule tests because their package import layout and duplicate test module names conflict in a repository-wide collection; it does not invalidate the scoped passing tests.

No full training, production swarm, or full-corpus feature preprocessing was started. The measured benchmark covers three recordings only. A production cache still needs per-recording scheduling and monitoring before the estimated preprocessing window can be treated as a plan.
