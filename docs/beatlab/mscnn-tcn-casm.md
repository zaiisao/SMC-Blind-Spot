# BeatLab MSCNN and TCN CASM adapters

## Pinned code and model identity

BeatLab uses CASM commit `e2366610089b0cf2033c9d3f8a27a0574ab3ca2a` as a submodule. The MSCNN implementation is the released `MultiscaleMultitaskCNN` in the CASM-pinned Beat This inference slice; it has a 128-bin batch-normalization input, a 1x1 stem, eight residual temporal blocks with parallel kernel widths 3/5/9/17 and cyclic dilations 1/2/4/8, and a two-logit beat/downbeat head. It has **1,266,434 parameters** in the released default configuration. CASM’s fork contains no piano-dynamics or change-point head.

Each MSCNN temporal block allocates four parallel Conv1d branches, concatenates them, then uses a 1x1 mixing projection with a residual connection. The feature tensor is passed as stored log-Mel values; the architecture itself applies BatchNorm over input features and internal activations. There is no external corpus normalization. This is CASM’s beat/downbeat adaptation of the multiscale model, not the current piano repository’s four-task MMoE `MultiTaskCNN`.

`tcn_casm` imports CASM’s `BeatTCN` from `mirex2026/mirex_pipeline/tcn_model.py`. This is CASM’s audited **StructBeat/MIREX TCN**, not the original 2019 beat-only TCN and not the 2020 multitask beat/downbeat/tempo TCN. It linearly maps 128 mel bins to the native 74-bin frontend, uses three convolution/max-pool stages, then eleven residual temporal blocks with paired dilations 1 through 1024. Its two heads produce beat and downbeat logits; the optional sum head only changes the beat logit. The released default has **65,962 parameters**. No tempo head or tempo loss exists in this architecture.

The TCN frontend uses 2D kernels `(3,3)`, `(1,10)`, `(3,3)` with frequency max-pooling by three after each stage. Its 11 residual blocks have 20 channels, kernel size 5, parallel dilations `d` and `2d` for `d=1,2,...,1024`, dropout 0.15 and a 1x1 residual projection/mixer. It has no explicit input normalization layer. The CASM checkpoint’s model hparams include the 74-band interpolation adapter; that part is required for strict state loading and inference parity.

Both models accept `(batch, frames, 128)` Beat This log-Mel tensors at 50 fps and return frame-aligned, **un-sigmoided logits**. The released CASM MSCNN and TCN checkpoints load strictly into these architectures. Public checkpoint containers use Lightning-style `hyper_parameters` and `state_dict` keys prefixed by `model.`. BeatLab checkpoints use `beatlab.casm-checkpoint.v1` and also store optimizer, scheduler, epoch, RNG, feature manifest and partition state.

## Feature compatibility and annotations

The adapters read the existing Beat This NPZ or per-recording NPY feature assets directly. Uncompressed NPZ members are indexed once per archive during preparation and addressed per recording during training; no archive or feature copy is written. Native `(frames, 128)` shape and floating dtype are checked before execution. Optional pitch/tempo variants are checked only when listed under the explicit `augmentation` configuration.

The CASM-pinned Beat This `LogMelSpect` frontend was run on original Simac and Candombe audio and compared with the cached `track.npy` arrays. Shapes matched exactly (1,001x128 and 7,222x128). Float16 cache quantization plus frontend numerical differences yielded mean absolute errors 0.000876 and 0.001287, respectively. The frontend is 22,050 Hz, FFT 1024, hop 441, 128 Slaney mel bins, 30–11,000 Hz, frame-length normalization, magnitude power 1, and `log1p(1000 * mel)`.

Annotations use the Beat This frame rule `round(time * 50)`. Beat-only examples retain beat targets while their downbeat loss mask is zero; padding frames are excluded from both tasks. Downbeat supervision is enabled only when a recording has an available, complete beat-position vector; partial/missing beat positions mask the downbeat task for that recording. Positive weights are estimated from train-role annotations and feature lengths only.

## Training recipe boundary

The CASM release provides inference implementations, released weights, and their recorded hyperparameters, but no train program, optimizer state, target-generation code, or MSCNN/TCN training scripts. The MIREX checkpoint metadata identifies AdamW, shift-tolerant weighted BCE and tolerance 3, and gives the model hyperparameters; TCN additionally records a cosine scheduler. The public MSCNN export records 1,500 epochs and the TCN export 120, but these exports omit optimizer and scheduler state. The CASM paper describes adaptation of the models/frontend and controlled dataset partitions, not a complete reproducible optimizer recipe. The current Beat This-style loss/optimizer details are therefore evidence about the released checkpoints, not evidence of their full original training histories.

The downloaded MIREX metadata records these settings:

| Backbone | Recorded optimizer | Learning rate / weight decay | Recorded task weighting | Other recorded settings |
|---|---|---|---|---|
| MSCNN | AdamW | 0.0008 / 0.01 | beat 19, downbeat 85 | 1,500 epochs, 1,000 warmup steps, shift-tolerant weighted BCE, sum head enabled |
| TCN | AdamW | 0.0008 / 0.01 | beat 19, downbeat 87 | 120 epochs, cosine scheduler, 1,000 warmup steps, shift-tolerant weighted BCE, `training_profile=beat_this` |

Batch size and the exact scheduler/warmup implementation are not present in the released trainer-stripped checkpoints. Their recorded positive weights are checkpoint metadata, not the train-only weights used by the controlled variant below.

BeatLab exposes `beatlab_controlled_shift_tolerant_bce_v1` as a **controlled-training variant**, not an exact CASM reproduction. It uses the pinned Beat This shift-tolerant BCE implementation (tolerance 3), AdamW, train-only estimated positive weights, masked beat/downbeat targets, deterministic seeded excerpts, and explicit augmentation configuration. Precomputed pitch and tempo variants are opt-in; tempo variants scale annotation times with the native Beat This convention. Mask augmentation is also opt-in. Defaults do not silently add augmentation. The production YAMLs use 30-second excerpts and the published backbone dimensions; the runtime smoke YAML deliberately reduces channels/layers/dilations and trains one epoch.

Training starts from scratch. A BeatLab checkpoint resumes model, optimizer, scheduler, epoch, and RNG state. A released CASM checkpoint can be selected explicitly for **inference only** through `inference_checkpoint`; it is not accepted as a controlled-training initialization. Raw frame logits are always saved. Decoder choice is separate from architecture and supports Beat This direct peaks, Beat This madmom DBN, and CASM decoding. Multiple decodings remain outputs of one checkpoint, not separate models.

## Related work and source boundaries

CASM is MIT-licensed in its submodule. Its vendored Beat This inference files retain the separate CPJKU MIT notice at `third-party/casm-beat-tracking/mirex2026/third_party/beat_this/LICENSE`. CASM’s decoder sources remain in the same CASM submodule. The separately inspected `piano-dynamic-estimation` repository is MIT-licensed, but its current `MultiTaskCNN` predicts piano dynamics and change points in addition to rhythm; it is not the CASM rhythm-only MSCNN and is not a runtime dependency. No piano-dynamics code is copied or submoduled. The tutorial repository is consulted as methodology rather than imported runtime code. `madmom` is an existing environment dependency used by the native DBN decoder; its implementation is not vendored here.

The pinned `madmom` DBN uses `np.asarray` on variable-length candidate paths, which raises under the configured NumPy version. The adapter applies a runtime-only one-line compatibility change to select the maximum candidate likelihood with Python `max`, preserving NumPy’s prior first-maximum tie behavior. The upstream checkout remains untouched.

The 2020 Böck–Davies TCN has beat, downbeat and tempo tasks and data augmentation; CASM’s released TCN used here has only beat/downbeat heads. It must not be described as reproducing the 2020 tempo task. The 2019 TCN likewise remains a different model.

References:

- CASM paper: <https://arxiv.org/abs/2610.09318>
- CASM pinned code and checkpoint protocol: <https://github.com/zhanh-he/casm-beat-tracking>
- Piano dynamics implementation reviewed for comparison: <https://github.com/zhanh-he/piano-dynamic-estimation>
- Davies, Böck and Fuentes ISMIR 2021 tutorial: <https://tempobeatdownbeat.github.io/tutorial/>
- Böck and Davies, “Deconstruct, Analyse, Reconstruct” (ISMIR 2020): <https://program.ismir2020.net/static/final_papers/223.pdf>
- CPJKU `madmom`: <https://github.com/CPJKU/madmom>

## Current limits

The controlled loop is intentionally a transparent BeatLab recipe. Exact CASM reproduction remains unresolved until upstream releases its training scripts or complete trainer configurations. The released MIREX checkpoint weights are external reference systems and their no-SMC/no-GTZAN protocol does not by itself establish independent BeatLab swarm membership.
