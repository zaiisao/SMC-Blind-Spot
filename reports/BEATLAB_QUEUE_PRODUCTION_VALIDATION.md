# BeatLab queue, checkpoints, inference, and production dry-run

This campaign continued from `578d3e3` on 2026-12-17. No production model
training was launched.

## Three concurrent training jobs

The persistent queue ran one reduced one-epoch native job for each model on
separate RTX A6000 devices. Each used the same two-record Ballroom partition,
batch size one, 64-wide one-layer models, and the native environment selected
in `environments/research.yaml`.

| Model | GPU | Queue result | Checkpoint |
|---|---:|---|---:|
| Beat This | 0 | succeeded, exit 0 | 10.9 MB |
| Explore This | 1 | succeeded, exit 0 | 15.5 MB |
| AlignBeat | 2 | succeeded, exit 0 | 8.0 MB |

All three queue records started at `2026-12-17T13:43:43Z`; they finished within
seven seconds. Native logs reported CUDA in use and `test_after_training=False`.
Their isolated logs and checkpoints are under
`/tmp/beatlab-native-campaign-c25687a/concurrent-queue-runs/`.

The persisted queue uses schema `beatlab.queue.v2`. A credential-like
`BEATLAB_QUEUE_SENTINEL` was present in the scheduler's process environment
while it ran; the state JSON did not contain that value, any environment
mapping, or an environment key in the stored run plan. Queue plans retain the
command and resolved run provenance. At launch, the worker rebuilds the native
overlay `PYTHONPATH` from the command and inherits the current process
environment without writing it to state. Reading an older `beatlab.queue.v1`
state also strips its saved environment mapping and atomically upgrades it to
v2 before status display or resumption.

## Checkpoint loading and continuation

The native inference entry points loaded the checkpoints from the concurrent
jobs and ran on the existing Ballroom feature excerpt (1508 frames):

| Model | Native inference path | Returned output |
|---|---|---|
| Beat This | `beat_this.inference.Spect2Frames` | finite beat and downbeat logits, each `(1508,)` |
| Explore This | `explore_this.inference.load_model` and `split_predict_aggregate` | finite beat activation, downbeat activation, and grid mask, each `(1508,)` |
| AlignBeat | `PLBeatThis.load_from_checkpoint` and `subset_predict_piece` | finite decoded beat and downbeat times, each 189 events |

Lightning continuation was then run through the BeatLab queue from each saved
checkpoint, increasing `max_epochs` from one to two. The resulting checkpoints
advanced from epoch 0 to epoch 1 and retained optimizer state:

| Model | Global step before → after | Continuation |
|---|---:|---|
| Beat This | 2 → 4 | succeeded |
| Explore This | 1 → 2 | succeeded |
| AlignBeat | 1 → 2 | succeeded |

The native Beat This and Explore This resume attempts initially failed because
PyTorch's weights-only loader rejected the `pathlib.PosixPath` stored in these
Lightning checkpoints. The versioned runtime overlay
`beatlab-native-paths-membership-no-test-safe-resume-v2` now adds only
`PosixPath` to PyTorch's safe globals when a resume checkpoint is supplied; it
does not disable weights-only loading. Both continuations then logged
“Restored all states” and completed epoch 1. The clean pinned AlignBeat trainer
already has its own checkpoint loading behavior and also completed epoch 1.

The native Beat This inference helper has the same safe-unpickler constraint.
For this check, its locally produced checkpoint loaded successfully after
adding `PosixPath` to the safe-global allowlist. No upstream checkout was
modified.

## Queue state safety

The queue now stores no process environment map. It does not persist
`CUDA_VISIBLE_DEVICES`, `PYTHONPATH`, proxy settings, tokens, or unrelated
environment variables. The queue run above directly checked the serialized
state for the sentinel and found no environment object. Queue status records
include each job's status, GPU, attempt count, return code, failure detail,
timestamps, and log path.

## First SMC-excluded production dry-run

The fixed partition is
[`configs/partitions/smc_blind_spot.json`](../configs/partitions/smc_blind_spot.json),
generated from the pinned 5,556-record registry with the existing
`exclude_datasets: [smc, gtzan]` policy. Its SHA-256 is
`97388c7acd63d75caf412d4e5277b6827e70faf92f94713a9ccb07dde384ad8d`.
The dry-run used the committed model matrix in
[`configs/swarms/smc_excluded_first.yaml`](../configs/swarms/smc_excluded_first.yaml)
and completed `beatlab swarm plan` for all three adapters. It wrote only
temporary prepared trees under `/tmp/beatlab-validation-578d3e3/`; it did not
run a trainer.

| Dataset | Included recordings |
|---|---:|
| ASAP | 473 |
| Ballroom | 685 |
| Beatles | 180 |
| Candombe | 35 |
| Filosax | 48 |
| Groove MIDI | 336 |
| GuitarSet | 180 |
| Hainsworth | 222 |
| Harmonix | 911 |
| HJDB | 235 |
| JAAH | 113 |
| RWC | 226 |
| SIMAC | 595 |
| TapCorrect | 101 |
| **Included total** | **4,340** |

GTZAN's 999 and SMC's 217 recordings were excluded. The fixed manifest assigns
3,472 recordings to train, 434 to validation, and 434 to test. All 4,340
included annotation paths and feature archives exist. The 14 feature bundles
are uncompressed NPZ files totaling 171,427,549,748 bytes (about 159.6 GiB).
All 4,340 recordings have the base feature plus all 11 native pitch variants
and 10 tempo variants required by the native augmentation defaults. Feature
arrays are linked from the existing bundles; the three prepared run trees
contain exactly 3,472 train and 434 validation members each, with zero missing
annotation links.

### Planned model settings and work estimate

The committed matrix is a single seed (`0`) with three independent runs. It
uses native 512-wide, six-layer models and batch size 8, with gradient
accumulation 8 and 1500-frame excerpts. Beat This and Explore This use 100
epochs; AlignBeat uses 20. Validation runs every five epochs, and native tempo,
pitch, and mask augmentation defaults remain enabled. Optional `torch.compile`
is disabled in the plan because the earlier Beat This smoke hit a generated
backward stride assertion; this does not change the training objective.
AlignBeat uses its native subset head and scratch initialization.

Training lengths were read from the NPY headers without loading feature
arrays. At the native 0.65 length oversampling factor, the 3,472 train
recordings expand to 10,852 excerpts. At batch size 8 with the native
`drop_last=True` loader, this is 1,356 batches per epoch. With eight-batch
gradient accumulation, the estimated optimizer updates are:

| Model | Epochs | Estimated updates/epoch | Estimated total updates |
|---|---:|---:|---:|
| Beat This | 100 | 170 | 17,000 |
| Explore This | 100 | 170 | 17,000 |
| AlignBeat | 20 | 170 | 3,400 |

Validation has 55 batches at batch size 8. The native 1,000-step warmup spans
about six epochs at this estimate. The configured queue pool has four GPUs,
allowing these three runs to use one GPU each. The host has four 48-GiB RTX
A6000s. The smoke runs used reduced models, so full-model peak VRAM and wall
time remain unprofiled; the update counts above are data-loader estimates, not
a runtime promise.
