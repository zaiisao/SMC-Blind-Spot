# BeatLab v0.1 implementation and verification report

## Repository and submodule state

The requested `third-party/` convention is retained. Explore This and AlignBeat
are now pinned submodules. All revisions and the observed pre-existing dirty
submodule worktrees are listed in [UPSTREAM_REVISIONS.md](../external/UPSTREAM_REVISIONS.md).
Beat This source is built from the parent-pinned object, not the dirty working
tree. No existing research files or upstream submodule changes were discarded.

## Beat This integration

The clean parent-pinned Beat This trainer has no arbitrary data-root or
checkpoint-directory options, hardcodes GTZAN as the held-out dataset, and
always calls `trainer.test` after fitting. BeatLab generates an isolated
runtime overlay from that exact Git object and applies the versioned
`beatlab-native-paths-membership-no-test-v1` adaptation. It adds CLI options for
data and checkpoint directories, makes the native held-out dataset configurable,
and gates post-fit testing behind a Boolean option. BeatLab passes an empty
held-out dataset and disables post-fit testing. The `PLBeatThis`, native
`BeatDataModule`, losses, targets, optimizer, and training loop remain upstream
implementations; no upstream worktree is patched.

The adapter writes deterministic native annotation directories and `single.split`
files from the explicit manifest. Only train and validation members enter the
native training tree; explicit test IDs remain in the manifest and provenance.
Annotation and feature links are resolved from the registry. NPY per-recording
layouts and native uncompressed NPZ bundles are supported. Native tempo and
pitch augmentation defaults remain enabled unless overridden in model
hyperparameters. The adapter checks every required precomputed variant before
writing a run; missing variants fail with the recording and missing filenames.
Online mask augmentation remains controlled by the untouched native default.

## Connected pipeline and provenance

Planning verifies registry uniqueness, manifest SHA-256, recording membership,
role disjointness, counts, and group isolation where requested. It resolves the
annotation and feature assets for train/validation members, validates native
feature availability, prepares an idempotent native tree, generates an isolated
upstream source overlay, resolves a native command, and writes `provenance.json`.
Run IDs include complete manifest contents, registry digest, upstream and parent
revisions, model configuration, partition, and seed. Commands execute only with
`beatlab swarm run ... --execute`.

## Explore This and AlignBeat

Both adapters now use the shared data/provenance/runtime integration while
invoking their own pinned native training scripts. AlignBeat scratch
initialization is the default; checkpoint initialization supports its native
encoder or full-model loading flags. The pinned Beat This, Explore This, and
AlignBeat preprocessing modules have identical SHA-256 `5aaeefa811c2fd1340c8a45233af4c2e814720b65c2124e59e78538fed03b3bc`, supporting the shared feature-layout adapter. This verifies source identity for preprocessing, not successful full training for these architectures.

## Verification

`python3 -m unittest -v tests/test_beatlab.py`: 11 tests passed, 1 skipped.
Covered importer precision and missing downbeats, registry path resolution and
duplicate rejection, actual SMC/GTZAN partition exclusions, partition
disjointness/group checks/hash integrity, Beat This native data membership,
repeat preparation, missing augmentation feature rejection, augmentation
defaults, native command argument compatibility and test suppression, and full
pipeline provenance/run identity/output separation. Generated native overlays
for all three models from their pinned commits and verified their added CLI
arguments and Python syntax.

The actual upstream `BeatDataModule` parity test is present but skipped here:
the active Python environment lacks Torch, NumPy, and PyTorch Lightning. No GPU
training was started. Full trainer execution, checkpoint loading, and inference
remain unverified in an environment with the upstream dependencies and datasets.
