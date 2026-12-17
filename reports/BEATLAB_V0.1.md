# BeatLab v0.1 implementation report

## Implemented

- JSONL canonical recording registry and Beat This annotation importer. Times are retained as parsed floating point seconds; missing downbeats are represented by `null` plus an explicit availability flag.
- Deterministic explicit partition generation with inclusion/exclusion, original fold selection, seeded splits, custom lists, optional group splitting, disjointness validation, dataset counts, and a SHA-256 sealed portable manifest.
- Feature provenance registry that records representation and preprocessing without converting incompatible features.
- Adapter protocol and Beat This adapter that exports selected train/validation data into Beat This's native directory layout and invokes the native `launch_scripts/train.py` using `--data-dir`.
- Deterministic swarm expansion and command planning, a local execution hook, CLI, example YAML files, and tests.

## Upstream behavior and changes

The inspected Beat This data module scans the supplied annotation directory and reads native `single.split` or `8-folds.split` files. Its training entry point passes `test_dataset="gtzan"`, then calls `trainer.test` after fitting. The adapter therefore uses a generated isolated `--data-dir`, puts only train/validation annotations in it, translates validation into the native `val` label, and retains explicit test membership in a BeatLab sidecar manifest. This avoids reserved SMC/GTZAN model selection and automatic test behavior. Upstream source was not modified.

Native single-split training needs actual compatible spectrograms. Feature symlinks are made when available. Precomputed augmentation layouts and files are not synthesized; the adapter disables augmentations in generated commands pending complete native cache export. Native training semantics remain in charge of preprocessing targets, model, loss and optimizer.

## Not completed / unverified

Explore This and AlignBeat could not be fetched or inspected, so they are declared as registered-only in configuration; no behavior is claimed. AlignBeat scratch initialization remains an integration requirement. The new requested submodule layout/pins are not present because network access failed. Branch creation, commit, and push were blocked because `.git` is read-only in this sandbox; the requested branch `feature/beatlab` is therefore not active. Existing research changes were left untouched.
