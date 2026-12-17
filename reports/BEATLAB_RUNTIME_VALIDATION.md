# BeatLab runtime validation

Validation was run on `feature/beatlab` at `c25687a` before this report commit.
No training, inference, or GPU workload was started.

## Environment

- Interpreter: `/usr/bin/python3`, Python 3.8.10. The package declares Python
  >=3.10.
- Available: PyYAML 5.3.1.
- Missing: Torch, NumPy, Pandas, and PyTorch Lightning.
- `nvidia-smi` result: `NVIDIA-SMI has failed because it couldn't communicate
  with the NVIDIA driver.` No GPU visibility or CUDA environment was verified.

## Checks run

| Check | Result |
|---|---|
| `python3 -m unittest -v tests/test_beatlab.py` | 12 tests run: 11 passed, 1 skipped |
| `python3 -m compileall -q beatlab tests` | Passed |
| `python3 -m beatlab.cli --help` | Passed |
| `python3 -m beatlab.cli dataset import --help` | Passed |
| `git diff --check` | Passed |
| Generated overlays for Beat This, Explore This, AlignBeat | Passed: each came from its pinned commit; training script patch applied and Python compiled |
| Native BeatDataModule membership parity | Skipped: required dependencies are missing |

The passing fixture tests cover annotation timestamp precision, unavailable
downbeats, registry asset resolution and duplicates, SMC/GTZAN exclusion,
manifest hash and membership validation, group isolation, deterministic and
idempotent native layout generation, explicit train/validation membership,
augmentation defaults and missing variants, native argument generation,
AlignBeat scratch/checkpoint initialization, provenance, and distinct run
directories.

## Native entry-point startup probe

The generated Beat This overlay used pinned revision
`c8c320e84f1a4e5b291327debe754734ea802afc`. Running its native entry point with
`--help` failed before argument parsing:

```text
/usr/bin/python3 <temporary-run>/native_overlay/launch_scripts/train.py --help
ModuleNotFoundError: No module named 'torch'
```

Thus command-line compatibility is verified against the pinned source by
generating and compiling the adapted script and checking its parser flags, but
the native process could not start in this environment. Full native
At this historical system-Python checkpoint, native DataModule parity, model
initialization, training, checkpoint output, and inference were still
unverified. They were subsequently exercised in the declared research
environments; see [BEATLAB_QUEUE_PRODUCTION_VALIDATION.md](BEATLAB_QUEUE_PRODUCTION_VALIDATION.md).

## Repository state

Explore This and AlignBeat are pinned under `third-party/`. The pre-existing
modified Beat This checkout and untracked annotation assets were inspected and
preserved; the adapters read clean sources from the parent-pinned Git objects.
Details and exact file names are recorded in
[UPSTREAM_REVISIONS.md](../external/UPSTREAM_REVISIONS.md). Existing research
worktree changes were not included in the report commit.
