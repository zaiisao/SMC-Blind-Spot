# BeatLab native GPU runtime validation

This campaign resumes validation after commit `981e80c`. It exercised the
native dataset modules and native `training_step` methods from the pinned
upstream source overlays. It ran on **2026-12-17** using only one small batch
per model. No Lightning `Trainer`, optimizer step, epoch, or full training run
was started.

## Research environments and assets

The following existing environments passed CUDA and dependency checks:

| Model | Configured environment | Python | Torch / CUDA build |
|---|---|---:|---|
| Beat This | `analyze-smc` | 3.10.20 | 2.7.1+cu118 / 11.8 |
| Explore This | `explore-this` | 3.10.22 | 2.6.0+cu124 / 12.4 |
| AlignBeat | `alignbeat` | 3.10.22 | 2.7.1+cu118 / 11.8 |

The `jaehoon_bt` environment was also found, but it is Python 3.8.20 and lacks
PyTorch Lightning, Pandas, `mir_eval`, and `einops`; it cannot run these native
training modules. BeatLab is configured to use `analyze-smc` for Beat This.
The environment aliases and roots are in [research.yaml](../environments/research.yaml).

With sandbox escalation, each selected interpreter reported
`torch.cuda.is_available() == True`, four visible devices, and GPU 0 as an
NVIDIA RTX A6000. `nvidia-smi` showed four RTX A6000 GPUs. Non-escalated calls
did not see the driver; the GPU checks and all three model probes below ran in
the host-visible execution context.

The annotation root is the existing pinned Beat This annotation submodule.
Importing revision `c3c47fd37d3074d9f8119f18bbf460f909609f22` produced 5,556
recordings across its 16 tracked datasets. The importer now excludes the
pre-existing untracked `sdedit/` and `sdedit_r3/` annotation directories, so
the registry and provenance match the pinned collection.

The feature root is `/disk1/jaehoon/beat_this_spect/done`. The selected
Ballroom feature bundle is the existing uncompressed `ballroom.npz` (5.7 GB);
BeatLab symlinked it into a temporary native tree and did not copy it. The two
recordings were:

- Train: `ballroom/ballroom_Albums-AnaBelen_Veneo-01`
- Validation: `ballroom/ballroom_Albums-Ballroom_Classics4-05`

The native BeatDataModules loaded exactly those train/validation IDs. Each
batch contained `[1, T, 128]` spectrograms, matching the native representation.
For this gradient check, tempo, pitch, and mask augmentation were explicitly
disabled in the smoke configuration; this does not change the adapter's native
defaults for ordinary experiments.

## Native forward, loss, and backward results

The reproducible runner is
[`scripts/beatlab/native_gradient_smoke.py`](../scripts/beatlab/native_gradient_smoke.py).
It invokes each architecture's own `training_step` under CUDA FP16 autocast,
which matches the upstream trainer's `precision="16-mixed"` setting, then
backpropagates the returned loss. It asserts finite loss, nonzero parameter
gradients, and exact native train/validation membership.

| Model | Excerpt | Finite loss | Sum of absolute parameter gradients | Device |
|---|---:|---:|---:|---|
| Beat This | 512 frames | 2.144600 | 1,521.2768 | RTX A6000 (`cuda:0`) |
| Explore This | 500 frames | 0.803845 | 110.2895 | RTX A6000 (`cuda:0`) |
| AlignBeat subset head | 500 frames | 87.192772 | 9,255.9412 | RTX A6000 (`cuda:0`) |

The gradient sums are smoke-test signals only; they are not comparative model
metrics. The runner reported zero optimizer steps and zero `Trainer.fit` calls.
Lightning emitted its expected warning that `self.log()` has no attached
Trainer in this direct one-step invocation. The AlignBeat encoder emitted its
existing nested-tensor warning; its forward, subset loss, and backward all
completed.

## Integration findings

- An initial direct Beat This forward without autocast failed because cached
  spectrogram tensors are FP16 while model weights are FP32. The native training
  script uses mixed precision. The reproducible validation runner now uses the
  same CUDA autocast context; the native forward/loss/backward passed. The
  production adapter remains unchanged and continues to invoke the native
  trainer's precision configuration.
- An exploratory Explore This check used 512 frames with a 50-frame grid
  window and failed the model's native divisibility constraint. Rerunning at
  500 frames passed. No adapter change was needed; future Explore This configs
  should keep excerpt lengths compatible with their native grid window.
- `environments/research.yaml` now selects each native Python even when the
  BeatLab CLI itself is launched from system Python. A dry-run plan confirmed
  the generated commands and provenance use the configured interpreter for
  each architecture. The adapter also defaults cleanly to the current Python
  when queried for environment requirements before command construction.
- The annotation importer now limits Git-backed imports to files tracked by
  the selected collection revision and rejects tracked annotation edits. This
  prevents uncommitted annotation directories from being mislabeled with the
  pinned collection revision.

The dataset/forward/loss/backward path was empirically verified for all three
pinned native models on GPU in this campaign. Concurrent one-epoch training,
checkpoint writing/loading/continuation, and inference were subsequently
verified; see [BEATLAB_QUEUE_PRODUCTION_VALIDATION.md](BEATLAB_QUEUE_PRODUCTION_VALIDATION.md).
Full SMC-excluded production training remains unlaunched.
