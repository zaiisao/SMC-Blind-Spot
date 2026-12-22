# Beat This reconstruction → Beat Transformer paired experiment

This directory contains the frozen experiment input and final paired evaluation artifacts. The per-recording manifest was frozen before the corrected full evaluation, and its SHA-256 is recorded next to it. It includes 100 recordings from ASAP, Candombe, Groove MIDI, GuitarSet, RWC, Simac, and TapCorrect. SMC and GTZAN are excluded. Ballroom/Hainsworth source links on this host did not resolve, so the matched sample spans seven datasets.

## Reproduction

Use the existing `analyze-smc` research environment, which includes PyTorch, torchaudio, TensorFlow, Spleeter, librosa, soxr, and soundfile. The native inference pass is launched with:

```sh
/home/sogang/mnt/db_2/anaconda3/envs/analyze-smc/bin/python \
  experiments/beatlab/beat_this_bt_reconstruction_v1/scripts/run_reconstruction_experiment.py \
  --output-dir /disk1/jaehoon/beatlab_experiments/beat_this_bt_reconstruction_v3 \
  --device cuda:2 --execute
```

The script validates the manifest hash, refuses execution unless explicitly passed `--execute`, and caches predictions by recording and condition. The frozen model is Beat Transformer fold 0. None of the seven selected dataset names occur in the native Beat Transformer training audio lists. All three conditions use the same native Spleeter five-stem masked-STFT extraction, feature conversion, model, and decoding configuration. No parameters are updated.

The reconstruction implementation in `scripts/beatlab/reconstruct_beat_this.py` follows the pinned Beat This `LogMelSpect` at `c8c320e`: 22,050 Hz, 1024-point centered Hann STFT, 441 hop, frame-length normalization, 128-bin unnormalized Slaney mel filters, magnitude, and `log1p(1000*x)`. It uses `expm1(x)/1000`, nonnegative mel inverse iterations, and fixed-seed Griffin–Lim. Resampling and mean downmix for condition B follow the pinned Beat This inference code (`soxr` and arithmetic channel mean).

## Verified setup and scope

- Host: four RTX A6000 GPUs; the full run uses GPU 2 for PyTorch inference. Spleeter's native TensorFlow graph is configured to use CPU, matching the repository wrapper.
- Environment: `analyze-smc`; PyTorch 2.7.1+cu118, torchaudio 2.7.1+cu118, TensorFlow 2.12.1, librosa 0.11.0, mir_eval 0.8.2, and Spleeter installed in that environment.
- Beat Transformer submodule: `063667fc9e4e11507f9d76dc1154d9db953a85eb`; fold 0 checkpoint SHA-256 is in `provenance.json`.
- The original Beat This worktree has local modifications, but reconstruction parameters were read from the pinned commit with `git show c8c320e`; no uncommitted upstream change is required.
- No Beat Transformer training was launched.

The completed results below distinguish full native inference from the reconstruction round-trip check. See `summary.md` for metrics and any remaining limitations.

**Checkpoint caveat:** the released Beat Transformer fold checkpoints were trained on a corpus that includes SMC and GTZAN. Neither dataset contributes recordings, annotations, or feature assets to this evaluation; the selected datasets are absent from the checkpoint training audio lists. The pretrained weights were used unchanged.
