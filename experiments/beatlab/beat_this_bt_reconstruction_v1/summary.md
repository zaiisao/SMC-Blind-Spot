# Beat This spectrogram reconstruction paired evaluation

## Data and execution

A frozen manifest contains 100 matched original recordings, Beat This annotations, and existing Beat This log-mel feature members. The sample spans ASAP (15), Candombe (10), Groove MIDI (15), GuitarSet (12), RWC (12), Simac (22), and TapCorrect (14). SMC and GTZAN recordings and assets are excluded. Of the selected original audio files, 50 are stereo 44.1 kHz, 35 mono 44.1 kHz, and 15 stereo 48 kHz; 78 recordings have Beat This downbeat annotations. The manifest SHA-256 is `9bb50005a5884546e8189e69564c9ae7899dcf5754a9d90c67882cd1b96a0bb6`; its individual original audio, annotation, and selected NPZ member hashes all verified before final reporting.

Condition A is the original audio resampled for native Beat Transformer inference. B follows pinned Beat This inference preprocessing: arithmetic channel mean, soxr resampling to 22,050 Hz, then soxr resampling to 44,100 Hz and stereo duplication for Spleeter. C reconstructs the mono waveform from the existing Beat This log-mel feature, then soxr resamples it to 44,100 Hz and duplicates it for Spleeter.

All 300 condition passes completed through the native Spleeter five-stem masked-STFT and Beat Transformer inference path. PyTorch inference used GPU 2 (RTX A6000) in the `analyze-smc` environment; the repository’s native TensorFlow Spleeter wrapper kept TensorFlow on CPU. Beat Transformer fold 0 and the same model/inference settings were used for all conditions. No model parameters were updated and no training was launched. The selected seven datasets do not appear in the native Beat Transformer training audio lists, so there is no evaluated recording or dataset overlap.

**Pretrained-checkpoint caveat:** the released Beat Transformer fold checkpoints were trained using a corpus that includes SMC and GTZAN. Those datasets are absent from this experiment’s frozen recording manifest and evaluation assets, but their historical influence remains in the pretrained weights. Avoiding that influence would require a different pretrained checkpoint or retraining.

## Measurement details

Beat and downbeat timestamps were decoded with Beat Transformer's native madmom DBNs at 44,100/1,024 frames per second, 55–215 BPM, transition lambda 100, observation lambda 6, and threshold 0.2. Beat F-measure, CMLt, and AMLt use `madmom.evaluation.beats.BeatEvaluation`; downbeat F-measure is computed only for the 78 recordings with annotated downbeats. Tempo-head performance is absolute BPM error against the median annotated inter-beat interval. Paired timestamp delta is the symmetric mean nearest-event difference between decoded beat lists. Stem cosine similarity flattens the aligned common frame prefix per stem. The C−A beat F confidence interval uses 10,000 paired recording bootstrap samples with seed 20261218.

## Paired results

| Contrast | Beat F Δ | Downbeat F Δ | CMLt Δ | AMLt Δ | Tempo absolute-error Δ (BPM) | Mean paired beat-time delta |
|---|---:|---:|---:|---:|---:|---:|
| B − A | −0.0011 | −0.0112 | −0.0005 | +0.0005 | +0.10 | 0.0100 s |
| C − B | −0.0051 | +0.0132 | +0.0112 | −0.0181 | −2.72 | 0.0279 s |
| C − A | −0.0061 | +0.0020 | +0.0107 | −0.0176 | −2.62 | 0.0275 s |

Per-dataset mean C−A beat F differences are:

| Dataset | N | Mean ΔF |
|---|---:|---:|
| ASAP | 15 | −0.0108 |
| Candombe | 10 | −0.0088 |
| Groove MIDI | 15 | −0.0104 |
| GuitarSet | 12 | +0.0455 |
| RWC | 12 | −0.0081 |
| Simac | 22 | −0.0286 |
| TapCorrect | 14 | −0.0021 |

The recording-bootstrap 95% confidence interval for C−A beat F is **−0.0233 to +0.0100** (10,000 resamples, seed 20261218). Mean beat F is 0.6929 for A, 0.6918 for B, and 0.6868 for C. The interval includes zero; this experiment does not show a clear aggregate beat F degradation. Downbeat F is 0.5091, 0.4979, and 0.5111 for A/B/C. Tempo-head mean absolute error is 23.65, 23.75, and 21.03 BPM for A/B/C.

The direct 22,050 Hz reconstruction round-trip log-mel error has mean MAE 0.0468 (median 0.0433, range 0.0285–0.0901) and mean RMSE 0.1196 (median 0.1107, range 0.0704–0.2300) across 100 recordings.

Mean stem-feature cosine similarity is:

| Stem | A/B | B/C | A/C |
|---|---:|---:|---:|
| Vocals | 0.6265 | 0.3821 | 0.3367 |
| Piano | 0.6739 | 0.1694 | 0.1521 |
| Drums | 0.7898 | 0.4741 | 0.4742 |
| Bass | 0.6514 | 0.4201 | 0.3595 |
| Other | 0.6921 | 0.5259 | 0.4707 |

Per-dataset condition means and paired deltas are in `aggregate_summary.csv`. The ten largest C−A beat F decreases are:

- Simac `simac_blues_roots_wednesday_night_prayer_meeting`: −0.5517
- GuitarSet `04_BN2-131-B_comp_mix`: −0.2205
- RWC `rwc_classical_CD6_07`: −0.1172
- ASAP `Bach_Prelude_bwv_846_Shi05M`: −0.1058
- Groove MIDI `drummer5_session2_17_latin-brazilian-samba_110_beat_4-4`: −0.0812
- Candombe `zavala.muniz.2014_52`: −0.0648
- RWC `rwc_classical_CD6_04`: −0.0637
- Simac `simac_Bela_Bartok_07-The_Miraculous_Mandarin_7.1_Agitato_7.2_Molto_moderato`: −0.0541
- ASAP `Chopin_Etudes_op_25_1_TuanS04M`: −0.0522
- TapCorrect `035_youtube_NCnT_grZvLE`: −0.0507

All 100 recording-level rows are in `per_recording_evaluation.csv`.

## Artifacts

- `recordings.json` and `recordings.sha256`: frozen recording IDs, source paths, annotations, feature archive keys, ground truth, and content hashes.
- `config.yaml` and `provenance.json`: fixed reconstruction/model settings, parent and upstream revisions, software versions, device, and checkpoint hashes.
- `per_recording_evaluation.csv`: condition metrics, paired differences, timestamp deltas, and stem similarity for every recording.
- `per_condition_evaluation.csv`, `aggregate_summary.csv`, and `reconstruction_roundtrip.csv`: condition, dataset, aggregate, and reconstruction measurements.
- `audio_examples/`: 12-second A/B/C FLAC examples from ASAP, Candombe, Groove MIDI, and Simac; `examples.csv` records their offsets and sample rates.
- Reusable scripts: `scripts/beatlab/reconstruct_beat_this.py`, `scripts/beatlab/beat_transformer_infer.py`, `experiments/beatlab/beat_this_bt_reconstruction_v1/scripts/run_reconstruction_experiment.py`, `experiments/beatlab/beat_this_bt_reconstruction_v1/scripts/measure_reconstruction_roundtrip.py`, `experiments/beatlab/beat_this_bt_reconstruction_v1/scripts/evaluate_reconstruction.py`, `experiments/beatlab/beat_this_bt_reconstruction_v1/scripts/create_audio_examples.py`, and `experiments/beatlab/beat_this_bt_reconstruction_v1/scripts/write_experiment_provenance.py`.
