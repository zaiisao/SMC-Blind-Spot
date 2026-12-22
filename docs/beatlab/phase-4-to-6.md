# BeatLab phases 4–6 verification report

This report records current-code integration verification on the research server. It supersedes the earlier static-only status note.

## Unified inference

`beatlab infer MODEL` now accepts an explicit model or swarm configuration, explicit checkpoint, registry, partition, role, output, and physical GPU. It selects the configured Python interpreter, verifies the pinned source revision and model settings against adjacent BeatLab provenance, hashes the checkpoint into prediction/run identity, calls each model's native inference and decoder path, and serializes `beatlab.predictions.v1`. There is no pretrained-checkpoint fallback.

Six actual inference runs completed on physical GPU 2 using the configured model environments, cached features, and existing checkpoints. All returned zero failed recordings:

| Model | Records | Shared beat F | Shared downbeat F |
| --- | ---: | ---: | ---: |
| Beat This | 1 | 0.229885 | 0.086957 |
| Explore This | 1 | 0.256410 | 0.085106 |
| AlignBeat | 1 | 0.371859 | 0.095238 |
| MSCNN CASM | 2 | 0.214088 | 0.065185 |
| TCN CASM | 2 | 0.000000 | 0.000000 |
| Beat Transformer | 2 | 0.163793 | 0.031008 |

The three native Beat This family runs used the Ballroom train smoke member from the native campaign partition. The remaining runs used the two-record ASAP/SIMAC train role in the Beat Transformer smoke manifest. TCN's zero scores and empty/single-event `mir_eval` warnings are retained as observed output, not treated as inference failures.

### Numerical comparison with native inference

Predicted activations and decoded timestamps were compared against direct native model runs on identical checkpoints and inputs. Maximum absolute differences were:

| Model | Raw beat | Raw downbeat | Decoded beat | Decoded downbeat |
| --- | ---: | ---: | ---: | ---: |
| Beat This | 0 | 0 | 0 | 0 |
| Explore This | 0 | 0 | 0 | 0 |
| AlignBeat | n/a | n/a | 0 | 0 |
| MSCNN CASM | 0 | 0 | 0 | 0 |
| TCN CASM | 0 | 0 | 0 | 0 |
| Beat Transformer | 0 | 0 | 0 | 0 |

AlignBeat's native prediction path exposes decoded event times rather than the raw activation arrays used in this comparison. Standardized prediction files are in `/tmp/beatlab-unified-inference/` on the research server and contain explicit checkpoint paths and SHA-256 hashes.

Example commands (replace the paths with the intended run artifacts):

```bash
beatlab infer beat_this --config configs/models/beat_this.yaml \
  --checkpoint experiments/run/checkpoints/model.ckpt \
  --registry data/beatlab/recordings.jsonl \
  --partition experiments/partitions/smc-blind-spot.json --role test \
  --output experiments/predictions/beat-this-test.json --gpu 2 --execute

beatlab evaluate experiments/predictions/beat-this-test.json \
  --registry data/beatlab/recordings.jsonl \
  --partition experiments/partitions/smc-blind-spot.json --role test
```

## Shared evaluation

Evaluation invokes `mir_eval.beat.evaluate` in the actual configured Python environments (`mir_eval 0.8.2`). It requires exact membership for either the entire registry or a named partition role. Prediction timestamps must be finite, nonnegative, and ordered. Failed predictions, missing beat/downbeat references, unsupported outputs, and missing downbeat predictions have separate statuses.

The recorded metric parameters are `min_beat_time=5.0`, `f_measure_threshold=0.07`, `cemgil_sigma=0.04`, `goto_threshold=0.35`, `goto_mu=0.2`, `goto_sigma=0.2`, `p_score_threshold=0.2`, `continuity_phase_threshold=0.175`, `continuity_period_threshold=0.175`, and `bins=41`. Dataset and macro summaries are arithmetic means of the per-recording metric scores; recordings without a relevant reference or with an unsupported output are omitted from that metric's aggregation and retain their status in `per_recording`.

## Fresh training and explicit continuation

The physical host has four NVIDIA RTX A6000 GPUs. `nvidia-smi` reported GPU 2 at 17 MiB used before the small smoke run; the analyze-smc environment reported CUDA available and an RTX A6000. Other GPUs were left untouched.

Five model families were run through the current BeatLab queue using two train records (ASAP/SIMAC), one validation record (Candombe), seed 91, small model configurations, one epoch, one process on GPU 2:

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 \
  /home/sogang/mnt/db_2/anaconda3/envs/analyze-smc/bin/python -m beatlab.cli queue run \
  /tmp/beatlab-phase6-five.yaml \
  --registry experiments/beatlab/beat_transformer_v2/smoke-registry.jsonl \
  --gpu-pool 2 --state-file /tmp/beatlab-phase6-five-state.json --execute
```

The queue reported 5 succeeded and 0 failed. Explicit continuations from those newly produced checkpoints increased the total epoch limit from 1 to 2 with the same seed, partition, memberships, annotations, recipe, model settings, optimizer settings, and scheduler horizon. Both native Lightning checkpoints and CASM checkpoints restored their optimizer/scheduler states. All 5 continuation jobs returned 0. CASM's scheduler horizon remained 2 while its total epoch limit moved to 2, so the scheduler's scientific trajectory was not silently changed. The training histories and queue logs are under `/tmp/beatlab-phase6-fresh-20261223/` and `/tmp/beatlab-phase6-native-cont-20261223/`.

Beat Transformer fresh training was not run. Preparation rejected existing cache entries because their file hashes are valid but their recorded preprocessing implementation hash (`0a2f18f7…`) differs from the current checkout's hash (`761acfa2…`). The cache files and metadata were not modified. This is an intentional provenance rejection, not evidence of a model training failure. Beat Transformer native construction, checkpoint load, forward pass, decoder, serialization, evaluation, and numerical parity were verified separately using an existing checkpoint and cache accepted by its inference path.

## Regression and static checks

Commands run:

```bash
ruff format beatlab scripts/beatlab tests
ruff check beatlab scripts/beatlab tests
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 \
  /disk4/anaconda3/envs/beatlab-beat-transformer/bin/python -m pytest -q tests
```

Results: Ruff formatting completed; Ruff lint passed; the complete first-party suite reported **55 passed**, **13 subtests passed**, and **5 warnings** in 4.09 seconds. Warnings were upstream/dependency deprecations (madmom/pkg_resources and SciPy). No training tests were launched by pytest; the small explicit queue jobs above were separately authorized integration checks.

## Remaining limits

- Beat Transformer cache provenance currently prevents fresh training on the selected three-record smoke manifest. Rebuild or formally revalidate that cache in a future authorized feature-provenance task; this phase did not rewrite it.
- Inference verification uses small existing partitions and does not establish production throughput or broad-dataset quality.
- Native source is executed from pinned revisions/isolated overlays; first-party compatibility code remains responsible for the exact inference boundary and should continue to be covered by native-environment regression runs.
