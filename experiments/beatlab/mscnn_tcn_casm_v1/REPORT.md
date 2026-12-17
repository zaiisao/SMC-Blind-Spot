# BeatLab CASM MSCNN and TCN validation

## Outcome

BeatLab now registers `mscnn_casm` and `tcn_casm` beside the existing four adapters. Both adapters read Beat This features directly from the registry’s NPZ or per-recording NPY paths. They preserve the pinned CASM model classes, consume explicit BeatLab train/validation/test membership, mask downbeat loss when a recording lacks a complete downbeat annotation, write independent checkpoints, resume training state, and run checkpoint-selected inference. The implementation and exact model contracts are documented in [`docs/beatlab/mscnn-tcn-casm.md`](../../../docs/beatlab/mscnn-tcn-casm.md).

No released weights initialize controlled training. Training uses the separately named `beatlab_controlled_shift_tolerant_bce_v1` recipe because CASM has not released its backbone trainer or complete trainer state. It uses the pinned Beat This shift-tolerant loss and is not claimed as exact reproduction of the CASM training run.

## Corpus and frontend

The metadata-only audit checked all 4,340 eligible recordings across 14 NPZ archives. Every recording had the base feature and all 21 native pitch/tempo variants (22 arrays total). All base arrays had floating dtype, 128 bins, and frame counts matching the existing inventory. This audit read archive indexes and NPY headers; it did not extract or rewrite the corpus. The archives occupy about 171.4 GB in aggregate.

The CASM-pinned Beat This frontend was run on Simac and Candombe original audio and compared with the matching cached features. The frames and 128-bin dimensions matched exactly. Mean absolute errors were 0.000876 and 0.001287; the difference is within the expected float16 cache quantization and frontend numerical tolerance. Full per-recording values are in [`results/runtime-validation.json`](results/runtime-validation.json).

## Released checkpoints

Downloaded the public CASM MIREX MSCNN and TCN checkpoints into temporary storage, not the repository. Both loaded strictly into the pinned architecture and produced 1,001-frame outputs from the Simac example. On the same audio, BeatLab’s audio-to-logit path matched the native CASM wrappers exactly for both beat and downbeat logits (maximum absolute error 0 for each output). These checkpoints were used only as external inference references.

## Queued training and inference

The smoke partition is `beat-transformer-mixed-source-smoke`: ASAP and Simac train recordings, Candombe validation recording, no test recording. It includes one downbeat-annotated and one beat-only training recording. SMC and GTZAN are excluded by the partition’s policy and checked by each adapter.

Both one-epoch jobs succeeded concurrently through BeatLab’s queue on RTX A6000 GPUs 0 and 2 using the existing `beatlab-beat-transformer` environment (PyTorch 2.7.1+cu118, CUDA visible). They used reduced smoke backbones and 1,500-frame excerpts. A second queued epoch resumed both checkpoints; optimizer state was restored and every trainable tensor changed. The final continued checkpoints then ran through the adapter inference command: MSCNN direct peaks and TCN madmom DBN. Raw frame logits were saved in both outputs. CASM decoding was additionally exercised on a TCN checkpoint; applying DBN and CASM to one checkpoint retained identical raw logits.

The madmom DBN initially failed because its variable-length path candidates are passed through `np.asarray` under the installed NumPy. BeatLab applies a runtime-only candidate selection patch that retains the original first-maximum tie behavior. No upstream model or decoder files were changed.

## Tests

- `tests.test_casm_adapters tests.test_casm_runtime`: 8 passed.
- Existing `tests.test_beatlab`: 13 passed, including native BeatDataModule partition membership.
- Native released-checkpoint state loading, audio frontend, logits parity, queued one-epoch training, continuation, and checkpoint inference all completed in the configured research environment.

No full training, full-corpus preprocessing, MDM, or SheetSage2 work was run. The exact CASM training recipe remains unresolved until upstream publishes its training scripts or complete trainer configuration. The tutorial and papers distinguish the 2019 TCN, 2020 beat/downbeat/tempo TCN and CASM’s released StructBeat TCN; these architectures are not merged under one identity. See the cited sources in the model contract document.
