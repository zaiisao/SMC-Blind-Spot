# BeatLab adapter, inference, and evaluation status

## Adapter and scheduler boundaries

All adapters accept `python_executable` consistently and provide the same planning methods: `pinned_revision`, `environment_requirements`, `prepare_data`, `training_command`, `inference_command`, `collect_artifacts`, `execution_environment`, and `provenance`. The scheduler owns model/partition/seed expansion and shared run provenance; model-specific runtime overlay and training metadata are returned by the adapter. The shared runner inherits the live process environment at launch and adds adapter variables and GPU assignment. Persisted queue plans contain only adapter additions, not the caller's full environment.

Queue state is protected by an exclusive per-state lock. Resume checks the pinned model revision and hashes configured checkpoint inputs before retrying. A running state after interruption still requires operator inspection.

## Standardized prediction and evaluation format

`beatlab.predictions.v1` is JSON with top-level `model`, `run_id`, and `recordings`. Each recording entry has `recording_id`, `checkpoint` identity, `beat_times_seconds`, optional `downbeat_times_seconds`, `decoder`, `native_fps`, and optional `raw_activations` or model-specific values. A failed entry must use `status: "failed"` and is rejected by shared evaluation rather than silently dropped. `beatlab evaluate PREDICTIONS --registry REGISTRY` checks exact registry membership and reports per-recording, per-dataset and macro metrics. Missing downbeat references are marked in the per-recording status. Continuity metrics use `mir_eval.beat.evaluate`; install/use that package in the evaluation environment.

The native inference commands remain available on the adapters. A unified prediction writer and end-to-end adapter inference smoke test are still needed before treating this interchange format as complete for all six models. In particular, each adapter must explicitly supply a trained checkpoint and map native outputs into the shared format.

## Verification boundary

Ruff format, Ruff lint, bytecode compilation, and synthetic prediction-schema/shared-runner checks passed in the current execution environment. The environment has no visible NVIDIA device nodes and `nvidia-smi` cannot communicate with a driver. Its available Python interpreters lack pytest, NumPy, PyYAML, PyTorch, librosa, and mir_eval; offline package installation also failed. Consequently no model forward pass, checkpoint load, numerical parity comparison, or complete regression-suite result is claimed.
