# BeatLab Phase 3 configuration and CLI

## Configuration structure

`configs/models/*.yaml` contains the shared model defaults. A swarm can reference a definition and override only the values it needs:

```yaml
models:
  - model_config: configs/models/beat_this.yaml
    overrides:
      hyperparameters:
        max_epochs: 40
seeds: [0, 1]
gpu: true
gpu_pool: [0, 1]
output_dir: experiments/beatlab/run
partitions:
  - name: blind_spot
    manifest: configs/partitions/smc_blind_spot.json
```

Overrides merge recursively into mappings such as `hyperparameters.model`; lists and scalar values replace the default as a whole. `name` cannot be overridden. Existing inline entries using `name` and `hyperparameters` remain supported and do not inherit a model file implicitly. Model-specific hyperparameter names are checked by the corresponding adapter/trainer before native preparation.

Relative paths in configuration files and CLI path arguments are resolved from the repository root. Absolute paths are preserved. Recording asset paths in a registry remain relative to that registry file. Environment files may map model names to Python executables and may provide annotation, audio, and feature roots.

Configuration loading and validation live in `beatlab/config.py`. It validates top-level fields, model references and overrides, environment assignments, unique seeds and partition names, GPU pools, and paths. Model adapters retain validation for model-specific native hyperparameters.

Unused model `status` labels, the redundant scratch initialization default, empty CASM augmentation maps, and the unused swarm `data_dir` were removed. The previous example swarm referenced a missing partition file; it now points at the existing SMC Blind Spot manifest so the example can be resolved.

## CLI structure

Before Phase 3, `main()` defined parser arguments and also loaded YAML, resolved paths, validated execution flags, prepared data, and dispatched all command work in one function. It now only builds the parser, parses arguments, and dispatches. `build_parser()` defines commands; small handlers implement dataset import/inspection, partition creation/inspection, swarm plan/run, and queue run/status. Shared YAML and path resolution no longer lives in CLI branches.

`swarm run` and `queue run` require `--execute` before reading configurations or preparing files. `swarm plan` prepares native inputs and provenance but does not launch training.

## Canonical six-model example

`configs/swarms/six_model_matrix.yaml` references all six model definitions, two existing partition manifests, two seeds, and a GPU pool. It is an example only and was not executed during Phase 3.
