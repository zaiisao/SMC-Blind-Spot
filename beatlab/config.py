"""Small, predictable YAML configuration loading for BeatLab commands.

Relative paths written in BeatLab configuration files are resolved from the
repository root. Paths stored inside recording registries remain relative to
the registry file, as handled by the registry reader.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_FIELDS = {
    "name",
    "initialization",
    "training_recipe",
    "hyperparameters",
    "augmentation",
    "feature_cache",
    "resume_checkpoint",
    "inference_checkpoint",
    "decoder",
    "python_executable",
    "compatibility_overlay",
}
SWARM_FIELDS = {
    "environment_config",
    "environments",
    "models",
    "partitions",
    "seeds",
    "gpu",
    "gpu_pool",
    "output_dir",
}
MODEL_NAMES = {
    "beat_this",
    "explore_this",
    "alignbeat",
    "beat_transformer",
    "mscnn_casm",
    "tcn_casm",
}
ENVIRONMENT_FIELDS = {
    "models",
    "model",
    "python",
    "name",
    "assets",
    "base_environment",
    "python_version",
    "packages",
    "cuda_required",
    "madmom_compatibility",
    "feature_extraction_environment",
}
PARTITION_FIELDS = {
    "name",
    "train",
    "validation",
    "test",
    "include_datasets",
    "exclude_datasets",
    "exclude_datasets_by_role",
    "folds",
    "folds_by_role",
    "seed",
    "ratios",
    "group_aware",
}


def resolve_path(value: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve a configured path from the project root unless it is absolute."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else project_root / path).resolve()


def load_yaml(path: str | Path, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Load a YAML mapping with a path-aware error for empty or invalid files."""
    resolved_path = resolve_path(path, project_root)
    try:
        value = yaml.safe_load(resolved_path.read_text())
    except OSError as exc:
        raise ValueError(f"cannot read BeatLab configuration {resolved_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in BeatLab configuration {resolved_path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"BeatLab configuration must contain a YAML mapping: {resolved_path}")
    return value


def _merge_mapping(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _merge_mapping(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_model_paths(model: dict[str, Any], project_root: Path) -> dict[str, Any]:
    resolved = dict(model)
    for key in (
        "feature_cache",
        "resume_checkpoint",
        "inference_checkpoint",
        "python_executable",
        "compatibility_overlay",
    ):
        if resolved.get(key):
            resolved[key] = str(resolve_path(resolved[key], project_root))
    initialization = resolved.get("initialization")
    if isinstance(initialization, dict) and initialization.get("checkpoint"):
        initialization = dict(initialization)
        initialization["checkpoint"] = str(resolve_path(initialization["checkpoint"], project_root))
        resolved["initialization"] = initialization
    hyperparameters = resolved.get("hyperparameters", {})
    if isinstance(hyperparameters, dict):
        hyperparameters = dict(hyperparameters)
        for key in ("resume_checkpoint", "base_model", "init_encoder_from", "init_all_from"):
            if hyperparameters.get(key):
                hyperparameters[key] = str(resolve_path(hyperparameters[key], project_root))
        resolved["hyperparameters"] = hyperparameters
    return resolved


def _load_model_reference(entry: Mapping[str, Any], project_root: Path) -> dict[str, Any]:
    if not isinstance(entry["model_config"], str) or not entry["model_config"]:
        raise ValueError("model_config must be a nonempty project-relative path")
    reference_path = resolve_path(entry["model_config"], project_root)
    model = load_yaml(reference_path, project_root)
    unknown_model_fields = sorted(set(model) - MODEL_FIELDS)
    if unknown_model_fields:
        raise ValueError(f"unknown model field(s) in {reference_path}: {unknown_model_fields}")
    declared_name = entry.get("name")
    if declared_name and declared_name != model.get("name"):
        raise ValueError(
            f"model name {declared_name!r} conflicts with {reference_path} name {model.get('name')!r}"
        )
    overrides = entry.get("overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"model overrides must be a mapping for {reference_path}")
    unknown_overrides = sorted(set(overrides) - (MODEL_FIELDS - {"name"}))
    if unknown_overrides:
        raise ValueError(f"unknown model override field(s): {unknown_overrides}")
    model = _merge_mapping(model, overrides)
    return model


def load_model_config(
    path: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Load one authoritative model definition and resolve its configured paths."""
    model = _load_model_reference(
        {"model_config": str(path), "overrides": dict(overrides or {})}, project_root
    )
    return _resolve_model_paths(model, project_root)


def load_environment_config(path: str | Path, project_root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Return the configured interpreter for each model."""
    return _resolve_environment_config(path, project_root)


def _resolve_environment_config(path: str | Path, project_root: Path) -> dict[str, str]:
    environment_path = resolve_path(path, project_root)
    config = load_yaml(environment_path, project_root)
    unknown_fields = sorted(set(config) - ENVIRONMENT_FIELDS)
    if unknown_fields:
        raise ValueError(f"unknown environment field(s) in {environment_path}: {unknown_fields}")
    assignments = config.get("models")
    if assignments is None and config.get("model") and config.get("python"):
        assignments = {config["model"]: config["python"]}
    if not isinstance(assignments, dict) or not assignments:
        raise ValueError(
            f"environment config must define a models mapping or model/python pair: {environment_path}"
        )
    unknown_models = sorted(set(assignments) - MODEL_NAMES)
    if unknown_models:
        raise ValueError(f"unknown environment model(s): {unknown_models}")
    if any(not isinstance(value, str) or not value for value in assignments.values()):
        raise ValueError(f"environment Python paths must be nonempty strings: {environment_path}")
    return {name: str(resolve_path(python, project_root)) for name, python in assignments.items()}


def load_environment_assets(path: str | Path, project_root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Load optional annotation/audio/feature roots from an environment file."""
    config = load_yaml(path, project_root)
    unknown_fields = sorted(set(config) - ENVIRONMENT_FIELDS)
    if unknown_fields:
        raise ValueError(f"unknown environment field(s): {unknown_fields}")
    assets = config.get("assets", {})
    if not isinstance(assets, dict) or set(assets) - {"annotations", "audio", "features"}:
        raise ValueError("environment assets may define only annotations, audio and features")
    return {name: str(resolve_path(value, project_root)) for name, value in assets.items() if value}


def load_partition_config(path: str | Path, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Load and validate a partition selection configuration."""
    config = load_yaml(path, project_root)
    unknown_fields = sorted(set(config) - PARTITION_FIELDS)
    if unknown_fields:
        raise ValueError(f"unknown partition field(s): {unknown_fields}")
    return config


def resolve_swarm_config(
    config: Mapping[str, Any], project_root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    """Resolve model references, overrides and paths in a swarm mapping."""
    unknown_fields = sorted(set(config) - SWARM_FIELDS)
    if unknown_fields:
        raise ValueError(f"unknown swarm field(s): {unknown_fields}")
    if "environment_config" in config and "environments" in config:
        raise ValueError("set either environment_config or environments, not both")
    resolved = dict(config)
    environment_path = resolved.pop("environment_config", None)
    if environment_path:
        if not isinstance(environment_path, str):
            raise ValueError("environment_config must be a project-relative path")
        resolved["environments"] = _resolve_environment_config(environment_path, project_root)
    elif "environments" in resolved:
        assignments = resolved["environments"]
        if not isinstance(assignments, dict) or set(assignments) - MODEL_NAMES:
            raise ValueError("environments must map known model names to Python paths")
        if any(not isinstance(path, str) or not path for path in assignments.values()):
            raise ValueError("environment Python paths must be nonempty strings")
        resolved["environments"] = {
            name: str(resolve_path(path, project_root)) for name, path in assignments.items()
        }

    model_entries = resolved.get("models")
    if not isinstance(model_entries, list) or not model_entries:
        raise ValueError("swarm models must be a nonempty list")
    models = []
    for index, entry in enumerate(model_entries):
        if not isinstance(entry, dict):
            raise ValueError(f"swarm model entry {index} must be a mapping")
        if "model_config" in entry:
            unknown_entry_fields = sorted(set(entry) - {"model_config", "name", "overrides"})
            if unknown_entry_fields:
                raise ValueError(
                    f"unknown model reference field(s) at models[{index}]: {unknown_entry_fields}"
                )
            model = _load_model_reference(entry, project_root)
        else:
            unknown_model_fields = sorted(set(entry) - MODEL_FIELDS)
            if unknown_model_fields:
                raise ValueError(
                    f"unknown inline model field(s) at models[{index}]: {unknown_model_fields}"
                )
            model = dict(entry)
        name = model.get("name")
        if name not in MODEL_NAMES:
            raise ValueError(f"unknown or missing model name at models[{index}]: {name!r}")
        if not isinstance(model.get("hyperparameters", {}), dict):
            raise ValueError(f"model hyperparameters must be a mapping for {name}")
        models.append(_resolve_model_paths(model, project_root))
    resolved["models"] = models
    for model in models:
        assigned_python = resolved.get("environments", {}).get(model["name"])
        configured_python = model.get("python_executable")
        if assigned_python and configured_python and assigned_python != configured_python:
            raise ValueError(
                f"conflicting Python paths for {model['name']}: model config and environments differ"
            )

    partitions = resolved.get("partitions")
    if not isinstance(partitions, list) or not partitions:
        raise ValueError("swarm partitions must be a nonempty list")
    normalized_partitions = []
    for index, partition in enumerate(partitions):
        if not isinstance(partition, dict) or set(partition) != {"name", "manifest"}:
            raise ValueError(f"swarm partition {index} must define exactly name and manifest")
        if not isinstance(partition["name"], str) or not partition["name"]:
            raise ValueError(f"swarm partition {index} name must be a nonempty string")
        if not isinstance(partition["manifest"], str) or not partition["manifest"]:
            raise ValueError(f"swarm partition {index} manifest must be a nonempty path")
        normalized_partitions.append(
            {
                "name": partition["name"],
                "manifest": str(resolve_path(partition["manifest"], project_root)),
            }
        )
    resolved["partitions"] = normalized_partitions
    partition_names = [partition["name"] for partition in normalized_partitions]
    if len(partition_names) != len(set(partition_names)):
        raise ValueError("swarm partition names must be unique")

    seeds = resolved.get("seeds", [0])
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)
    ):
        raise ValueError("swarm seeds must be a nonempty list of integers")
    resolved["seeds"] = seeds
    if len(seeds) != len(set(seeds)):
        raise ValueError("swarm seeds must be unique")
    if not isinstance(resolved.get("gpu", True), bool):
        raise ValueError("swarm gpu must be a boolean")
    if "gpu_pool" in resolved:
        pool = resolved["gpu_pool"]
        if (
            not isinstance(pool, list)
            or not pool
            or any(not isinstance(gpu, (int, str)) or not str(gpu) for gpu in pool)
        ):
            raise ValueError("swarm gpu_pool must be a nonempty list of device identifiers")
        if len({str(gpu) for gpu in pool}) != len(pool):
            raise ValueError("swarm gpu_pool contains duplicate device identifiers")
    if not isinstance(resolved.get("output_dir"), str) or not resolved["output_dir"]:
        raise ValueError("swarm output_dir must be a nonempty path")
    resolved["output_dir"] = str(resolve_path(resolved["output_dir"], project_root))
    return resolved
