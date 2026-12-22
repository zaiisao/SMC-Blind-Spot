"""Checkpoint-verified inference over an explicit registry partition role."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from beatlab.adapters.base import RunContext
from beatlab.config import PROJECT_ROOT, load_yaml, resolve_path
from beatlab.datasets.registry import Recording, read_registry
from beatlab.partitions.engine import load_manifest
from beatlab.predictions import write_predictions
from beatlab.scheduler.swarm import ADAPTERS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_config(path: str | Path, model_name: str) -> dict[str, Any]:
    config = load_yaml(path)
    checkpoint_model = config.get("resolved_configuration", {}).get("model")
    if isinstance(checkpoint_model, dict) and checkpoint_model.get("name") == model_name:
        model = dict(checkpoint_model)
        for key in ("feature_cache", "python_executable", "compatibility_overlay"):
            if model.get(key):
                model[key] = str(resolve_path(model[key]))
        return model
    if "models" in config:
        matches = [model for model in config["models"] if model.get("name") == model_name]
        if len(matches) != 1:
            raise ValueError(f"configuration must define exactly one {model_name} model")
        model = dict(matches[0])
    else:
        model = config
    if model.get("name") != model_name:
        raise ValueError(f"model config name {model.get('name')!r} does not match {model_name!r}")
    if model.get("model_config"):
        from beatlab.config import load_model_config

        model = load_model_config(model["model_config"], overrides=model.get("overrides", {}))
    for key in ("feature_cache", "python_executable", "compatibility_overlay"):
        if model.get(key):
            model[key] = str(resolve_path(model[key]))
    return model


def _checkpoint_provenance(checkpoint: Path) -> dict[str, Any] | None:
    for parent in checkpoint.parents:
        path = parent / "provenance.json"
        if path.is_file():
            return json.loads(path.read_text())
    return None


def _verify_checkpoint_config(
    model_name: str, model_config: dict[str, Any], provenance: dict[str, Any] | None
) -> None:
    if provenance is None:
        raise ValueError("checkpoint has no adjacent BeatLab provenance.json")
    saved_config = provenance.get("resolved_configuration", {}).get("model", {})
    saved_hyper = saved_config.get("hyperparameters", {})
    current_hyper = model_config.get("hyperparameters", {})
    if model_name in {"beat_this", "explore_this", "alignbeat"}:
        keys = ("spect_dim", "fps", "transformer_dim", "n_layers", "head_dim", "sum_head")
        saved_hyper = provenance.get("resolved_hyperparameters", saved_hyper)
    elif model_name == "beat_transformer":
        keys = ("dmodel", "nhead", "d_hid", "nlayers", "dropout", "attn_len")
    else:
        saved_hyper = saved_hyper.get("model", saved_hyper)
        current_hyper = current_hyper.get("model", current_hyper)
        keys = tuple(set(current_hyper) & set(saved_hyper))
    conflicts = {
        key: (current_hyper[key], saved_hyper[key])
        for key in keys
        if key in current_hyper and key in saved_hyper and current_hyper[key] != saved_hyper[key]
    }
    if conflicts:
        raise ValueError(
            f"inference model configuration conflicts with checkpoint provenance: {conflicts}"
        )


def _artifact_prediction(
    model_name: str, artifact_path: Path, recording_id: str, decoder: str
) -> dict[str, Any]:
    if model_name in {"beat_this", "explore_this", "alignbeat"}:
        result = json.loads(artifact_path.read_text())
        result["decoder"] = {"name": decoder}
        return result
    with np.load(artifact_path, allow_pickle=False) as archive:
        if model_name in {"mscnn_casm", "tcn_casm"}:
            beats = archive["beat_times"].astype(float).tolist()
            downbeats = archive["downbeat_times"].astype(float).tolist()
            raw = {
                "beat_logits": archive["beat_logits"].astype(float).tolist(),
                "downbeat_logits": archive["downbeat_logits"].astype(float).tolist(),
            }
            fps = float(archive["fps"])
        else:
            beats = archive["beat_times_frames"].astype(float).tolist()
            downbeat_values = archive["downbeat_times_frames"]
            downbeats = (
                downbeat_values[:, 0].astype(float).tolist()
                if downbeat_values.ndim == 2
                else downbeat_values.astype(float).tolist()
            )
            raw = {
                "beat_activations": archive["beat_activations"].astype(float).tolist(),
                "downbeat_activations": archive["downbeat_activations"].astype(float).tolist(),
                "tempo_logits": archive["tempo_logits"].astype(float).tolist(),
            }
            fps = float(archive["fps"])
    return {
        "recording_id": recording_id,
        "status": "ok",
        "beat_times_seconds": beats,
        "downbeat_times_seconds": downbeats,
        "supported_outputs": ["beat", "downbeat"],
        "decoder": {"name": decoder},
        "native_fps": fps,
        "raw_activations": raw,
    }


def run_inference(
    model_name: str,
    config_path: str | Path,
    checkpoint_path: str | Path,
    registry_path: str | Path,
    partition_path: str | Path,
    role: str,
    output_path: str | Path,
    *,
    gpu: str | int = 2,
    environment_config: str | Path = "environments/research.yaml",
) -> dict[str, Any]:
    if model_name not in ADAPTERS:
        raise ValueError(f"unknown BeatLab model: {model_name}")
    if role not in {"train", "validation", "test"}:
        raise ValueError(f"unsupported partition role: {role}")
    model_config = _model_config(config_path, model_name)
    checkpoint = resolve_path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"explicit inference checkpoint does not exist: {checkpoint}")
    registry = resolve_path(registry_path)
    manifest_path = resolve_path(partition_path)
    records = read_registry(registry)
    manifest = load_manifest(manifest_path, records)
    selected_ids = manifest["recordings"][role]
    by_id = {record.recording_id: record for record in records}
    revision = ""
    interpreter_map = load_yaml(environment_config).get("models", {})
    configured_python = model_config.get("python_executable")
    if configured_python and not Path(configured_python).is_file():
        configured_python = None
    python_executable = configured_python or interpreter_map.get(model_name)
    adapter = ADAPTERS[model_name](python_executable=python_executable)
    revision = adapter.pinned_revision()
    provenance = _checkpoint_provenance(checkpoint)
    if provenance is None or provenance.get("upstream_model_revision") != revision:
        saved_revision = provenance.get("upstream_model_revision") if provenance else None
        raise ValueError(
            f"checkpoint source revision mismatch: checkpoint={saved_revision}, active={revision}"
        )
    _verify_checkpoint_config(model_name, model_config, provenance)
    checkpoint_hash = _sha256(checkpoint)
    config_json = json.dumps(model_config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    config_hash = hashlib.sha256(config_json.encode()).hexdigest()
    manifest_hash = _sha256(manifest_path)
    run_identity = {
        "model": model_name,
        "checkpoint_sha256": checkpoint_hash,
        "source_revision": revision,
        "config_sha256": config_hash,
        "manifest_sha256": manifest_hash,
        "role": role,
        "recording_ids": selected_ids,
    }
    run_id = hashlib.sha256(json.dumps(run_identity, sort_keys=True).encode()).hexdigest()[:16]
    model_config.update(
        inference_checkpoint=str(checkpoint),
        feature_cache=model_config.get("feature_cache"),
        device="cuda:0",
    )
    if model_name in {"beat_this", "explore_this"}:
        decoder = str(model_config.get("inference_decoder", "minimal"))
    elif model_name == "alignbeat":
        decoder = "native"
    elif model_name == "beat_transformer":
        decoder = "native_dbn"
    else:
        decoder = str(model_config.get("decoder", "direct"))
    model_config["decoder"] = decoder
    output_dir = resolve_path(output_path).parent / f".beatlab-infer-{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    context = RunContext(
        run_id,
        PROJECT_ROOT,
        output_dir,
        manifest,
        model_config,
        records,
    )
    execution_environment = adapter.execution_environment(context)
    predictions: list[dict[str, Any]] = []
    for recording_id in selected_ids:
        recording: Recording = by_id[recording_id]
        input_path: Path | None
        if model_name == "beat_transformer":
            from beatlab.features.beat_transformer import safe_id

            input_path = Path(model_config["feature_cache"]) / safe_id(recording_id) / "demixed.npy"
        else:
            input_path = Path(recording.feature_path) if recording.feature_path else None
        if input_path is None or not input_path.is_file():
            predictions.append(
                {
                    "recording_id": recording_id,
                    "status": "failed",
                    "error": f"feature asset missing: {input_path}",
                }
            )
            continue
        try:
            command = adapter.inference_command(context, str(input_path), recording_id)
            environment = dict(__import__("os").environ)
            environment.update(execution_environment)
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            environment["PYTHONUNBUFFERED"] = "1"
            subprocess.run(command, cwd=PROJECT_ROOT, env=environment, check=True)
            artifact = output_dir / (
                "prediction.json"
                if model_name in {"beat_this", "explore_this", "alignbeat"}
                else "inference.npz"
            )
            predictions.append(_artifact_prediction(model_name, artifact, recording_id, decoder))
        except Exception as error:
            predictions.append(
                {
                    "recording_id": recording_id,
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
    payload = {
        "model": model_name,
        "run_id": run_id,
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_hash},
        "source_revision": revision,
        "model_config_sha256": config_hash,
        "partition": manifest.get("name"),
        "role": role,
        "recordings": predictions,
    }
    write_predictions(output_path, payload)
    failed_recordings = sum(item.get("status") == "failed" for item in predictions)
    return {
        "output": str(resolve_path(output_path)),
        "run_id": run_id,
        "recordings": len(predictions),
        "failed_recordings": failed_recordings,
    }
