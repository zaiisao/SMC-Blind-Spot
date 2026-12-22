"""Portable predictions and shared beat/downbeat evaluation."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from beatlab.datasets.registry import Recording, read_registry
from beatlab.partitions.engine import load_manifest

PREDICTION_SCHEMA = "beatlab.predictions.v1"
METRIC_PARAMETERS = {
    "min_beat_time": 5.0,
    "f_measure_threshold": 0.07,
    "cemgil_sigma": 0.04,
    "goto_threshold": 0.35,
    "goto_mu": 0.2,
    "goto_sigma": 0.2,
    "p_score_threshold": 0.2,
    "continuity_phase_threshold": 0.175,
    "continuity_period_threshold": 0.175,
    "bins": 41,
}


def _timestamps(value: Any, recording_id: str, field: str) -> list[float]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list for {recording_id}")
    times: list[float] = []
    for timestamp in value:
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
            raise ValueError(f"invalid {field} timestamp for {recording_id}: {timestamp!r}")
        timestamp = float(timestamp)
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError(
                f"{field} timestamps must be finite and nonnegative for {recording_id}"
            )
        times.append(timestamp)
    if times != sorted(times):
        raise ValueError(f"{field} timestamps must be ordered for {recording_id}")
    return times


def load_predictions(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != PREDICTION_SCHEMA:
        raise ValueError(f"unsupported prediction schema in {path}")
    checkpoint = payload.get("checkpoint")
    if (
        not isinstance(checkpoint, dict)
        or not checkpoint.get("path")
        or not checkpoint.get("sha256")
    ):
        raise ValueError("prediction file must identify its checkpoint path and SHA-256")
    if not isinstance(payload.get("recordings"), list):
        raise ValueError("prediction file must contain a recordings list")
    seen: set[str] = set()
    for prediction in payload["recordings"]:
        recording_id = prediction.get("recording_id")
        if not recording_id or recording_id in seen:
            raise ValueError(f"missing or duplicate prediction recording_id: {recording_id}")
        seen.add(recording_id)
        if prediction.get("status", "ok") == "failed":
            if not prediction.get("error"):
                raise ValueError(f"failed prediction has no error detail for {recording_id}")
            continue
        if prediction.get("status", "ok") != "ok":
            raise ValueError(f"unknown prediction status for {recording_id}")
        _timestamps(prediction.get("beat_times_seconds"), recording_id, "beat_times_seconds")
        supported = prediction.get("supported_outputs", ["beat"])
        if not isinstance(supported, list) or "beat" not in supported:
            raise ValueError(f"supported_outputs must include beat for {recording_id}")
        downbeats = prediction.get("downbeat_times_seconds")
        if downbeats is not None:
            _timestamps(downbeats, recording_id, "downbeat_times_seconds")
    return payload


def write_predictions(path: str | Path, payload: dict[str, Any]) -> None:
    value = {"schema": PREDICTION_SCHEMA, **payload}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _metric_summary(pairs: list[tuple[list[float], list[float]]]) -> dict[str, float]:
    if not pairs:
        return {}
    try:
        import numpy as np
        from mir_eval.beat import evaluate
    except ImportError as error:
        raise RuntimeError(
            "shared evaluation requires mir_eval in the evaluation environment"
        ) from error
    results = [
        evaluate(
            np.asarray(reference, dtype=float),
            np.asarray(estimate, dtype=float),
            **METRIC_PARAMETERS,
        )
        for reference, estimate in pairs
    ]
    keys = sorted({key for result in results for key in result})
    return {key: mean(float(result[key]) for result in results) for key in keys}


def evaluate_predictions(
    prediction_path: str | Path,
    registry_path: str | Path,
    partition_path: str | Path | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Evaluate exact registry or partition-role membership with explicit failures."""
    payload = load_predictions(prediction_path)
    records = {record.recording_id: record for record in read_registry(registry_path)}
    if partition_path is None:
        if role is not None:
            raise ValueError("--role requires --partition")
        expected_ids = set(records)
        selected_partition = None
    else:
        if role not in {"train", "validation", "test"}:
            raise ValueError("partition evaluation requires role train, validation, or test")
        manifest = load_manifest(partition_path, list(records.values()))
        expected_ids = set(manifest["recordings"][role])
        selected_partition = manifest.get("name")

    predictions = {item["recording_id"]: item for item in payload["recordings"]}
    unknown = sorted(set(predictions) - set(records))
    missing = sorted(expected_ids - set(predictions))
    unexpected = sorted(set(predictions) - expected_ids)
    if unknown or missing or unexpected:
        raise ValueError(
            "prediction membership mismatch; "
            f"unknown={unknown}, missing_expected={missing}, unexpected={unexpected}"
        )

    per_recording: dict[str, Any] = {}
    dataset_pairs: dict[str, dict[str, list[tuple[list[float], list[float]]]]] = defaultdict(
        lambda: {"beat": [], "downbeat": []}
    )
    all_pairs: dict[str, list[tuple[list[float], list[float]]]] = {"beat": [], "downbeat": []}
    for recording_id in sorted(expected_ids):
        prediction = predictions[recording_id]
        record: Recording = records[recording_id]
        if prediction.get("status") == "failed":
            per_recording[recording_id] = {
                "dataset_id": record.dataset_id,
                "status": "failed_prediction",
                "error": prediction["error"],
            }
            continue
        metrics: dict[str, Any] = {"dataset_id": record.dataset_id, "status": "evaluated"}
        if record.beat_times:
            beat_pair = (list(record.beat_times), prediction["beat_times_seconds"])
            dataset_pairs[record.dataset_id]["beat"].append(beat_pair)
            all_pairs["beat"].append(beat_pair)
            metrics["beat"] = _metric_summary([beat_pair])
        else:
            metrics["beat_status"] = "missing_reference"

        supported = prediction.get("supported_outputs", ["beat"])
        downbeats = prediction.get("downbeat_times_seconds")
        if not record.downbeat_available or record.downbeat_times is None:
            metrics["downbeat_status"] = "missing_reference"
        elif "downbeat" not in supported:
            metrics["downbeat_status"] = "unsupported_output"
        elif downbeats is None:
            metrics["downbeat_status"] = "missing_prediction"
        else:
            downbeat_pair = (list(record.downbeat_times), downbeats)
            dataset_pairs[record.dataset_id]["downbeat"].append(downbeat_pair)
            all_pairs["downbeat"].append(downbeat_pair)
            metrics["downbeat"] = _metric_summary([downbeat_pair])
            metrics["downbeat_status"] = "evaluated"
        per_recording[recording_id] = metrics

    failed_ids = sorted(
        rid for rid, value in per_recording.items() if value["status"] == "failed_prediction"
    )
    return {
        "schema": "beatlab.evaluation.v1",
        "prediction_model": payload.get("model"),
        "run_id": payload.get("run_id"),
        "partition": selected_partition,
        "role": role,
        "expected_recordings": len(expected_ids),
        "failed_recordings": failed_ids,
        "metric_parameters": METRIC_PARAMETERS,
        "aggregation": "arithmetic mean of per-recording mir_eval scores",
        "per_recording": per_recording,
        "per_dataset": {
            dataset: {
                metric: _metric_summary(pairs) for metric, pairs in role_metrics.items() if pairs
            }
            for dataset, role_metrics in sorted(dataset_pairs.items())
        },
        "macro_average": {
            metric: _metric_summary(pairs) for metric, pairs in all_pairs.items() if pairs
        },
    }
