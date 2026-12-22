"""Portable prediction files and shared beat/downbeat evaluation."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from beatlab.datasets.registry import Recording, read_registry

PREDICTION_SCHEMA = "beatlab.predictions.v1"


def load_predictions(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != PREDICTION_SCHEMA:
        raise ValueError(f"unsupported prediction schema in {path}")
    if not isinstance(payload.get("recordings"), list):
        raise ValueError("prediction file must contain a recordings list")
    seen: set[str] = set()
    for prediction in payload["recordings"]:
        recording_id = prediction.get("recording_id")
        if not recording_id or recording_id in seen:
            raise ValueError(f"missing or duplicate prediction recording_id: {recording_id}")
        seen.add(recording_id)
        if prediction.get("status", "ok") != "ok":
            raise ValueError(
                f"prediction failed for {recording_id}: {prediction.get('error', 'unknown error')}"
            )
        for key in ("beat_times_seconds", "downbeat_times_seconds"):
            values = prediction.get(key)
            if values is not None and any(not isinstance(value, (int, float)) for value in values):
                raise ValueError(f"invalid {key} for {recording_id}")
    return payload


def _metric_summary(pairs: list[tuple[list[float], list[float]]]) -> dict[str, float]:
    try:
        from mir_eval.beat import evaluate
    except ImportError as error:
        raise RuntimeError(
            "shared evaluation requires mir_eval in the evaluation environment"
        ) from error
    results = [evaluate(reference, estimate) for reference, estimate in pairs]
    keys = sorted({key for result in results for key in result})
    return {key: mean(result[key] for result in results) for key in keys}


def evaluate_predictions(prediction_path: str | Path, registry_path: str | Path) -> dict[str, Any]:
    """Evaluate every successful prediction, reporting missing-label status explicitly."""
    payload = load_predictions(prediction_path)
    records = {record.recording_id: record for record in read_registry(registry_path)}
    predictions = {item["recording_id"]: item for item in payload["recordings"]}
    unknown = sorted(set(predictions) - set(records))
    missing = sorted(set(records) - set(predictions))
    if unknown or missing:
        raise ValueError(
            f"prediction/registry membership mismatch; unknown={unknown}, missing={missing}"
        )

    per_recording: dict[str, Any] = {}
    dataset_pairs: dict[str, dict[str, list[tuple[list[float], list[float]]]]] = defaultdict(
        lambda: {"beat": [], "downbeat": []}
    )
    all_pairs: dict[str, list[tuple[list[float], list[float]]]] = {"beat": [], "downbeat": []}
    for recording_id, prediction in predictions.items():
        record: Recording = records[recording_id]
        beats = prediction.get("beat_times_seconds")
        if beats is None:
            raise ValueError(f"beat predictions are absent for {recording_id}")
        beat_pair = (list(record.beat_times), list(beats))
        dataset_pairs[record.dataset_id]["beat"].append(beat_pair)
        all_pairs["beat"].append(beat_pair)
        metrics: dict[str, Any] = {
            "beat": _metric_summary([beat_pair]),
            "downbeat_status": "missing_reference",
        }
        downbeats = prediction.get("downbeat_times_seconds")
        if (
            record.downbeat_available
            and record.downbeat_times is not None
            and downbeats is not None
        ):
            downbeat_pair = (list(record.downbeat_times), list(downbeats))
            dataset_pairs[record.dataset_id]["downbeat"].append(downbeat_pair)
            all_pairs["downbeat"].append(downbeat_pair)
            metrics["downbeat"] = _metric_summary([downbeat_pair])
            metrics["downbeat_status"] = "evaluated"
        elif downbeats is None:
            metrics["downbeat_status"] = "unsupported_by_model"
        per_recording[recording_id] = {"dataset_id": record.dataset_id, **metrics}

    return {
        "schema": "beatlab.evaluation.v1",
        "prediction_model": payload.get("model"),
        "run_id": payload.get("run_id"),
        "per_recording": per_recording,
        "per_dataset": {
            dataset: {key: _metric_summary(pairs) for key, pairs in role_metrics.items() if pairs}
            for dataset, role_metrics in sorted(dataset_pairs.items())
        },
        "macro_average": {key: _metric_summary(pairs) for key, pairs in all_pairs.items() if pairs},
    }
