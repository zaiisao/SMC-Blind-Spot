"""Command line entry point for BeatLab dataset and experiment workflows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

from beatlab.config import (
    PROJECT_ROOT,
    load_environment_assets,
    load_partition_config,
    load_yaml,
    resolve_path,
    resolve_swarm_config,
)
from beatlab.datasets.registry import BeatThisImporter, read_registry, write_registry
from beatlab.inference import run_inference
from beatlab.partitions.engine import create_partition, load_manifest, save_manifest
from beatlab.predictions import evaluate_predictions
from beatlab.scheduler.queue import queue_status, run_queue
from beatlab.scheduler.swarm import execute, prepare_swarm


def build_parser() -> argparse.ArgumentParser:
    """Define the public BeatLab commands and their arguments."""
    parser = argparse.ArgumentParser(prog="beatlab")
    commands = parser.add_subparsers(dest="command", required=True)

    dataset = commands.add_parser("dataset").add_subparsers(dest="action", required=True)
    dataset_import = dataset.add_parser("import")
    dataset_import.add_argument("--annotations")
    dataset_import.add_argument("--revision", default="c3c47fd37d3074d9f8119f18bbf460f909609f22")
    dataset_import.add_argument("--output", default="data/beatlab/recordings.jsonl")
    dataset_import.add_argument("--audio-root")
    dataset_import.add_argument("--feature-root")
    dataset_import.add_argument(
        "--environment-config",
        help="load annotation, audio and feature roots from an environment YAML",
    )
    dataset_inspect = dataset.add_parser("inspect")
    dataset_inspect.add_argument("registry")

    partition = commands.add_parser("partition").add_subparsers(dest="action", required=True)
    partition_create = partition.add_parser("create")
    partition_create.add_argument("registry")
    partition_create.add_argument("--config", required=True)
    partition_create.add_argument("--output", required=True)
    partition_inspect = partition.add_parser("inspect")
    partition_inspect.add_argument("manifest")
    partition_inspect.add_argument("--registry")

    swarm = commands.add_parser("swarm").add_subparsers(dest="action", required=True)
    for action in ("plan", "run"):
        swarm_action = swarm.add_parser(action)
        swarm_action.add_argument("config")
        swarm_action.add_argument("--registry", required=True)
        swarm_action.add_argument(
            "--execute",
            action="store_true",
            help="required by swarm run before any run files are prepared",
        )

    queue = commands.add_parser("queue").add_subparsers(dest="action", required=True)
    queue_run = queue.add_parser("run", help="execute prepared runs concurrently on GPUs")
    queue_run.add_argument("config")
    queue_run.add_argument("--registry", required=True)
    queue_run.add_argument("--gpu-pool", help="comma-separated device IDs, for example 0,1")
    queue_run.add_argument("--state-file", help="persistent queue state JSON")
    queue_run.add_argument(
        "--resume", action="store_true", help="keep succeeded jobs and retry failed jobs"
    )
    queue_run.add_argument(
        "--execute", action="store_true", help="required confirmation to launch queued jobs"
    )
    queue_status_parser = queue.add_parser("status", help="show persisted queue status")
    queue_status_parser.add_argument("--state-file", required=True)

    evaluate = commands.add_parser("evaluate", help="evaluate standardized prediction JSON")
    evaluate.add_argument("predictions")
    evaluate.add_argument("--registry", required=True)
    evaluate.add_argument("--partition")
    evaluate.add_argument("--role", choices=("train", "validation", "test"))
    evaluate.add_argument("--output")

    infer = commands.add_parser("infer", help="run one checkpoint over a partition role")
    infer.add_argument(
        "model",
        choices=(
            "beat_this",
            "explore_this",
            "alignbeat",
            "beat_transformer",
            "mscnn_casm",
            "tcn_casm",
        ),
    )
    infer.add_argument("--config", required=True, help="model config or inline swarm config")
    infer.add_argument("--checkpoint", required=True, help="explicit trained checkpoint path")
    infer.add_argument("--registry", required=True)
    infer.add_argument("--partition", required=True)
    infer.add_argument("--role", required=True, choices=("train", "validation", "test"))
    infer.add_argument("--output", required=True)
    infer.add_argument("--environment-config", default="environments/research.yaml")
    infer.add_argument("--gpu", required=True, help="physical GPU identifier")
    infer.add_argument("--execute", action="store_true", help="confirm inference and output writes")
    return parser


def _dataset_import(arguments: argparse.Namespace) -> int:
    assets = (
        load_environment_assets(arguments.environment_config)
        if arguments.environment_config
        else {}
    )
    annotations = resolve_path(
        arguments.annotations or assets.get("annotations", "third-party/beat_this_annotations")
    )
    audio_root = arguments.audio_root or assets.get("audio")
    feature_root = arguments.feature_root or assets.get("features")
    records = BeatThisImporter(
        annotations,
        arguments.revision,
        resolve_path(audio_root) if audio_root else None,
        resolve_path(feature_root) if feature_root else None,
    ).import_all()
    output_path = resolve_path(arguments.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_registry(records, output_path)
    print(json.dumps({"recordings": len(records), "output": str(output_path)}))
    return 0


def _dataset_inspect(arguments: argparse.Namespace) -> int:
    records = read_registry(resolve_path(arguments.registry))
    print(
        json.dumps(
            {
                "recordings": len(records),
                "datasets": dict(Counter(record.dataset_id for record in records)),
                "downbeat_available": sum(record.downbeat_available for record in records),
                "annotation_problem_count": sum(
                    bool(record.annotation_issues) for record in records
                ),
                "annotation_problems": [
                    {"recording_id": record.recording_id, "issues": list(record.annotation_issues)}
                    for record in records
                    if record.annotation_issues
                ],
            },
            indent=2,
        )
    )
    return 0


def _partition_create(arguments: argparse.Namespace) -> int:
    config = load_partition_config(arguments.config)
    records = read_registry(resolve_path(arguments.registry))
    manifest = create_partition(records, **config)
    save_manifest(manifest, resolve_path(arguments.output))
    print(json.dumps(manifest["counts"], indent=2))
    return 0


def _partition_inspect(arguments: argparse.Namespace) -> int:
    records = read_registry(resolve_path(arguments.registry)) if arguments.registry else None
    manifest = load_manifest(resolve_path(arguments.manifest), records)
    print(json.dumps(manifest, indent=2))
    return 0


def _load_swarm(arguments: argparse.Namespace) -> dict:
    return resolve_swarm_config(load_yaml(arguments.config))


def _swarm_action(arguments: argparse.Namespace) -> int:
    if arguments.action == "run" and not arguments.execute:
        raise SystemExit("swarm run requires explicit --execute before preparing run files")
    config = _load_swarm(arguments)
    plans = prepare_swarm(config, resolve_path(arguments.registry), PROJECT_ROOT)
    for plan in plans:
        print(
            json.dumps(
                {key: value for key, value in plan.items() if key != "environment"}, indent=2
            )
        )
        if arguments.action == "run":
            result = execute(plan, True, PROJECT_ROOT)
            if result:
                return result
    return 0


def _queue_action(arguments: argparse.Namespace) -> int:
    if arguments.action == "status":
        print(json.dumps(queue_status(resolve_path(arguments.state_file)), indent=2))
        return 0
    if not arguments.execute:
        raise SystemExit(
            "queue run requires explicit --execute before preparing or scheduling work"
        )
    config = _load_swarm(arguments)
    plans = (
        []
        if arguments.resume
        else prepare_swarm(config, resolve_path(arguments.registry), PROJECT_ROOT)
    )
    configured_pool = arguments.gpu_pool or config.get("gpu_pool", ["0"])
    if isinstance(configured_pool, str):
        gpu_pool = [device.strip() for device in configured_pool.split(",") if device.strip()]
    else:
        gpu_pool = [str(device) for device in configured_pool]
    state_file = (
        resolve_path(arguments.state_file)
        if arguments.state_file
        else resolve_path(Path(config["output_dir"]) / "queue-state.json")
    )
    result = run_queue(plans, state_file, gpu_pool, PROJECT_ROOT, resume=arguments.resume)
    print(json.dumps(result, indent=2))
    return 1 if result["counts"]["failed"] else 0


def _evaluate_action(arguments: argparse.Namespace) -> int:
    if bool(arguments.partition) != bool(arguments.role):
        raise SystemExit("evaluate requires both --partition and --role for partition evaluation")
    result = evaluate_predictions(
        resolve_path(arguments.predictions),
        resolve_path(arguments.registry),
        resolve_path(arguments.partition) if arguments.partition else None,
        arguments.role,
    )
    rendered = json.dumps(result, indent=2)
    if arguments.output:
        output = resolve_path(arguments.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n")
    print(rendered)
    return 0


def _infer_action(arguments: argparse.Namespace) -> int:
    if not arguments.execute:
        raise SystemExit("infer requires explicit --execute before running a checkpoint")
    result = run_inference(
        arguments.model,
        resolve_path(arguments.config),
        resolve_path(arguments.checkpoint),
        resolve_path(arguments.registry),
        resolve_path(arguments.partition),
        arguments.role,
        resolve_path(arguments.output),
        gpu=arguments.gpu,
        environment_config=resolve_path(arguments.environment_config),
    )
    print(json.dumps(result, indent=2))
    return int(result.get("failed_recordings", 0) > 0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    handlers = {
        ("dataset", "import"): _dataset_import,
        ("dataset", "inspect"): _dataset_inspect,
        ("partition", "create"): _partition_create,
        ("partition", "inspect"): _partition_inspect,
        ("swarm", "plan"): _swarm_action,
        ("swarm", "run"): _swarm_action,
        ("queue", "run"): _queue_action,
        ("queue", "status"): _queue_action,
        ("evaluate", None): _evaluate_action,
        ("infer", None): _infer_action,
    }
    return handlers[(arguments.command, getattr(arguments, "action", None))](arguments)


if __name__ == "__main__":
    raise SystemExit(main())
