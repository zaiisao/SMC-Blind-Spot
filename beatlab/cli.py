from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import yaml

from beatlab.datasets.registry import BeatThisImporter, read_registry, write_registry
from beatlab.partitions.engine import create_partition, load_manifest, save_manifest
from beatlab.scheduler.queue import queue_status, run_queue
from beatlab.scheduler.swarm import prepare_swarm

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="beatlab")
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("dataset").add_subparsers(dest="action", required=True)
    imp = dataset.add_parser("import")
    imp.add_argument("--annotations")
    imp.add_argument("--revision", default="c3c47fd37d3074d9f8119f18bbf460f909609f22")
    imp.add_argument("--output", default="data/beatlab/recordings.jsonl")
    imp.add_argument("--audio-root")
    imp.add_argument("--feature-root")
    imp.add_argument(
        "--environment-config",
        help="load annotation and feature roots from a research environment YAML",
    )
    inspect = dataset.add_parser("inspect")
    inspect.add_argument("registry")
    partition = commands.add_parser("partition").add_subparsers(dest="action", required=True)
    create = partition.add_parser("create")
    create.add_argument("registry")
    create.add_argument("--config", required=True)
    create.add_argument("--output", required=True)
    pinsp = partition.add_parser("inspect")
    pinsp.add_argument("manifest")
    pinsp.add_argument("--registry")
    swarm = commands.add_parser("swarm").add_subparsers(dest="action", required=True)
    for action in ("plan", "run"):
        sp = swarm.add_parser(action)
        sp.add_argument("config")
        sp.add_argument("--registry", required=True)
        sp.add_argument(
            "--execute",
            action="store_true",
            help="execute native training commands; otherwise only prepare and print",
        )
    queue = commands.add_parser("queue").add_subparsers(dest="action", required=True)
    qrun = queue.add_parser(
        "run", help="execute prepared runs concurrently across a local GPU pool"
    )
    qrun.add_argument("config")
    qrun.add_argument("--registry", required=True)
    qrun.add_argument("--gpu-pool", help="comma-separated device IDs, for example 0,1")
    qrun.add_argument(
        "--state-file", help="persistent queue state JSON (defaults below output_dir)"
    )
    qrun.add_argument(
        "--resume", action="store_true", help="keep succeeded jobs and retry failed jobs"
    )
    qrun.add_argument(
        "--execute",
        action="store_true",
        help="required confirmation to launch queued training jobs",
    )
    qstatus = queue.add_parser("status", help="show persisted queue status")
    qstatus.add_argument("--state-file", required=True)
    args = parser.parse_args(argv)
    if args.command == "dataset" and args.action == "import":
        assets = {}
        if args.environment_config:
            env_path = Path(args.environment_config)
            if not env_path.is_absolute():
                env_path = PROJECT_ROOT / env_path
            assets = yaml.safe_load(env_path.read_text()).get("assets", {})
        annotations = args.annotations or assets.get(
            "annotations", "third-party/beat_this_annotations"
        )
        audio_root = args.audio_root or assets.get("audio")
        feature_root = args.feature_root or assets.get("features")
        records = BeatThisImporter(
            annotations, args.revision, audio_root, feature_root
        ).import_all()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        write_registry(records, args.output)
        print(json.dumps({"recordings": len(records), "output": args.output}))
        return 0
    if args.command == "dataset":
        rows = read_registry(args.registry)
        from collections import Counter

        print(
            json.dumps(
                {
                    "recordings": len(rows),
                    "datasets": dict(Counter(r.dataset_id for r in rows)),
                    "downbeat_available": sum(r.downbeat_available for r in rows),
                    "annotation_problem_count": sum(bool(r.annotation_issues) for r in rows),
                    "annotation_problems": [
                        {"recording_id": r.recording_id, "issues": list(r.annotation_issues)}
                        for r in rows
                        if r.annotation_issues
                    ],
                },
                indent=2,
            )
        )
        return 0
    if args.command == "partition" and args.action == "create":
        config = yaml.safe_load(Path(args.config).read_text())
        manifest = create_partition(read_registry(args.registry), **config)
        save_manifest(manifest, args.output)
        print(json.dumps(manifest["counts"], indent=2))
        return 0
    if args.command == "partition":
        records = read_registry(args.registry) if args.registry else None
        print(json.dumps(load_manifest(args.manifest, records), indent=2))
        return 0
    if args.command == "queue" and args.action == "status":
        print(json.dumps(queue_status(args.state_file), indent=2))
        return 0
    config = yaml.safe_load(Path(args.config).read_text())
    environment_config = config.pop("environment_config", None)
    if environment_config:
        env_path = Path(environment_config)
        if not env_path.is_absolute():
            env_path = PROJECT_ROOT / env_path
        env_data = yaml.safe_load(env_path.read_text())
        config["environments"] = env_data["models"]
    plans = (
        []
        if args.command == "queue" and args.resume
        else prepare_swarm(config, args.registry, PROJECT_ROOT)
    )
    if args.command == "queue":
        if not args.execute:
            raise SystemExit("queue run only schedules work with explicit --execute")
        pool_arg = args.gpu_pool or config.get("gpu_pool")
        if isinstance(pool_arg, str):
            pool = [x.strip() for x in pool_arg.split(",") if x.strip()]
        elif isinstance(pool_arg, list):
            pool = [str(x) for x in pool_arg]
        else:
            pool = ["0"]
        state_file = (
            Path(args.state_file)
            if args.state_file
            else Path(config["output_dir"]) / "queue-state.json"
        )
        if not state_file.is_absolute():
            state_file = PROJECT_ROOT / state_file
        result = run_queue(plans, state_file, pool, PROJECT_ROOT, resume=args.resume)
        print(json.dumps(result, indent=2))
        return 1 if result["counts"]["failed"] else 0
    for plan in plans:
        print(json.dumps({k: v for k, v in plan.items() if k != "environment"}, indent=2))
        if args.action == "run" and args.execute:
            from beatlab.scheduler.swarm import execute

            code = execute(plan, True, PROJECT_ROOT)
            if code:
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
