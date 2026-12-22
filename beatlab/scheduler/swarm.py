"""Deterministic planning, provenance and opt-in local execution."""

from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
from pathlib import Path
from typing import Any

from beatlab.adapters.base import RunContext
from beatlab.adapters.beat_transformer import BeatTransformerAdapter
from beatlab.adapters.casm_models import MSCNNCASMAdapter, TCNCASMAdapter
from beatlab.adapters.native import AlignBeatAdapter, BeatThisAdapter, ExploreThisAdapter
from beatlab.datasets.registry import Recording, read_registry
from beatlab.partitions.engine import load_manifest

ADAPTERS = {
    "beat_this": BeatThisAdapter,
    "explore_this": ExploreThisAdapter,
    "alignbeat": AlignBeatAdapter,
    "beat_transformer": BeatTransformerAdapter,
    "mscnn_casm": MSCNNCASMAdapter,
    "tcn_casm": TCNCASMAdapter,
}
REGISTERED_MODELS = {
    name: {"status": "implemented", "adapter": cls.__name__} for name, cls in ADAPTERS.items()
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_inputs(model_config: dict[str, Any], project_root: Path) -> list[dict[str, str]]:
    candidates: list[tuple[str, str]] = []
    for key in ("resume_checkpoint", "inference_checkpoint"):
        if model_config.get(key):
            candidates.append((key, str(model_config[key])))
    initialization = model_config.get("initialization")
    if isinstance(initialization, dict) and initialization.get("checkpoint"):
        candidates.append(("initialization.checkpoint", str(initialization["checkpoint"])))
    hyperparameters = model_config.get("hyperparameters", {})
    for key in ("resume_checkpoint", "base_model", "init_encoder_from", "init_all_from"):
        if hyperparameters.get(key):
            candidates.append((f"hyperparameters.{key}", str(hyperparameters[key])))

    result = []
    for key, configured_path in candidates:
        path = Path(configured_path).expanduser()
        if not path.is_absolute():
            path = project_root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"configured checkpoint does not exist: {path}")
        result.append({"key": key, "path": str(path), "sha256": _sha256_file(path)})
    return result


def current_parent_revision(project_root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True
    ).strip()


def expand(
    config: dict[str, Any],
    *,
    manifest_contents: dict[str, dict[str, Any]] | None = None,
    parent_revision: str = "unknown",
    registry_sha256: str = "unknown",
    upstream_revisions: dict[str, str] | None = None,
    project_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Expand model x partition x seed; identity includes complete manifest."""
    runs = []
    manifest_contents = manifest_contents or {}
    upstream_revisions = upstream_revisions or {}
    for model, partition, seed in itertools.product(
        config["models"], config["partitions"], config.get("seeds", [0])
    ):
        model_config = dict(model)
        configured_python = config.get("environments", {}).get(model["name"])
        if configured_python:
            model_config["python_executable"] = configured_python
        checkpoint_manifest = checkpoint_inputs(model_config, project_root or Path.cwd())
        manifest = manifest_contents[partition["name"]]
        resolved = {
            "model": model["name"],
            "model_config": model_config,
            "partition": partition,
            "manifest": manifest,
            "manifest_sha256": manifest["sha256"],
            "seed": seed,
            "gpu": config.get("gpu", True),
            "output_dir": config["output_dir"],
            "parent_revision": parent_revision,
            "registry_sha256": registry_sha256,
            "upstream_revision": upstream_revisions.get(model["name"], "unknown"),
            "checkpoint_inputs": checkpoint_manifest,
        }
        digest = sha256_bytes(json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode())[
            :12
        ]
        runs.append({"run_id": f"{model['name']}-{partition['name']}-s{seed}-{digest}", **resolved})
    return runs


def prepare_run(
    run: dict[str, Any],
    records: list[Recording],
    registry_sha256: str,
    project_root: Path,
) -> dict[str, Any]:
    model = run["model"]
    if model not in ADAPTERS:
        raise ValueError(f"model has no adapter: {model}")
    if model in {"mscnn_casm", "tcn_casm"}:
        adapter = ADAPTERS[model](python_executable=run["model_config"].get("python_executable"))
    else:
        adapter = ADAPTERS[model]()
    actual_revision = adapter.pinned_revision()
    expected_revision = run.get("upstream_revision", "unknown")
    if expected_revision != "unknown" and actual_revision != expected_revision:
        raise ValueError(
            f"upstream source revision changed for {model}: planned {expected_revision}, found {actual_revision}"
        )
    current_checkpoint_inputs = checkpoint_inputs(run["model_config"], project_root)
    if current_checkpoint_inputs != run.get("checkpoint_inputs", []):
        raise ValueError("checkpoint inputs changed after run planning")
    output_dir = (project_root / run["output_dir"] / run["run_id"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {**run["model_config"], "seed": run["seed"]}
    if model == "beat_transformer":
        config["python_executable"] = config.get("python_executable") or run.get(
            "python_executable"
        )
        if not config.get("feature_cache"):
            raise ValueError("Beat Transformer model config must specify feature_cache")
    context = RunContext(run["run_id"], project_root, output_dir, run["manifest"], config, records)
    native_data = adapter.prepare_data(context)
    command = adapter.training_command(context)
    revision = actual_revision
    selected_ids = [
        rid
        for role in ("train", "validation", "test")
        for rid in run["manifest"]["recordings"][role]
    ]
    by_id = {r.recording_id: r for r in records}
    init = config.get("initialization", "scratch")
    init_checkpoints = []
    init_config = config.get("initialization")
    if isinstance(init_config, dict) and init_config.get("checkpoint"):
        init_path = Path(init_config["checkpoint"]).expanduser().resolve()
        if not init_path.is_file():
            raise FileNotFoundError(f"initialization checkpoint missing: {init_path}")
        init_checkpoints.append(
            {
                "argument": init_config.get("kind"),
                "path": str(init_path),
                "sha256": sha256_bytes(init_path.read_bytes()),
            }
        )
    resume_path = config.get("resume_checkpoint")
    if resume_path:
        resume_path = Path(resume_path).expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"resume checkpoint missing: {resume_path}")
        init_checkpoints.append(
            {
                "argument": "resume_checkpoint",
                "path": str(resume_path),
                "sha256": sha256_bytes(resume_path.read_bytes()),
            }
        )
    for key in ("resume_checkpoint", "base_model", "init_encoder_from", "init_all_from"):
        value = config.get("hyperparameters", {}).get(key)
        if value:
            path = Path(value).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"initialization checkpoint missing: {path}")
            init_checkpoints.append(
                {"argument": key, "path": str(path), "sha256": sha256_bytes(path.read_bytes())}
            )
    provenance = {
        "schema": "beatlab.run-provenance.v1",
        "run_id": run["run_id"],
        "parent_repository_revision": run["parent_revision"],
        "upstream_model_revision": revision,
        "annotation_collection_revisions": sorted(
            {by_id[rid].annotation_version for rid in selected_ids}
        ),
        "registry_sha256": registry_sha256,
        "partition_manifest": run["manifest"],
        "partition_manifest_sha256": run["manifest_sha256"],
        "resolved_hyperparameters": config.get("hyperparameters", {}),
        "random_seed": run["seed"],
        "initialization": init,
        "initialization_mode": (
            "explicit_resume"
            if config.get("resume_checkpoint")
            or config.get("hyperparameters", {}).get("resume_checkpoint")
            else "pretrained_initialization"
            if init != "scratch"
            or any(
                config.get("hyperparameters", {}).get(key)
                for key in ("base_model", "init_encoder_from", "init_all_from")
            )
            else "fresh_training"
        ),
        "initialization_checkpoints": init_checkpoints,
        "resolved_configuration": {
            "model": config,
            "partition_name": run["partition"]["name"],
            "gpu_required": run["gpu"],
        },
        "native_training_command": command,
        "native_overlay_patch_version": "pending",
        "output_directory": str(output_dir),
        "native_data_directory": str(native_data),
        "checkpoint_directory": str(output_dir / "checkpoints"),
        "checkpoint_inputs": current_checkpoint_inputs,
    }
    if model in {"mscnn_casm", "tcn_casm"}:
        provenance["native_overlay_patch_version"] = "beatlab-controlled-casm-training-v1"
        provenance["training_recipe"] = config.get(
            "training_recipe", "beatlab_controlled_shift_tolerant_bce_v1"
        )
        provenance["feature_manifest"] = str(native_data / "manifest.json")
    if model == "beat_transformer":
        from beatlab.features.beat_transformer import safe_id

        cache_root = Path(config["feature_cache"]).expanduser().resolve()
        provenance["feature_provenance"] = {
            rid: json.loads((cache_root / safe_id(rid) / "demixed.json").read_text())
            for rid in selected_ids
            if (cache_root / safe_id(rid) / "demixed.json").is_file()
        }
        provenance["native_overlay_patch_version"] = (
            "beatlab-explicit-membership-native-targets-seeded-augment-v1"
        )
    elif model in {"beat_this", "explore_this", "alignbeat"}:
        from beatlab.adapters.native import PATCH_VERSION

        provenance["native_overlay_patch_version"] = PATCH_VERSION
    prov = output_dir / "provenance.json"
    prov.write_text(json.dumps(provenance, sort_keys=True, indent=2) + "\n")
    plan = {
        "run": run,
        "command": command,
        "requirements": adapter.environment_requirements(),
        "output_dir": str(output_dir),
        "provenance": str(prov),
        "adapter": adapter.name,
        "native_data": str(native_data),
        "environment": adapter.execution_environment(context),
    }
    if model == "beat_transformer":
        plan["runtime_pythonpath"] = [str(output_dir / "native_overlay/code")]
        if config.get("compatibility_overlay"):
            plan["runtime_pythonpath"].append(str(config["compatibility_overlay"]))
    elif model in {"beat_this", "explore_this", "alignbeat"}:
        plan["runtime_pythonpath"] = [str(output_dir / "native_overlay")]
    elif model in {"mscnn_casm", "tcn_casm"}:
        from beatlab.adapters.casm_models import CASM_ROOT, PINNED_BEATTHIS

        plan["runtime_pythonpath"] = [
            str(PINNED_BEATTHIS),
            str(CASM_ROOT / "mirex2026"),
            str(CASM_ROOT / "casm/src"),
        ]
    return plan


def prepare_swarm(
    config: dict[str, Any], registry_path: str | Path, project_root: Path
) -> list[dict[str, Any]]:
    registry_path = Path(registry_path)
    if not registry_path.is_absolute():
        registry_path = project_root / registry_path
    registry_sha = sha256_bytes(registry_path.read_bytes())
    records = read_registry(registry_path)
    if not records:
        raise ValueError("dataset registry is empty")
    manifests = {}
    for part in config["partitions"]:
        path = Path(part["manifest"])
        if not path.is_absolute():
            path = project_root / path
        manifests[part["name"]] = load_manifest(path, records)
    parent = current_parent_revision(project_root)
    upstream = {
        m["name"]: (
            ADAPTERS[m["name"]](python_executable=config.get("environments", {}).get(m["name"]))
            if m["name"] in {"mscnn_casm", "tcn_casm"}
            else ADAPTERS[m["name"]]()
        ).pinned_revision()
        for m in config["models"]
    }
    runs = expand(
        config,
        manifest_contents=manifests,
        parent_revision=parent,
        registry_sha256=registry_sha,
        upstream_revisions=upstream,
        project_root=project_root,
    )
    return [prepare_run(run, records, registry_sha, project_root) for run in runs]


def execute(
    plan: dict[str, Any],
    execute_requested: bool = False,
    project_root: Path | None = None,
) -> int:
    if not execute_requested:
        return 0
    return subprocess.run(
        plan["command"], cwd=project_root, env=plan["environment"], check=False
    ).returncode
