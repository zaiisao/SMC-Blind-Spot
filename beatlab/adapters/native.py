"""Shared external runtime integration for native CPJKU training scripts.

The pinned upstream source remains untouched. A small runtime overlay is built
from the exact submodule commit; it adds data/checkpoint path hooks, an explicit
test-dataset setting, and an opt-out from the post-fit test call.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from beatlab.adapters.base import RunContext
from beatlab.datasets.registry import (
    Recording,
    annotation_digest,
    annotation_text,
    validate_annotation,
)
from beatlab.partitions.engine import validate_partition_policy

PATCH_VERSION = "beatlab-native-paths-membership-verified-resume-v3"
MODEL_SOURCES = {
    "beat_this": ("third-party/beat_this", "beat_this", "beat_this"),
    "explore_this": ("third-party/explore_this", "explore_this", "explore_this"),
    "alignbeat": ("third-party/AlignBeat", "beat_this", "alignbeat"),
}
MODEL_PACKAGES = {
    "beat_this": ["beat_this"],
    "explore_this": ["explore_this"],
    "alignbeat": ["beat_this", "alignbeat"],
}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_SUBMODULES = {
    "beat_this": "third-party/beat_this",
    "explore_this": "third-party/explore_this",
    "alignbeat": "third-party/AlignBeat",
}
PARTITION_CONTROL_OVERRIDES = {
    "data_dir",
    "checkpoint_dir",
    "test_dataset",
    "test_after_training",
    "fold",
    "hung_data",
    "val",
    "seed",
    "no_val",
    "train",
    "validation",
    "test",
    "train_ids",
    "validation_ids",
}
NATIVE_AUG_DEFAULTS = {
    "tempo_augmentation": True,
    "pitch_augmentation": True,
    "mask_augmentation": True,
}


def _resolved_revision(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _patched_train_script(source: str, resume_signature: str = "unverified") -> str:
    replacements = [
        (
            'data_dir = Path(__file__).parent.parent.relative_to(Path.cwd()) / "data"',
            'data_dir = Path(args.data_dir) if args.data_dir else Path(__file__).parent.parent.relative_to(Path.cwd()) / "data"',
        ),
        (
            'checkpoint_dir = (\n        Path(__file__).parent.parent.relative_to(Path.cwd()) / "checkpoints"\n    )',
            'checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else Path(__file__).parent.parent.relative_to(Path.cwd()) / "checkpoints"',
        ),
        ('test_dataset="gtzan",', "test_dataset=args.test_dataset,"),
        (
            "    trainer.test(pl_model, datamodule)",
            "    if args.test_after_training:\n        trainer.test(pl_model, datamodule)",
        ),
        (
            "    trainer.fit(pl_model, datamodule, ckpt_path=args.resume_checkpoint)",
            "    if args.resume_checkpoint:\n"
            "        # Keep Lightning's weights-only loader while permitting the\n"
            "        # pathlib.PosixPath value stored in BeatLab checkpoints.\n"
            "        torch.serialization.add_safe_globals([type(Path())])\n"
            "        resume_metadata = Path(str(args.resume_checkpoint) + '.beatlab.json')\n"
            "        if not resume_metadata.is_file() or __import__('json').loads(resume_metadata.read_text()) != "
            f"{resume_signature!r}:\n"
            "            raise ValueError('resume checkpoint is incompatible with this source, configuration, or dataset')\n"
            "    checkpoint_state = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) "
            "for path in Path(checkpoint_dir).glob('*.ckpt')}\n"
            "    trainer.fit(pl_model, datamodule, ckpt_path=args.resume_checkpoint)\n"
            "    for checkpoint in Path(checkpoint_dir).glob('*.ckpt'):\n"
            "        if checkpoint_state.get(str(checkpoint)) != (checkpoint.stat().st_size, checkpoint.stat().st_mtime_ns):\n"
            "            Path(str(checkpoint) + '.beatlab.json').write_text("
            f"__import__('json').dumps({resume_signature!r}) + '\\n')",
        ),
        (
            '    parser.add_argument("--name", type=str, default="")',
            '    parser.add_argument("--name", type=str, default="")\n'
            '    parser.add_argument("--data-dir", type=str, default="")\n'
            '    parser.add_argument("--checkpoint-dir", type=str, default="")\n'
            '    parser.add_argument("--test-dataset", type=str, default="gtzan")\n'
            '    parser.add_argument("--test-after-training", default=True, action=argparse.BooleanOptionalAction)',
        ),
    ]
    for old, new in replacements:
        count = source.count(old)
        if count != 1:
            raise RuntimeError(
                f"native patch {PATCH_VERSION} expected one occurrence of {old[:60]!r}, found {count}"
            )
        source = source.replace(old, new)
    return source


class NativeBeatTrackingAdapter:
    """Generate native-layout inputs and invoke an upstream native trainer."""

    def __init__(
        self,
        python_executable: str | Path | None = None,
        repository: str | Path | None = None,
        *,
        name: str | None = None,
    ):
        if name not in MODEL_SOURCES:
            raise ValueError(f"unsupported native model {name}")
        default_repo, self.package_name, self.native_dataset_module = MODEL_SOURCES[name]
        self.name = name
        self.repository = Path(repository or default_repo).resolve()
        self.python_executable = python_executable
        self._feature_archive_cache: dict[str, set[str]] = {}

    def environment_requirements(self) -> dict[str, str]:
        return {
            "python": str(self._python_executable()),
            "native_repository": str(self.repository),
            "gpu": "cuda",
        }

    def _python_executable(self) -> Path:
        configured = self.python_executable or sys.executable
        executable = Path(configured).expanduser().resolve()
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise FileNotFoundError(
                f"configured research Python is missing or not executable: {executable}"
            )
        return executable

    @staticmethod
    def _native_feature_variants(hyperparameters: dict[str, Any]) -> list[str]:
        variants = ["track.npy"]
        if hyperparameters.get("pitch_augmentation", True):
            variants.extend(f"track_ps{n}.npy" for n in range(-5, 7) if n)
        if hyperparameters.get("tempo_augmentation", True):
            variants.extend(f"track_ts{n}.npy" for n in range(-20, 21, 4) if n)
        return variants

    def _resolve_features(
        self, recording: Recording, hyperparameters: dict[str, Any]
    ) -> tuple[str, Path]:
        path = Path(recording.feature_path) if recording.feature_path else None
        if path is None or not path.exists():
            raise FileNotFoundError(
                f"recording {recording.recording_id} has no existing feature_path in registry: {recording.feature_path}"
            )
        variants = self._native_feature_variants(hyperparameters)
        if path.suffix == ".npz":
            cache_key = str(path.resolve())
            entries = self._feature_archive_cache.get(cache_key)
            if entries is None:
                if not zipfile.is_zipfile(path):
                    raise ValueError(f"feature archive is not a valid NPZ: {path}")
                with zipfile.ZipFile(path) as archive:
                    entries = {info.filename for info in archive.infolist()}
                    compressed = [
                        i.filename
                        for i in archive.infolist()
                        if i.filename.endswith(".npy") and i.compress_type != zipfile.ZIP_STORED
                    ]
                    if compressed:
                        raise ValueError(
                            f"Beat This requires uncompressed NPZ features; compressed members in {path}: {compressed[:5]}"
                        )
                self._feature_archive_cache[cache_key] = entries
            stem = recording.recording_id.split("/", 1)[1]
            missing = [f"{stem}/{name}" for name in variants if f"{stem}/{name}" not in entries]
            if missing:
                raise FileNotFoundError(
                    f"missing Beat This feature variants for {recording.recording_id} in {path}: {missing}"
                )
            return "archive", path
        if path.suffix != ".npy":
            raise ValueError(f"feature_path must reference a Beat This NPY or NPZ asset: {path}")
        if path.name != "track.npy":
            raise ValueError(
                f"per-recording feature_path must be the native track.npy file: {path}"
            )
        source_dir = path.parent
        missing = [name for name in variants if not (source_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"missing native feature variants for {recording.recording_id} in {source_dir}: {missing}"
            )
        return "files", source_dir

    def pinned_revision(self) -> str:
        submodule_path = MODEL_SUBMODULES[self.name]
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(PROJECT_ROOT), "rev-parse", f":{submodule_path}"], text=True
            ).strip()
        except subprocess.CalledProcessError:
            revision = subprocess.check_output(
                ["git", "-C", str(PROJECT_ROOT), "rev-parse", f"HEAD:{submodule_path}"], text=True
            ).strip()
        subprocess.check_call(
            ["git", "-C", str(self.repository), "cat-file", "-e", f"{revision}^{{commit}}"]
        )
        return revision

    def _runtime_overlay(self, context: RunContext) -> tuple[Path, str]:
        revision = self.pinned_revision()
        signature = self._resume_signature(context, revision)
        overlay = context.output_dir / "native_overlay"
        marker = overlay / "beatlab-overlay.json"
        expected = {
            "model": self.name,
            "revision": revision,
            "patch_version": PATCH_VERSION,
            "resume_signature": signature,
        }
        if marker.exists() and json.loads(marker.read_text()) == expected:
            return overlay, revision
        if overlay.exists():
            shutil.rmtree(overlay)
        overlay.mkdir(parents=True)
        archive_args = [
            "git",
            "-C",
            str(self.repository),
            "archive",
            revision,
            *MODEL_PACKAGES[self.name],
            "launch_scripts/train.py",
        ]
        archive = subprocess.check_output(archive_args)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tf:
            for member in tf.getmembers():
                member_path = Path(member.name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise RuntimeError(f"unsafe path in native source archive: {member.name}")
            tf.extractall(overlay)
        train_script = overlay / "launch_scripts/train.py"
        if not train_script.is_file():
            raise RuntimeError(f"pinned upstream {self.name} has no launch_scripts/train.py")
        train_script.write_text(_patched_train_script(train_script.read_text(), signature))
        marker.write_text(json.dumps(expected, sort_keys=True, indent=2) + "\n")
        return overlay, revision

    def _resume_signature(self, context: RunContext, revision: str) -> str:
        records = {record.recording_id: record for record in context.records or []}
        selected_ids = [
            recording_id
            for role in ("train", "validation", "test")
            for recording_id in context.partition.get("recordings", {}).get(role, ())
        ]
        config = {
            key: value
            for key, value in context.config.items()
            if key not in {"resume_checkpoint", "python_executable"}
        }
        hyperparameters = dict(config.get("hyperparameters", {}))
        hyperparameters.pop("max_epochs", None)
        config["hyperparameters"] = hyperparameters
        checkpoint_paths = []
        initialization = config.get("initialization")
        if isinstance(initialization, dict) and initialization.get("checkpoint"):
            checkpoint_paths.append(("initialization", initialization["checkpoint"]))
        for key in ("base_model", "init_encoder_from", "init_all_from"):
            value = config.get("hyperparameters", {}).get(key)
            if value:
                checkpoint_paths.append((key, value))
        checkpoint_identity = []
        for key, configured_path in checkpoint_paths:
            path = Path(configured_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"initialization checkpoint missing: {path}")
            checkpoint_identity.append(
                {"key": key, "path": str(path), "sha256": _sha256_file(path)}
            )
        payload = {
            "model": self.name,
            "source_revision": revision,
            "configuration": config,
            "membership": context.partition.get("recordings", {}),
            "annotations": {
                recording_id: annotation_digest(records[recording_id])
                for recording_id in selected_ids
                if recording_id in records
            },
            "initialization_checkpoints": checkpoint_identity,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()

    def prepare_data(self, context: RunContext) -> Path:
        records = context.records
        if records is None:
            raise ValueError("run context has no verified dataset registry records")
        by_id = {r.recording_id: r for r in records}
        members = context.partition["recordings"]
        all_ids = [rid for role in ("train", "validation", "test") for rid in members[role]]
        missing = sorted(set(all_ids) - set(by_id))
        if missing:
            raise ValueError(
                f"partition contains recording IDs missing from registry: {missing[:10]}"
            )
        validate_partition_policy(context.partition, by_id)
        for recording_id in all_ids:
            validate_annotation(by_id[recording_id])
        for rid in all_ids:
            parts = rid.split("/", 1)
            if len(parts) != 2 or any(
                p in ("", ".", "..") or "\\" in p or "\t" in p or "\n" in p for p in parts
            ):
                raise ValueError(
                    f"recording ID cannot be represented safely in Beat This native paths/splits: {rid!r}"
                )
        selected = [by_id[rid] for role in ("train", "validation") for rid in members[role]]
        if not selected:
            raise ValueError("Beat This requires at least one train or validation recording")
        hyper = context.config.get("hyperparameters", {})
        out = context.output_dir / "native_data"
        staging = Path(tempfile.mkdtemp(prefix=".native-data-", dir=context.output_dir))
        try:
            ann_root = staging / "annotations"
            spec_root = staging / "audio/spectrograms"
            grouped: dict[str, list] = {}
            downbeat_values_by_dataset: dict[str, set[bool]] = {}
            for rec in selected:
                downbeat_values_by_dataset.setdefault(rec.dataset_id, set()).add(
                    rec.downbeat_available
                )
            storage_dataset_by_id = {}
            for rec in selected:
                storage_dataset = rec.dataset_id
                if (
                    len(downbeat_values_by_dataset[rec.dataset_id]) > 1
                    and not rec.downbeat_available
                ):
                    storage_dataset = f"{rec.dataset_id}__beatlab_no_downbeats"
                storage_dataset_by_id[rec.recording_id] = storage_dataset
                grouped.setdefault(storage_dataset, []).append(rec)
            for dataset, dataset_records in sorted(grouped.items()):
                has_downbeats = dataset_records[0].downbeat_available
                dataset_ann = ann_root / dataset
                (dataset_ann / "annotations/beats").mkdir(parents=True, exist_ok=True)
                (dataset_ann / "info.json").write_text(
                    json.dumps({"has_downbeats": has_downbeats}, sort_keys=True) + "\n"
                )
                role_by_id = {
                    rid: role for role in ("train", "validation") for rid in members[role]
                }
                split_lines = []
                archive_by_dataset = {}
                for rec in sorted(dataset_records, key=lambda r: r.recording_id):
                    dataset_stem, stem = rec.recording_id.split("/", 1)
                    if dataset_stem != rec.dataset_id:
                        raise ValueError(f"recording ID dataset mismatch: {rec.recording_id}")
                    target_ann = dataset_ann / "annotations/beats" / f"{stem}.beats"
                    if rec.downbeat_available:
                        canonical_annotation = annotation_text(rec)
                    else:
                        canonical_annotation = "".join(
                            f"{timestamp}\n" for timestamp in rec.beat_times
                        )
                    target_ann.write_text(canonical_annotation)
                    native_role = "train" if role_by_id[rec.recording_id] == "train" else "val"
                    split_lines.append(f"{stem}\t{native_role}\n")
                    kind, feature_source = self._resolve_features(rec, hyper)
                    native_dataset = storage_dataset_by_id[rec.recording_id]
                    target_dataset = spec_root / native_dataset
                    target_dataset.mkdir(parents=True, exist_ok=True)
                    if kind == "archive":
                        prior = archive_by_dataset.setdefault(native_dataset, feature_source)
                        if prior != feature_source:
                            raise ValueError(f"multiple NPZ feature archives for dataset {dataset}")
                        dest = spec_root / f"{native_dataset}.npz"
                        if not dest.exists():
                            dest.symlink_to(feature_source.resolve())
                    else:
                        dest_rec = target_dataset / stem
                        dest_rec.mkdir(parents=True, exist_ok=True)
                        for variant in self._native_feature_variants(hyper):
                            (dest_rec / variant).symlink_to((feature_source / variant).resolve())
                (dataset_ann / "single.split").write_text("".join(split_lines))
            (staging / "beatlab_partition.json").write_text(
                json.dumps(context.partition, sort_keys=True, indent=2) + "\n"
            )
            if out.exists():
                shutil.rmtree(out)
            staging.replace(out)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return out

    def training_command(self, context: RunContext) -> list[str]:
        overlay, revision = self._runtime_overlay(context)
        resume_checkpoint = context.config.get("resume_checkpoint")
        initialization = context.config.get("initialization", "scratch")
        if resume_checkpoint and initialization != "scratch":
            raise ValueError(
                "checkpoint resumption cannot be combined with pretrained initialization"
            )
        if resume_checkpoint:
            resume_checkpoint = Path(resume_checkpoint).expanduser().resolve()
            if not resume_checkpoint.is_file():
                raise FileNotFoundError(f"resume checkpoint missing: {resume_checkpoint}")
            signature = self._resume_signature(context, revision)
            metadata = Path(str(resume_checkpoint) + ".beatlab.json")
            if not metadata.is_file() or json.loads(metadata.read_text()) != signature:
                raise ValueError(
                    "resume checkpoint is incompatible with this source, configuration, or dataset"
                )
        command = [
            str(self._python_executable()),
            str(overlay / "launch_scripts/train.py"),
            "--data-dir",
            str(context.output_dir / "native_data"),
            "--checkpoint-dir",
            str(context.output_dir / "checkpoints"),
            "--test-dataset",
            "",
            "--no-test-after-training",
            "--name",
            context.run_id,
            "--seed",
            str(context.config.get("seed", 0)),
        ]
        if resume_checkpoint:
            command.extend(["--resume-checkpoint", str(resume_checkpoint)])
        hyper = dict(context.config.get("hyperparameters", {}))
        initialization = context.config.get("initialization", "scratch")
        if self.name == "alignbeat":
            if isinstance(initialization, dict):
                kind = initialization.get("kind")
                checkpoint = initialization.get("checkpoint")
                init_flag = {"encoder": "init_encoder_from", "full": "init_all_from"}.get(kind)
                if not init_flag or not checkpoint:
                    raise ValueError(
                        "AlignBeat initialization must use {kind: encoder|full, checkpoint: PATH}, or be 'scratch'"
                    )
                if "init_encoder_from" in hyper or "init_all_from" in hyper:
                    raise ValueError(
                        "set AlignBeat initialization either in initialization or hyperparameters, not both"
                    )
                hyper[init_flag] = str(Path(checkpoint).expanduser().resolve())
            elif initialization != "scratch":
                raise ValueError(
                    "AlignBeat initialization must be 'scratch' or a checkpoint mapping"
                )
        elif self.name == "explore_this" and isinstance(initialization, dict):
            checkpoint = initialization.get("checkpoint")
            if initialization.get("kind") != "base_model" or not checkpoint:
                raise ValueError(
                    "Explore This initialization must use {kind: base_model, checkpoint: PATH}"
                )
            if "base_model" in hyper:
                raise ValueError("duplicate Explore This base_model initialization")
            hyper["base_model"] = str(Path(checkpoint).expanduser().resolve())
        elif self.name == "beat_this" and initialization != "scratch":
            raise ValueError(
                "Beat This only supports scratch initialization; use resume_checkpoint to resume a Beat This run"
            )
        unexpected_top = set(context.config) - {
            "name",
            "hyperparameters",
            "seed",
            "initialization",
            "python_executable",
            "resume_checkpoint",
        }
        top_conflicts = sorted(PARTITION_CONTROL_OVERRIDES & unexpected_top)
        if top_conflicts:
            raise ValueError(
                f"model settings override explicit partition membership: {top_conflicts}"
            )
        other_top = sorted(unexpected_top - PARTITION_CONTROL_OVERRIDES)
        if other_top:
            raise ValueError(
                f"unknown top-level model setting(s): {other_top}; put native options under hyperparameters"
            )
        conflict = sorted(PARTITION_CONTROL_OVERRIDES & set(hyper))
        if conflict:
            raise ValueError(
                f"model hyperparameters override explicit partition membership: {conflict}"
            )
        options = self._native_option_names(overlay / "launch_scripts/train.py")
        unknown = sorted(set(hyper) - set(options))
        if unknown:
            raise ValueError(f"unknown {self.name} native hyperparameter(s): {unknown}")
        for key, value in sorted(hyper.items()):
            flag = "--" + options[key]
            if isinstance(value, bool):
                command.append(flag if value else "--no-" + options[key])
            elif isinstance(value, (list, tuple)):
                command.extend([flag, *map(str, value)])
            elif value is None or isinstance(value, dict):
                raise ValueError(f"native hyperparameter {key} must be a scalar or list")
            else:
                command.extend([flag, str(value)])
        return command

    @staticmethod
    def _native_option_names(path: Path) -> set[str]:
        source = path.read_text()
        return {
            x.replace("-", "_"): x
            for x in re.findall(r'add_argument\(\s*["\']--([a-z0-9_-]+)', source)
        }

    def execution_environment(self, context: RunContext) -> dict[str, str]:
        overlay = context.output_dir / "native_overlay"
        return {"PYTHONPATH": str(overlay)}

    def inference_command(
        self, context: RunContext, feature_path: str, recording_id: str | None = None
    ) -> list[str]:
        checkpoint = context.config.get("inference_checkpoint")
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError(
                "native inference requires an existing explicit inference_checkpoint"
            )
        if not recording_id:
            raise ValueError("native inference requires recording_id")
        overlay, _ = self._runtime_overlay(context)
        output = context.output_dir / "prediction.json"
        return [
            str(self._python_executable()),
            str(PROJECT_ROOT / "scripts/beatlab/native_infer.py"),
            "--model",
            self.name,
            "--feature-path",
            str(feature_path),
            "--recording-id",
            recording_id,
            "--checkpoint",
            str(checkpoint),
            "--decoder",
            str(context.config.get("decoder", "minimal")),
            "--device",
            str(context.config.get("device", "cuda:0")),
            "--hyperparameters",
            json.dumps(context.config.get("hyperparameters", {}), sort_keys=True),
            "--output",
            str(output),
        ]

    def provenance(
        self, context: RunContext, native_data: Path, recording_ids: list[str]
    ) -> dict[str, Any]:
        return {"native_overlay_patch_version": PATCH_VERSION}

    def collect_artifacts(self, context: RunContext) -> list[str]:
        return [
            str(context.output_dir / "native_data/beatlab_partition.json"),
            str(context.output_dir / "provenance.json"),
            str(context.output_dir / "checkpoints"),
        ]


class BeatThisAdapter(NativeBeatTrackingAdapter):
    def __init__(
        self,
        python_executable: str | Path | None = None,
        repository: str | Path = "third-party/beat_this",
    ):
        super().__init__(python_executable, repository, name="beat_this")


class ExploreThisAdapter(NativeBeatTrackingAdapter):
    def __init__(
        self,
        python_executable: str | Path | None = None,
        repository: str | Path = "third-party/explore_this",
    ):
        super().__init__(python_executable, repository, name="explore_this")


class AlignBeatAdapter(NativeBeatTrackingAdapter):
    def __init__(
        self,
        python_executable: str | Path | None = None,
        repository: str | Path = "third-party/AlignBeat",
    ):
        super().__init__(python_executable, repository, name="alignbeat")
