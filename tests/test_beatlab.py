import hashlib
import json
import subprocess
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

from beatlab.adapters.base import RunContext
from beatlab.adapters.native import _patched_train_script
from beatlab.datasets.registry import (
    BeatThisImporter,
    Recording,
    read_registry,
    validate_annotation,
    write_registry,
)
from beatlab.partitions.engine import create_partition, load_manifest, save_manifest
from beatlab.scheduler.swarm import ADAPTERS, expand, prepare_swarm

BeatThisAdapter = ADAPTERS["beat_this"]
ExploreThisAdapter = ADAPTERS["explore_this"]
AlignBeatAdapter = ADAPTERS["alignbeat"]
MSCNNCASMAdapter = ADAPTERS["mscnn_casm"]
TCNCASMAdapter = ADAPTERS["tcn_casm"]


def record(root, dataset, stem, *, downbeats=False, group=None, feature=True):
    ann = root / "source-annotations" / dataset / f"{stem}.beats"
    ann.parent.mkdir(parents=True, exist_ok=True)
    ann.write_text("0.123456789 1\n0.5 2\n" if downbeats else "0.123456789\n0.5\n")
    feat = root / "features" / dataset / stem / "track.npy" if feature else None
    if feat:
        feat.parent.mkdir(parents=True, exist_ok=True)
        feat.write_bytes(b"fixture")
    annotation_contents = ann.read_text()
    return Recording(
        recording_id=f"{dataset}/{stem}",
        dataset_id=dataset,
        audio_path=None,
        feature_path=str(feat) if feat else None,
        beat_times=(0.123456789, 0.5),
        downbeat_times=(0.123456789,) if downbeats else None,
        beat_positions=(1, 2) if downbeats else None,
        downbeat_available=downbeats,
        original_fold=None,
        annotation_provenance="fixture",
        annotation_version="r1",
        identity=stem,
        annotation_path=str(ann),
        grouping={"group": group} if group else {},
        annotation_text=annotation_contents,
        annotation_sha256=hashlib.sha256(annotation_contents.encode()).hexdigest(),
    )


class BeatLabTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_import_precision_missing_downbeats_and_asset_resolution(self):
        ann = self.root / "ann" / "set"
        (ann / "annotations/beats").mkdir(parents=True)
        (ann / "info.json").write_text('{"has_downbeats": false}')
        (ann / "8-folds.split").write_text("song\t3\n")
        (ann / "annotations/beats/song.beats").write_text("0.123456789\n")
        feature_root = self.root / "features"
        feature_root.mkdir()
        with zipfile.ZipFile(
            feature_root / "set.npz", "w", compression=zipfile.ZIP_STORED
        ) as archive:
            archive.writestr("song/track.npy", b"feature")
        annotation_repo = self.root / "ann"
        subprocess.run(["git", "-C", str(annotation_repo), "init"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(annotation_repo), "config", "user.email", "test@example.invalid"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(annotation_repo), "config", "user.name", "BeatLab Test"],
            check=True,
        )
        subprocess.run(["git", "-C", str(annotation_repo), "add", "set"], check=True)
        subprocess.run(
            ["git", "-C", str(annotation_repo), "commit", "-m", "fixture"],
            check=True,
            capture_output=True,
        )
        revision = subprocess.check_output(
            ["git", "-C", str(annotation_repo), "rev-parse", "HEAD"], text=True
        ).strip()
        records = BeatThisImporter(
            annotation_repo, revision, feature_root=feature_root
        ).import_all()
        self.assertEqual(records[0].beat_times, (0.123456789,))
        self.assertIsNone(records[0].downbeat_times)
        self.assertFalse(records[0].downbeat_available)
        self.assertEqual(records[0].original_fold, 3)
        self.assertEqual(Path(records[0].annotation_path), ann / "annotations/beats/song.beats")
        self.assertEqual(Path(records[0].feature_path), feature_root / "set.npz")
        self.assertEqual(records[0].annotation_text, "0.123456789\n")
        self.assertEqual(records[0].annotation_issues, ())

    def test_unverified_revision_and_malformed_annotations_are_reported(self):
        repo = self.root / "annotations"
        annotation = repo / "dataset/annotations/beats/song.beats"
        annotation.parent.mkdir(parents=True)
        (repo / "dataset/info.json").write_text('{"has_downbeats": true}')
        annotation.write_text("0.5 1\n0.4\n0.9 3\n")
        with self.assertRaisesRegex(ValueError, "cannot verify annotation source revision"):
            BeatThisImporter(repo, "missing-revision").import_all()
        subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repo), "config", "user.email", "test@example.invalid"], check=True
        )
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "BeatLab Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "add", "dataset"], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-m", "fixture"], check=True, capture_output=True
        )
        revision = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        records = BeatThisImporter(repo, revision).import_all()
        self.assertEqual(records[0].beat_positions, (1, None, 3))
        self.assertFalse(records[0].downbeat_available)
        self.assertIn("timestamps are not strictly increasing", records[0].annotation_issues)
        self.assertTrue(
            any("missing beat position label" in issue for issue in records[0].annotation_issues)
        )
        with self.assertRaisesRegex(ValueError, "invalid canonical annotation"):
            validate_annotation(records[0])
        annotation.write_text("0.5 1\n0.4 2\n0.9 3\n")
        with self.assertRaisesRegex(ValueError, "tracked changes"):
            BeatThisImporter(repo, revision).import_all()

    def test_pinned_import_ignores_untracked_annotation_directories(self):
        repo = self.root / "annotation-repo"
        for dataset in ("tracked", "local-only"):
            folder = repo / dataset
            (folder / "annotations/beats").mkdir(parents=True)
            (folder / "info.json").write_text('{"has_downbeats": false}')
            (folder / "annotations/beats/song.beats").write_text("0.1\n")
        subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repo), "config", "user.email", "beatlab@test.invalid"], check=True
        )
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "BeatLab Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "add", "tracked"], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-m", "fixture"], check=True, capture_output=True
        )
        revision = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        records = BeatThisImporter(repo, revision).import_all()
        self.assertEqual([r.recording_id for r in records], ["tracked/song"])

    def test_registry_duplicates_and_missing_assets(self):
        rec = record(self.root, "d", "a")
        path = self.root / "registry.jsonl"
        write_registry([rec], path)
        self.assertEqual(read_registry(path), [rec])
        path.write_text(path.read_text() + path.read_text())
        with self.assertRaisesRegex(ValueError, "duplicate recording IDs"):
            read_registry(path)

    def test_partial_downbeat_labels_are_preserved_without_becoming_targets(self):
        rec = record(self.root, "partial", "song", downbeats=True)
        contents = "0.123456789 1\n0.5\n"
        partial = replace(
            rec,
            beat_positions=(1, None),
            downbeat_times=None,
            downbeat_available=False,
            annotation_text=contents,
            annotation_sha256=hashlib.sha256(contents.encode()).hexdigest(),
            annotation_issues=(
                "line 2: missing beat position label",
                "dataset declares downbeats but beat positions are incomplete",
            ),
        )
        validate_annotation(partial)
        registry_path = self.root / "partial.jsonl"
        write_registry([partial], registry_path)
        loaded = read_registry(registry_path)[0]
        self.assertEqual(loaded.beat_positions, (1, None))
        self.assertFalse(loaded.downbeat_available)
        self.assertEqual(loaded.annotation_text, contents)

    def test_native_adapters_keep_partial_beat_labels_and_mask_downbeats(self):
        import numpy as np

        complete = record(self.root, "fixture", "complete", downbeats=True)
        partial_base = record(self.root, "fixture", "partial", downbeats=True)
        partial_text = "0.123456789 1\n0.5\n"
        partial = replace(
            partial_base,
            beat_positions=(1, None),
            downbeat_times=None,
            downbeat_available=False,
            annotation_text=partial_text,
            annotation_sha256=hashlib.sha256(partial_text.encode()).hexdigest(),
            annotation_issues=(
                "line 2: missing beat position label",
                "dataset declares downbeats but beat positions are incomplete",
            ),
        )
        for item in (complete, partial):
            np.save(item.feature_path, np.zeros((8, 128), dtype=np.float32))
        partition = {
            "recordings": {
                "train": [complete.recording_id],
                "validation": [partial.recording_id],
                "test": [],
            }
        }
        from beatlab.scheduler.swarm import ADAPTERS

        AlignBeatAdapter = ADAPTERS["alignbeat"]
        ExploreThisAdapter = ADAPTERS["explore_this"]

        for adapter_type in (BeatThisAdapter, ExploreThisAdapter, AlignBeatAdapter):
            adapter = adapter_type()
            output = self.root / adapter.name
            output.mkdir()
            context = RunContext(
                adapter.name,
                self.root,
                output,
                partition,
                {"hyperparameters": {"pitch_augmentation": False, "tempo_augmentation": False}},
                [complete, partial],
            )
            native = adapter.prepare_data(context)
            complete_file = native / "annotations/fixture/annotations/beats/complete.beats"
            partial_file = (
                native / "annotations/fixture__beatlab_no_downbeats/annotations/beats/partial.beats"
            )
            self.assertEqual(np.loadtxt(complete_file).shape, (2, 2))
            partial_times = np.loadtxt(partial_file)
            self.assertEqual(partial_times.shape, (2,))
            np.testing.assert_allclose(partial_times, partial.beat_times)
            self.assertTrue(
                json.loads(
                    (native / "annotations/fixture__beatlab_no_downbeats/info.json").read_text()
                )["has_downbeats"]
                is False
            )

    def test_beat_transformer_loader_masks_partial_downbeats_but_keeps_beats(self):
        import ast
        import types
        from typing import Any

        import numpy as np

        from beatlab.adapters.beat_transformer import _DATA_MODULE

        tree = ast.parse(_DATA_MODULE)
        loader_function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_loaders"
        )
        module = ast.Module(body=[loader_function], type_ignores=[])
        captured = {}

        def dataset_processing(**kwargs):
            captured[kwargs["mode"]] = kwargs["full_annotation"]
            return types.SimpleNamespace()

        namespace = {
            "Any": Any,
            "DataLoader": lambda dataset, **kwargs: dataset,
            "Path": Path,
            "dataset_processing": dataset_processing,
            "json": json,
            "np": np,
        }
        exec(compile(module, "beatlab_data.py", "exec"), namespace)
        feature_path = self.root / "partial.npy"
        np.save(feature_path, np.zeros((4, 5, 128), dtype=np.float32))
        manifest_path = self.root / "recordings.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "partial/song": {
                        "role": "train",
                        "feature_path": str(feature_path),
                        "annotation": [[0.1, 1], [0.5, None]],
                        "downbeat_available": False,
                    }
                }
            )
        )
        namespace["build_loaders"](manifest_path, 50, 4)
        annotation = captured["train"]["partial/song"][2][0]
        np.testing.assert_allclose(annotation, [0.1, 0.5])

    def test_resume_signatures_allow_epoch_extension_only(self):
        from beatlab.adapters.beat_transformer import _patch_upstream_train, _resume_signature

        rec = record(self.root, "fixture", "song")
        partition = {"recordings": {"train": [rec.recording_id], "validation": [], "test": []}}
        first = RunContext(
            "resume", self.root, self.root, partition, {"hyperparameters": {"max_epochs": 5}}, [rec]
        )
        extended = RunContext(
            "resume",
            self.root,
            self.root,
            partition,
            {"hyperparameters": {"max_epochs": 12}},
            [rec],
        )
        self.assertEqual(
            BeatThisAdapter()._resume_signature(first, "source"),
            BeatThisAdapter()._resume_signature(extended, "source"),
        )
        changed_native_science = RunContext(
            "resume",
            self.root,
            self.root,
            partition,
            {"hyperparameters": {"max_epochs": 12, "learning_rate": 0.01}},
            [rec],
        )
        self.assertNotEqual(
            BeatThisAdapter()._resume_signature(first, "source"),
            BeatThisAdapter()._resume_signature(changed_native_science, "source"),
        )
        bt_first = RunContext(
            "resume", self.root, self.root, partition, {"hyperparameters": {"epochs": 5}}, [rec]
        )
        bt_extended = RunContext(
            "resume", self.root, self.root, partition, {"hyperparameters": {"epochs": 12}}, [rec]
        )
        self.assertEqual(
            _resume_signature(bt_first, "source"), _resume_signature(bt_extended, "source")
        )
        changed_science = RunContext(
            "resume",
            self.root,
            self.root,
            partition,
            {"hyperparameters": {"epochs": 12, "learning_rate": 0.01}},
            [rec],
        )
        self.assertNotEqual(
            _resume_signature(bt_first, "source"), _resume_signature(changed_science, "source")
        )

        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD:third-party/Beat-Transformer"], text=True
        ).strip()
        upstream_train = subprocess.check_output(
            [
                "git",
                "-C",
                "third-party/Beat-Transformer",
                "show",
                f"{revision}:code/train.py",
            ],
            text=True,
        )
        patched_train = _patch_upstream_train(upstream_train, bt_extended, "resume-signature")
        compile(patched_train, "beat-transformer-train.py", "exec")
        self.assertIn('scheduler.load_state_dict(_beatlab_state["scheduler"])', patched_train)
        self.assertIn("for epoch in range(_beatlab_start, N_EPOCH)", patched_train)

        casm_source = (
            Path(__file__).resolve().parents[1] / "scripts/beatlab/casm_train.py"
        ).read_text()
        self.assertIn('if key != "epochs"', casm_source)
        self.assertIn('sched.load_state_dict(state["scheduler_state"])', casm_source)

    def test_registry_text_and_parsed_annotation_fields_cannot_diverge(self):
        rec = record(self.root, "mismatch", "song")
        mismatched = replace(rec, annotation_text="0.25\n0.5\n")
        with self.assertRaisesRegex(ValueError, "do not match canonical annotation text"):
            validate_annotation(mismatched)

    def test_partition_exclusions_disjoint_group_and_hash(self):
        records = [
            record(self.root, d, str(i), group=f"g-{d}-{i}")
            for d in ("ballroom", "smc", "gtzan")
            for i in range(3)
        ]
        part = create_partition(
            records, exclude_datasets=["smc", "gtzan"], seed=7, group_aware=True
        )
        self.assertTrue(
            all(
                not rid.startswith(("smc/", "gtzan/"))
                for role in part["recordings"].values()
                for rid in role
            )
        )
        flat = [rid for role in part["recordings"].values() for rid in role]
        self.assertEqual(len(flat), len(set(flat)))
        target = self.root / "partition.json"
        save_manifest(part, target)
        loaded = load_manifest(target, records)
        self.assertEqual(loaded["recordings"], part["recordings"])
        raw = json.loads(target.read_text())
        raw["recordings"]["test"].append("ballroom/unknown")
        target.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_manifest(target, records)

    def test_group_aware_role_exclusions_allocate_using_recording_counts(self):
        records = (
            [
                record(self.root, "large_train", str(index), group="large-train")
                for index in range(4)
            ]
            + [
                record(self.root, "large_validation", str(index), group="large-validation")
                for index in range(4)
            ]
            + [record(self.root, "small", "0", group="small")]
        )
        partition = create_partition(
            records,
            ratios={"train": 0.5, "validation": 0.5, "test": 0.0},
            exclude_datasets_by_role={"train": ["large_validation"], "validation": ["large_train"]},
            group_aware=True,
            seed=0,
        )
        self.assertEqual(len(partition["recordings"]["train"]), 4)
        self.assertEqual(len(partition["recordings"]["validation"]), 5)
        self.assertEqual(partition["recordings"]["test"], [])

    def test_duplicate_membership_and_group_leakage_rejected(self):
        records = [
            record(self.root, "d", str(i), group="same" if i < 2 else str(i)) for i in range(3)
        ]
        with self.assertRaisesRegex(ValueError, "duplicate recording IDs"):
            create_partition(records, train=["d/0", "d/0"])
        with self.assertRaisesRegex(ValueError, "groups cross"):
            create_partition(
                records, train=["d/0"], validation=["d/1"], test=["d/2"], group_aware=True
            )

    def test_partition_ratios_folds_and_dataset_policies(self):
        records = [
            record(self.root, dataset, str(index), group=f"{dataset}-{index}")
            for dataset in ("ordinary", "smc", "gtzan")
            for index in range(3)
        ]
        for ratios in (
            {"train": float("nan"), "validation": 0.5, "test": 0.5},
            {"train": -0.1, "validation": 0.6, "test": 0.5},
        ):
            with self.assertRaisesRegex(ValueError, "ratios"):
                create_partition(records, ratios=ratios)
        with self.assertRaisesRegex(ValueError, "zero-ratio test"):
            create_partition(
                records,
                train=["ordinary/0"],
                validation=[],
                test=["ordinary/1"],
                ratios={"train": 1.0, "validation": 0.0, "test": 0.0},
            )

        for index, rec in enumerate(records):
            object.__setattr__(rec, "original_fold", index % 3)
        fold_rules = {"train": [0], "validation": [1], "test": [2]}
        first = create_partition(records, folds_by_role=fold_rules)
        second = create_partition(records, folds_by_role=fold_rules)
        self.assertEqual(first["recordings"], second["recordings"])
        self.assertEqual(first["selection"]["folds_by_role"], fold_rules)
        self.assertIsNone(first["selection"]["ratios"])
        self.assertEqual(
            first["recordings"],
            {
                "train": ["gtzan/0", "ordinary/0", "smc/0"],
                "validation": ["gtzan/1", "ordinary/1", "smc/1"],
                "test": ["gtzan/2", "ordinary/2", "smc/2"],
            },
        )

        controlled = create_partition(
            records,
            exclude_datasets=["gtzan"],
            exclude_datasets_by_role={"train": ["smc"], "validation": ["smc"]},
            train=["ordinary/0"],
            validation=["ordinary/1"],
            test=["smc/0"],
        )
        self.assertEqual(controlled["policy"]["exclude_datasets"], ["gtzan"])
        self.assertIn("smc/0", controlled["recordings"]["test"])
        self.assertNotIn("smc/0", controlled["recordings"]["train"])

        ratio_partition = create_partition(
            records, ratios={"train": 0.5, "validation": 0.25, "test": 0.25}
        )
        self.assertEqual(
            ratio_partition["selection"]["ratios"],
            {"train": 0.5, "validation": 0.25, "test": 0.25},
        )
        self.assertEqual(
            create_partition(records)["selection"]["ratios"],
            {"train": 0.8, "validation": 0.1, "test": 0.1},
        )

    def test_checkpoint_content_changes_run_identity(self):
        checkpoint = self.root / "initial.pt"
        checkpoint.write_bytes(b"first weights")
        config = {
            "models": [
                {
                    "name": "beat_this",
                    "initialization": {"kind": "base_model", "checkpoint": str(checkpoint)},
                }
            ],
            "partitions": [{"name": "p"}],
            "output_dir": "runs",
        }
        manifest = {
            "p": {"sha256": "fixed", "recordings": {"train": [], "validation": [], "test": []}}
        }
        first = expand(config, manifest_contents=manifest)[0]
        checkpoint.write_bytes(b"different weights")
        second = expand(config, manifest_contents=manifest)[0]
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertNotEqual(first["checkpoint_inputs"], second["checkpoint_inputs"])

    def test_prepare_run_rejects_source_revision_change(self):
        from unittest.mock import patch

        manifest = {
            "p": {"sha256": "fixed", "recordings": {"train": [], "validation": [], "test": []}}
        }
        config = {
            "models": [{"name": "beat_this"}],
            "partitions": [{"name": "p"}],
            "output_dir": "runs",
        }
        run = expand(
            config,
            manifest_contents=manifest,
            upstream_revisions={"beat_this": "expected"},
        )[0]
        with patch(
            "beatlab.adapters.native.NativeBeatTrackingAdapter.pinned_revision",
            return_value="actual",
        ):
            with self.assertRaisesRegex(ValueError, "source revision changed"):
                from beatlab.scheduler.swarm import prepare_run

                prepare_run(run, [], "registry", self.root)

    def test_smc_blind_spot_policy_excludes_training_and_selection_only(self):
        import yaml

        config_path = Path(__file__).resolve().parents[1] / "configs/partitions/smc_blind_spot.yaml"
        config = yaml.safe_load(config_path.read_text())
        records = [
            record(self.root, dataset, str(index), group=f"{dataset}-{index}")
            for dataset in ("ordinary", "smc", "gtzan")
            for index in range(4)
        ]
        partition = create_partition(records, **config)
        for role in ("train", "validation"):
            datasets = {record_id.split("/", 1)[0] for record_id in partition["recordings"][role]}
            self.assertNotIn("smc", datasets)
            self.assertNotIn("gtzan", datasets)
        test_datasets = {
            record_id.split("/", 1)[0] for record_id in partition["recordings"]["test"]
        }
        self.assertIn("smc", test_datasets)
        self.assertNotIn("gtzan", test_datasets)

    def test_existing_smc_partition_membership_is_preserved_with_policy_metadata(self):
        manifest_path = (
            Path(__file__).resolve().parents[1] / "configs/partitions/smc_blind_spot.json"
        )
        manifest = load_manifest(manifest_path)
        self.assertEqual(
            manifest["selection"]["selection_basis"],
            "preserved existing membership; original generation rules unavailable",
        )
        self.assertEqual(manifest["policy"]["exclude_datasets"], ["gtzan"])
        self.assertEqual(
            manifest["policy"]["exclude_datasets_by_role"],
            {"train": ["smc"], "validation": ["smc"]},
        )
        self.assertTrue(
            all(
                not recording_id.startswith(("smc/", "gtzan/"))
                for role_ids in manifest["recordings"].values()
                for recording_id in role_ids
            )
        )

    def test_manifest_rejects_membership_violating_declared_dataset_exclusion(self):
        records = [record(self.root, "smc", "excluded")]
        manifest = create_partition(records, train=["smc/excluded"], validation=[], test=[])
        manifest["policy"]["exclude_datasets"] = ["smc"]
        path = self.root / "excluded-partition.json"
        save_manifest(manifest, path)
        with self.assertRaisesRegex(ValueError, "violates its declared dataset exclusions"):
            load_manifest(path, records)

    def test_group_aware_partition_requires_group_metadata(self):
        records = [record(self.root, "d", "one"), record(self.root, "d", "two")]
        with self.assertRaisesRegex(ValueError, "requires group metadata"):
            create_partition(records, group_aware=True)

    def test_native_layout_idempotence_and_partition_membership(self):
        records = [record(self.root, "ds", s) for s in ("tr", "va", "te")]
        manifest = {
            "schema": "beatlab.partition.v1",
            "group_aware": False,
            "recordings": {"train": ["ds/tr"], "validation": ["ds/va"], "test": ["ds/te"]},
        }
        output = self.root / "run"
        output.mkdir()
        ctx = RunContext(
            "run",
            self.root,
            output,
            manifest,
            {"hyperparameters": {"tempo_augmentation": False, "pitch_augmentation": False}},
            records,
        )
        adapter = BeatThisAdapter()
        native = adapter.prepare_data(ctx)
        split = (native / "annotations/ds/single.split").read_text().splitlines()
        self.assertEqual(split, ["tr\ttrain", "va\tval"])
        self.assertFalse((native / "annotations/ds/annotations/beats/te.beats").exists())
        adapter.prepare_data(ctx)
        self.assertEqual((native / "annotations/ds/single.split").read_text().splitlines(), split)
        self.assertEqual(
            len(list((native / "annotations/ds/annotations/beats").glob("*.beats"))), 2
        )

    def test_all_six_integrations_materialize_registry_annotations(self):
        import numpy as np

        from beatlab.adapters.beat_transformer import BeatTransformerAdapter
        from beatlab.scheduler.swarm import ADAPTERS

        MSCNNCASMAdapter = ADAPTERS["mscnn_casm"]
        TCNCASMAdapter = ADAPTERS["tcn_casm"]
        from beatlab.features.beat_transformer import atomic_save_feature

        canonical_text = "0.125 1\n0.5 2\n0.875 3\n"
        canonical_times = (0.125, 0.5, 0.875)
        canonical_positions = (1, 2, 3)
        records = []
        for role in ("train", "validation", "test"):
            rec = record(self.root, "fixture", role, downbeats=True)
            Path(rec.feature_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(rec.feature_path, np.zeros((64, 128), dtype=np.float32))
            Path(rec.annotation_path).write_text("9.0 4\n")
            records.append(
                replace(
                    rec,
                    beat_times=canonical_times,
                    beat_positions=canonical_positions,
                    downbeat_times=(0.125,),
                    annotation_text=canonical_text,
                    annotation_sha256=hashlib.sha256(canonical_text.encode()).hexdigest(),
                )
            )
        partition = {
            "recordings": {
                "train": ["fixture/train"],
                "validation": ["fixture/validation"],
                "test": ["fixture/test"],
            }
        }
        native_results = []
        for adapter_type in (BeatThisAdapter, ExploreThisAdapter, AlignBeatAdapter):
            adapter = adapter_type()
            output = self.root / adapter.name
            output.mkdir()
            context = RunContext(
                adapter.name,
                self.root,
                output,
                partition,
                {"hyperparameters": {"pitch_augmentation": False, "tempo_augmentation": False}},
                records,
            )
            native_results.append(adapter_type().prepare_data(context))
        for native in native_results:
            for stem in ("train", "validation"):
                rows = np.loadtxt(native / f"annotations/fixture/annotations/beats/{stem}.beats")
                np.testing.assert_allclose(rows[:, 0], canonical_times)
                np.testing.assert_array_equal(rows[:, 1], canonical_positions)

        casm_outputs = []
        for adapter_type in (MSCNNCASMAdapter, TCNCASMAdapter):
            adapter = adapter_type()
            output = self.root / adapter.name
            output.mkdir()
            context = RunContext(adapter.name, self.root, output, partition, {}, records)
            casm_outputs.append(adapter.prepare_data(context))
        for output in casm_outputs:
            manifest = json.loads((output / "manifest.json").read_text())
            for row in manifest["recordings"].values():
                self.assertEqual(tuple(row["beat_times"]), canonical_times)
                self.assertEqual(tuple(row["beat_positions"]), canonical_positions)

        cache_root = self.root / "bt-cache"
        for rec in records:
            atomic_save_feature(
                cache_root / f"{rec.recording_id.replace('/', '__')}/demixed.npy",
                np.zeros((64, 5, 128), dtype=np.float32),
                {"source": "fixture", "cache_identity": "fixture"},
            )
        output = self.root / "BeatTransformerAdapter"
        output.mkdir()
        context = RunContext(
            "beat-transformer",
            self.root,
            output,
            partition,
            {"feature_cache": str(cache_root)},
            records,
        )
        data_dir = BeatTransformerAdapter().prepare_data(context)
        manifest = json.loads((data_dir / "recordings.json").read_text())
        for row in manifest.values():
            self.assertEqual(
                row["annotation"], [[t, p] for t, p in zip(canonical_times, canonical_positions)]
            )

    def test_default_native_augmentations_preserved_and_missing_variants_fail(self):
        rec = record(self.root, "ds", "one")
        ctx = RunContext(
            "r",
            self.root,
            self.root / "r",
            {"recordings": {"train": ["ds/one"], "validation": [], "test": []}},
            {"hyperparameters": {}},
            [rec],
        )
        ctx.output_dir.mkdir()
        with self.assertRaisesRegex(FileNotFoundError, "missing native feature variants"):
            BeatThisAdapter().prepare_data(ctx)
        cmd = BeatThisAdapter().training_command(ctx)
        self.assertNotIn("--no-tempo-augmentation", cmd)
        self.assertNotIn("--no-pitch-augmentation", cmd)
        self.assertNotIn("--no-mask-augmentation", cmd)

    def test_native_training_argument_compatibility_and_test_suppression(self):
        pinned = "c8c320e84f1a4e5b291327debe754734ea802afc"
        import subprocess

        source = subprocess.check_output(
            ["git", "-C", "third-party/beat_this", "show", f"{pinned}:launch_scripts/train.py"],
            text=True,
        )
        patched = _patched_train_script(source)
        compile(patched, "native-train.py", "exec")
        for flag in ("--data-dir", "--checkpoint-dir", "--test-dataset", "--test-after-training"):
            self.assertIn(flag, patched)
        self.assertIn("if args.test_after_training", patched)
        ctx = RunContext(
            "r",
            self.root,
            self.root,
            {"recordings": {"train": [], "validation": [], "test": []}},
            {"seed": 2, "hyperparameters": {"max_epochs": 1}},
        )
        command = BeatThisAdapter().training_command(ctx)
        for flag in (
            "--data-dir",
            "--checkpoint-dir",
            "--test-dataset",
            "--no-test-after-training",
        ):
            self.assertIn(flag, command)
        for adapter in (ExploreThisAdapter(), AlignBeatAdapter()):
            overlay, _ = adapter._runtime_overlay(ctx)
            script = (overlay / "launch_scripts/train.py").read_text()
            self.assertIn("--data-dir", script)
            self.assertIn("--checkpoint-dir", script)
            self.assertIn("if args.test_after_training", script)

    def test_partition_controls_cannot_be_overridden_by_model(self):
        ctx = RunContext(
            "r",
            self.root,
            self.root,
            {"recordings": {"train": [], "validation": [], "test": []}},
            {"seed": 8, "hyperparameters": {"fold": 2}},
        )
        with self.assertRaisesRegex(ValueError, "override explicit partition"):
            BeatThisAdapter().training_command(ctx)

    def test_alignbeat_scratch_and_native_checkpoint_initialization(self):
        from beatlab.scheduler.swarm import ADAPTERS

        AlignBeatAdapter = ADAPTERS["alignbeat"]

        scratch = RunContext(
            "scratch",
            self.root,
            self.root,
            {"recordings": {"train": [], "validation": [], "test": []}},
            {"seed": 1, "initialization": "scratch", "hyperparameters": {}},
        )
        scratch_cmd = AlignBeatAdapter().training_command(scratch)
        self.assertNotIn("--init-encoder-from", scratch_cmd)
        checkpoint = self.root / "encoder.ckpt"
        checkpoint.write_bytes(b"weights")
        initialized = RunContext(
            "init",
            self.root,
            self.root,
            {"recordings": {"train": [], "validation": [], "test": []}},
            {
                "seed": 1,
                "initialization": {"kind": "encoder", "checkpoint": str(checkpoint)},
                "hyperparameters": {},
            },
        )
        init_cmd = AlignBeatAdapter().training_command(initialized)
        self.assertIn("--init_encoder_from", init_cmd)
        self.assertIn(str(checkpoint), init_cmd)

    def test_swarm_identity_includes_manifest_and_outputs_are_independent(self):
        manifest = {
            "name": "p",
            "sha256": "abc",
            "recordings": {"train": ["d/a"], "validation": [], "test": []},
        }
        config = {
            "models": [{"name": "beat_this"}],
            "partitions": [{"name": "p"}],
            "seeds": [1, 2],
            "output_dir": "runs",
        }
        a = expand(config, manifest_contents={"p": manifest})
        changed = dict(manifest, sha256="def")
        b = expand(config, manifest_contents={"p": changed})
        self.assertNotEqual(a[0]["run_id"], b[0]["run_id"])
        self.assertNotEqual(a[0]["run_id"], a[1]["run_id"])

    def test_resolved_execution_pipeline_writes_provenance_and_unique_outputs(self):
        records = [record(self.root, "ds", s) for s in ("tr", "va", "te")]
        for rec in records:
            Path(rec.feature_path).write_bytes(b"feature")
        registry = self.root / "registry.jsonl"
        write_registry(records, registry)
        manifest = create_partition(records, train=["ds/tr"], validation=["ds/va"], test=["ds/te"])
        manifest_path = self.root / "partition.json"
        save_manifest(manifest, manifest_path)
        manifest = load_manifest(manifest_path, records)
        config = {
            "data_dir": str(self.root),
            "output_dir": str(self.root / "runs"),
            "seeds": [2, 3],
            "models": [
                {
                    "name": "beat_this",
                    "hyperparameters": {
                        "tempo_augmentation": False,
                        "pitch_augmentation": False,
                        "max_epochs": 1,
                    },
                }
            ],
            "partitions": [{"name": "p", "manifest": str(manifest_path)}],
        }
        plans = prepare_swarm(config, registry, Path(__file__).resolve().parents[1])
        self.assertEqual(len(plans), 2)
        self.assertNotEqual(plans[0]["output_dir"], plans[1]["output_dir"])
        for plan in plans:
            provenance = json.loads(Path(plan["provenance"]).read_text())
            self.assertEqual(provenance["partition_manifest"]["recordings"], manifest["recordings"])
            self.assertEqual(provenance["partition_manifest_sha256"], manifest["sha256"])
            self.assertEqual(
                provenance["upstream_model_revision"], "c8c320e84f1a4e5b291327debe754734ea802afc"
            )
            self.assertIn("--checkpoint-dir", provenance["native_training_command"])
            self.assertIn("--no-test-after-training", provenance["native_training_command"])

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("torch")
        and __import__("importlib").util.find_spec("numpy")
        and __import__("importlib").util.find_spec("pytorch_lightning"),
        "native training dependencies unavailable",
    )
    def test_actual_native_datamodule_membership(self):
        import sys

        import numpy as np

        records = [record(self.root, "fixture", s) for s in ("tr", "va", "te")]
        for rec in records:
            path = Path(rec.feature_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.ones((80, 128), dtype=np.float32))
        manifest = {
            "schema": "beatlab.partition.v1",
            "group_aware": False,
            "recordings": {
                "train": ["fixture/tr"],
                "validation": ["fixture/va"],
                "test": ["fixture/te"],
            },
        }
        output = self.root / "run"
        output.mkdir()
        ctx = RunContext(
            "r",
            self.root,
            output,
            manifest,
            {"hyperparameters": {"tempo_augmentation": False, "pitch_augmentation": False}},
            records,
        )
        adapter = BeatThisAdapter()
        native = adapter.prepare_data(ctx)
        overlay, _ = adapter._runtime_overlay(ctx)
        sys.path.insert(0, str(overlay))
        try:
            from beat_this.dataset import BeatDataModule

            dm = BeatDataModule(
                native,
                augmentations={},
                test_dataset="",
                length_based_oversampling_factor=0,
                num_workers=0,
            )
            dm.setup("fit")
            self.assertEqual(dm.train_items, ["fixture/tr"])
            self.assertEqual(dm.val_items, ["fixture/va"])
        finally:
            sys.path.remove(str(overlay))


if __name__ == "__main__":
    unittest.main()
