import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from beatlab.adapters.base import RunContext
from beatlab.adapters.native import (
    AlignBeatAdapter,
    BeatThisAdapter,
    ExploreThisAdapter,
    _patched_train_script,
)
from beatlab.datasets.registry import BeatThisImporter, Recording, read_registry, write_registry
from beatlab.partitions.engine import create_partition, load_manifest, save_manifest
from beatlab.scheduler.swarm import expand, prepare_swarm


def record(root, dataset, stem, *, downbeats=False, group=None, feature=True):
    ann = root / "source-annotations" / dataset / f"{stem}.beats"
    ann.parent.mkdir(parents=True, exist_ok=True)
    ann.write_text("0.123456789 1\n0.5 2\n" if downbeats else "0.123456789\n0.5\n")
    feat = root / "features" / dataset / stem / "track.npy" if feature else None
    if feat:
        feat.parent.mkdir(parents=True, exist_ok=True)
        feat.write_bytes(b"fixture")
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
        records = BeatThisImporter(
            self.root / "ann", "ann-r1", feature_root=feature_root
        ).import_all()
        self.assertEqual(records[0].beat_times, (0.123456789,))
        self.assertIsNone(records[0].downbeat_times)
        self.assertFalse(records[0].downbeat_available)
        self.assertEqual(records[0].original_fold, 3)
        self.assertEqual(Path(records[0].annotation_path), ann / "annotations/beats/song.beats")
        self.assertEqual(Path(records[0].feature_path), feature_root / "set.npz")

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
        from beatlab.adapters.native import AlignBeatAdapter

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
