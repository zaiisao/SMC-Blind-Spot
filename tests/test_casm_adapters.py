import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from beatlab.adapters.base import RunContext
from beatlab.scheduler.swarm import ADAPTERS

MSCNNCASMAdapter = ADAPTERS["mscnn_casm"]
TCNCASMAdapter = ADAPTERS["tcn_casm"]


def npy_bytes(array):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


class CASMAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.annotation = self.root / "annotations" / "track.beats"
        self.annotation.parent.mkdir(parents=True)
        self.annotation.write_text("0.1 1\n0.5 2\n0.9 3\n")
        self.archive = self.root / "features.npz"
        with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_STORED) as zf:
            for stem in ("train", "validation", "test", "partial"):
                zf.writestr(f"{stem}/track.npy", npy_bytes(np.zeros((64, 128), dtype=np.float16)))
                zf.writestr(
                    f"{stem}/track_ps1.npy", npy_bytes(np.ones((64, 128), dtype=np.float16))
                )
        self.records = []
        for stem, downbeat in (("train", True), ("validation", False), ("test", True)):
            self.records.append(
                type(
                    "Record",
                    (),
                    {
                        "recording_id": f"fixture/{stem}",
                        "dataset_id": "fixture",
                        "identity": stem,
                        "feature_path": str(self.archive),
                        "annotation_path": str(self.annotation),
                        "beat_times": (0.1, 0.5, 0.9),
                        "beat_positions": (1, 2, 3) if downbeat else None,
                        "downbeat_available": downbeat,
                    },
                )()
            )
        self.partition = {
            "name": "fixture",
            "policy": {"exclude_datasets": ["smc", "gtzan"]},
            "recordings": {
                "train": ["fixture/train"],
                "validation": ["fixture/validation"],
                "test": ["fixture/test"],
            },
        }

    def tearDown(self):
        self.tmp.cleanup()

    def context(self, augmentation=None):
        out = self.root / "run"
        out.mkdir(exist_ok=True)
        return RunContext(
            "fixture-run",
            self.root,
            out,
            self.partition,
            {"seed": 17, "hyperparameters": {}, "augmentation": augmentation or {}},
            self.records,
        )

    def test_adapters_are_registered_and_share_runtime_contract(self):
        self.assertIn("mscnn_casm", ADAPTERS)
        self.assertIn("tcn_casm", ADAPTERS)
        for adapter in (MSCNNCASMAdapter(), TCNCASMAdapter()):
            ctx = self.context()
            prepared = adapter.prepare_data(ctx)
            manifest = json.loads((prepared / "manifest.json").read_text())
            self.assertEqual(
                manifest["feature_contract"],
                {"bins": 128, "fps": 50.0, "representation": "Beat This log-Mel, stored float16"},
            )
            self.assertEqual(
                set(manifest["recordings"]), {"fixture/train", "fixture/validation", "fixture/test"}
            )
            command = adapter.training_command(ctx)
            self.assertIn("--recipe", command)
            self.assertIn("beatlab_controlled_shift_tolerant_bce_v1", command)
            self.assertIn("--manifest", command)

    def test_archive_is_reused_and_membership_is_exact(self):
        ctx = self.context()
        native = MSCNNCASMAdapter().prepare_data(ctx)
        manifest = json.loads((native / "manifest.json").read_text())
        row = manifest["recordings"]["fixture/train"]
        self.assertEqual(row["features"]["path"], str(self.archive.resolve()))
        self.assertEqual(row["features"]["key"], "train/track.npy")
        self.assertFalse((native / "features.npz").exists())
        self.assertEqual(row["role"], "train")

    def test_missing_precomputed_variant_fails_before_execution(self):
        ctx = self.context({"pitch": {"min": 2, "max": 2}})
        adapter = MSCNNCASMAdapter()
        with self.assertRaisesRegex(FileNotFoundError, "missing mscnn_casm feature variants"):
            adapter.prepare_data(ctx)

    def test_partial_positions_are_retained_and_downbeat_loss_is_masked(self):
        partial = type(
            "Record",
            (),
            {
                "recording_id": "fixture/partial",
                "dataset_id": "fixture",
                "identity": "train",
                "feature_path": str(self.archive),
                "annotation_path": str(self.annotation),
                "beat_times": (0.1, 0.5, 0.9),
                "beat_positions": (1, None, 3),
                "downbeat_available": False,
            },
        )()
        for adapter_type in (MSCNNCASMAdapter, TCNCASMAdapter):
            context = self.context()
            context.partition = json.loads(json.dumps(context.partition))
            context.records = list(context.records)
            context.records.append(partial)
            context.partition["recordings"]["validation"].append("fixture/partial")
            manifest_path = adapter_type().prepare_data(context) / "manifest.json"
            row = json.loads(manifest_path.read_text())["recordings"]["fixture/partial"]
            self.assertEqual(row["beat_positions"], [1, None, 3])
            self.assertFalse(row["downbeat_available"])
        trainer_source = (
            Path(__file__).resolve().parents[1] / "scripts/beatlab/casm_train.py"
        ).read_text()
        self.assertIn("mask_db = padding * db_mask", trainer_source)
        self.assertIn("[position or 0 for position in beat_positions]", trainer_source)

    def test_partition_policy_rejects_declared_exclusions(self):
        bad = type(
            "Record",
            (),
            {
                "recording_id": "smc/secret",
                "dataset_id": "smc",
                "identity": "secret",
                "feature_path": str(self.archive),
                "annotation_path": str(self.annotation),
                "beat_times": (0.1,),
                "beat_positions": None,
                "downbeat_available": False,
            },
        )()
        ctx = self.context()
        ctx.records.append(bad)
        ctx.partition["recordings"]["train"].append("smc/secret")
        with self.assertRaisesRegex(ValueError, "declared dataset exclusions"):
            MSCNNCASMAdapter().prepare_data(ctx)

    def test_model_specific_inference_command_keeps_decoder_separate(self):
        ctx = self.context()
        checkpoint = self.root / "weights.pt"
        checkpoint.write_bytes(b"fixture checkpoint")
        ctx.config.update({"decoder": "casm", "inference_checkpoint": str(checkpoint)})
        for adapter in (MSCNNCASMAdapter(), TCNCASMAdapter()):
            cmd = adapter.inference_command(ctx, "/tmp/example.npz", "demo/recording")
            self.assertIn("--decoder", cmd)
            self.assertIn("casm", cmd)
            self.assertIn("--checkpoint", cmd)


if __name__ == "__main__":
    unittest.main()
