import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatlab.adapters.base import RunContext
from beatlab.adapters.beat_transformer import BeatTransformerAdapter
from beatlab.datasets.registry import Recording
from beatlab.features.beat_transformer import atomic_save_feature, inventory


def record(rid, dataset="fixture", audio=None, feature=None, downbeat=True):
    return Recording(
        rid,
        dataset,
        audio,
        feature,
        (0.5, 1.0, 1.5),
        (0.5,),
        (1, 2, 3) if downbeat else None,
        downbeat,
        None,
        "test",
        "fixture",
        rid.split("/", 1)[-1],
        None,
        {"dataset": dataset},
    )


class BeatTransformerAdapterTests(unittest.TestCase):
    def test_native_cache_roundtrip_integrity_and_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = record("fixture/one")
            output = root / "fixture__one/demixed.npy"
            atomic_save_feature(
                output,
                np.ones((32, 5, 128), np.float32),
                {
                    "source": "fixture",
                    "cache_profile": "production",
                    "cache_identity": "fixture-id",
                },
            )
            rows = inventory([rec], root, [])
            self.assertEqual(rows[0]["preferred_source"], "verified_native_features")
            meta = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(meta["shape"], [32, 5, 128])
            self.assertEqual(
                meta["feature_sha256"], rows[0]["native_feature"]["provenance"]["feature_sha256"]
            )

    def test_missing_native_cache_fails_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = record("fixture/one")
            ctx = RunContext(
                "r",
                root,
                root / "run",
                {"recordings": {"train": [rec.recording_id], "validation": [], "test": []}},
                {"feature_cache": str(root / "cache")},
                [rec],
            )
            ctx.output_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                BeatTransformerAdapter().prepare_data(ctx)

    def test_exclusions_are_partition_policy_not_adapter_blacklist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = record("smc/one", dataset="smc")
            cache = root / "cache/smc__one/demixed.npy"
            atomic_save_feature(
                cache,
                np.ones((32, 5, 128), np.float32),
                {
                    "source": "fixture",
                    "cache_profile": "production",
                    "cache_identity": "fixture-id",
                },
            )
            ctx = RunContext(
                "r",
                root,
                root / "run",
                {"recordings": {"train": [rec.recording_id], "validation": [], "test": []}},
                {"feature_cache": str(root / "cache")},
                [rec],
            )
            ctx.output_dir.mkdir()
            self.assertTrue(BeatTransformerAdapter().prepare_data(ctx).is_dir())
            ctx.output_dir = root / "excluded"
            ctx.output_dir.mkdir()
            ctx.partition["policy"] = {"exclude_datasets": ["smc"]}
            with self.assertRaisesRegex(ValueError, "declared dataset exclusions"):
                BeatTransformerAdapter().prepare_data(ctx)

    def test_native_npz_is_converted_once_to_shared_recording_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = record("fixture/one", feature=str(root / "native.npz"))
            native = np.arange(16 * 5 * 128, dtype=np.float32).reshape(16, 5, 128)
            np.savez_compressed(rec.feature_path, **{"one/track": native})
            ctx = RunContext(
                "r",
                root,
                root / "run",
                {"recordings": {"train": [rec.recording_id], "validation": [], "test": []}},
                {"feature_cache": str(root / "cache")},
                [rec],
            )
            ctx.output_dir.mkdir()
            data_dir = BeatTransformerAdapter().prepare_data(ctx)
            self.assertEqual({path.name for path in data_dir.iterdir()}, {"recordings.json"})
            path = root / "cache/fixture__one/demixed.npy"
            self.assertTrue(path.is_file())
            row = json.loads((data_dir / "recordings.json").read_text())[rec.recording_id]
            self.assertEqual(row["feature_path"], str(path.resolve()))
            loaded = np.load(row["feature_path"], mmap_mode="r", allow_pickle=False)
            self.assertIsInstance(loaded, np.memmap)
            np.testing.assert_array_equal(loaded, native)
            mtime = path.stat().st_mtime_ns
            BeatTransformerAdapter().prepare_data(ctx)
            self.assertEqual(path.stat().st_mtime_ns, mtime)


if __name__ == "__main__":
    unittest.main()
