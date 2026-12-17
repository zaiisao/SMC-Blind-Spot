import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatlab.adapters.base import RunContext
from beatlab.adapters.beat_transformer import BeatTransformerAdapter
from beatlab.features.beat_transformer import atomic_save_feature, inventory
from beatlab.datasets.registry import Recording


def record(rid, dataset="fixture", audio=None, feature=None, downbeat=True):
    return Recording(rid, dataset, audio, feature, (0.5, 1.0, 1.5),
                     (0.5,), (1, 2, 3) if downbeat else None, downbeat,
                     None, "test", "fixture", rid.split("/", 1)[-1], None, {"dataset": dataset})


class BeatTransformerAdapterTests(unittest.TestCase):
    def test_native_cache_roundtrip_integrity_and_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); rec = record("fixture/one")
            output = root / "fixture__one/demixed.npy"
            atomic_save_feature(output, np.ones((32, 5, 128), np.float32), {"source": "fixture"})
            rows = inventory([rec], root, [])
            self.assertEqual(rows[0]["preferred_source"], "verified_native_features")
            meta = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(meta["shape"], [32, 5, 128])
            self.assertEqual(meta["feature_sha256"], rows[0]["native_feature"]["provenance"]["feature_sha256"])

    def test_missing_native_cache_fails_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); rec = record("fixture/one")
            ctx = RunContext("r", root, root / "run", {"recordings": {"train": [rec.recording_id], "validation": [], "test": []}},
                             {"feature_cache": str(root / "cache")}, [rec])
            ctx.output_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                BeatTransformerAdapter().prepare_data(ctx)

    def test_controlled_runs_reject_smc_and_gtzan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); rec = record("smc/one", dataset="smc")
            ctx = RunContext("r", root, root / "run", {"recordings": {"train": [rec.recording_id], "validation": [], "test": []}},
                             {"feature_cache": str(root / "cache")}, [rec])
            ctx.output_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "exclude SMC and GTZAN"):
                BeatTransformerAdapter().prepare_data(ctx)


if __name__ == "__main__":
    unittest.main()
