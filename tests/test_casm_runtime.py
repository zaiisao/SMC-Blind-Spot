"""Native CASM construction and objective contracts (run in the CUDA research env)."""

import importlib.util
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class CASMRuntimeTests(unittest.TestCase):
    def test_native_backbones_shapes_and_task_masks(self):
        import sys

        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/beatlab"))
        from casm_train import build_model, native_shift_tolerant_loss

        ShiftTolerantBCELoss = native_shift_tolerant_loss()
        cases = {
            "mscnn": {
                "spect_dim": 128,
                "channels": 16,
                "n_layers": 2,
                "kernel_sizes": [3, 5],
                "dilation_cycle": [1, 2],
                "dropout": 0.0,
            },
            "tcn": {
                "spect_dim": 128,
                "channels": 8,
                "kernel_size": 5,
                "dilations": [1, 2],
                "dropout": 0.0,
                "frequency_adapter": "madmom_74",
                "original_spect_dim": 74,
            },
        }
        for arch, hyper in cases.items():
            with self.subTest(architecture=arch):
                model = build_model(arch, hyper)
                x = torch.randn(2, 128, 128)
                outputs = model(x)
                self.assertEqual(outputs["beat"].shape, (2, 128))
                self.assertEqual(outputs["downbeat"].shape, (2, 128))
                truth_b = torch.zeros_like(outputs["beat"])
                truth_b[:, 12::25] = 1
                truth_db = torch.zeros_like(outputs["downbeat"])
                truth_db[0, 12::50] = 1
                padding = torch.ones_like(truth_b)
                downbeat_mask = torch.tensor([[1.0], [0.0]])
                objective = ShiftTolerantBCELoss(pos_weight=2, tolerance=3)
                loss_b = objective(outputs["beat"], truth_b, padding)
                loss_db = objective(outputs["downbeat"], truth_db, padding * downbeat_mask)
                loss = loss_b + loss_db
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(
                    all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                )
                masked_logits = torch.randn(2, 128, requires_grad=True)
                objective(masked_logits, truth_db, padding * downbeat_mask).backward()
                self.assertEqual(float(masked_logits.grad[1].abs().sum()), 0.0)

    def test_feature_dataset_targets_and_padding_match_native_frame_rule(self):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/beatlab"))
        from casm_train import FeatureDataset

        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "features.npz"
            stream = io.BytesIO()
            np.save(stream, np.ones((40, 128), dtype=np.float16), allow_pickle=False)
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as zf:
                for stem in ("beat_only", "with_downbeat"):
                    zf.writestr(f"{stem}/track.npy", stream.getvalue())
            rows = {}
            for stem, has_db, positions in (
                ("beat_only", False, None),
                ("with_downbeat", True, [1, 2]),
            ):
                rows[stem] = {
                    "recording_id": stem,
                    "role": "train",
                    "features": {
                        "kind": "npz",
                        "path": str(archive_path),
                        "key": f"{stem}/track.npy",
                        "shape": [40, 128],
                        "augmentation_keys": {"track.npy": f"{stem}/track.npy"},
                    },
                    "beat_times": [0.1, 0.5],
                    "beat_positions": positions,
                    "downbeat_available": has_db,
                }
            dataset = FeatureDataset(
                {"recordings": rows}, "train", frames=48, augmentations={}, seed=4
            )
            x, beats, downs, pad, dbmask, rid = dataset[0]
            self.assertEqual(tuple(x.shape), (48, 128))
            self.assertEqual(int(beats[:40].sum()), 2)
            self.assertEqual(int(downs.sum()), 0)
            self.assertEqual(float(dbmask), 0.0)
            self.assertEqual(float(pad[40:].sum()), 0.0)
            x, beats, downs, pad, dbmask, rid = dataset[1]
            self.assertEqual(int(downs.sum()), 1)
            self.assertEqual(float(dbmask), 1.0)

    def test_madmom_dbn_compatibility_preserves_native_candidate_tie_rule(self):
        import sys

        import torch

        project_root = Path(__file__).resolve().parents[1]
        sys.path.insert(
            0,
            str(project_root / "third-party/casm-beat-tracking/mirex2026/third_party/beat_this"),
        )
        from beat_this.model.postprocessor import Postprocessor

        from beatlab.madmom_compat import patch_ragged_dbn_candidate_selection

        patch_ragged_dbn_candidate_selection()

        beat = np.full(501, -6, dtype=np.float32)
        beat[np.arange(20, 501, 25)] = 6
        downbeat = np.full(501, -6, dtype=np.float32)
        downbeat[np.arange(20, 501, 100)] = 6
        decoded_beats, decoded_downbeats = Postprocessor(type="dbn", fps=50)(
            torch.from_numpy(beat), torch.from_numpy(downbeat)
        )
        self.assertGreater(len(decoded_beats), 0)
        self.assertGreater(len(decoded_downbeats), 0)


if __name__ == "__main__":
    unittest.main()
