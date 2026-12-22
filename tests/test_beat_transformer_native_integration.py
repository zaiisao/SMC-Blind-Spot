import ast
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatlab.adapters.base import RunContext
from beatlab.adapters.beat_transformer import REPOSITORY, BeatTransformerAdapter


class NativeBeatTransformerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import librosa  # noqa: F401 - dependency availability check
            import madmom  # noqa: F401
            import torch  # noqa: F401 - dependency availability check
        except ImportError as exc:
            raise unittest.SkipTest(f"native Beat Transformer dependencies unavailable: {exc}")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.output = cls.root / "run"
        cls.output.mkdir()
        cls.context = RunContext("native-test", Path.cwd(), cls.output, {}, {}, [])
        cls.overlay = BeatTransformerAdapter()._runtime_overlay(cls.context)
        cls.native_code = cls.overlay / "code"
        import sys

        sys.path.insert(0, str(cls.native_code))

    @classmethod
    def tearDownClass(cls):
        import sys

        if hasattr(cls, "native_code") and str(cls.native_code) in sys.path:
            sys.path.remove(str(cls.native_code))
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_native_loss_optimizer_training_function_and_augmentation_are_preserved(self):
        revision = BeatTransformerAdapter().pinned_revision()
        upstream = __import__("subprocess").check_output(
            ["git", "-C", str(REPOSITORY), "show", f"{revision}:code/train.py"], text=True
        )
        patched = (self.native_code / "train.py").read_text()

        def functions_by_name(source):
            return {
                node.name: ast.dump(node, include_attributes=False)
                for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef)
            }

        self.assertEqual(functions_by_name(upstream)["train"], functions_by_name(patched)["train"])
        self.assertIn("optim.RAdam(model.parameters()", upstream)
        self.assertIn("Lookahead(optimizer", upstream)
        self.assertIn("nn.BCEWithLogitsLoss(reduction='none'", upstream)
        self.assertIn("nn.BCELoss(reduction='none')", upstream)
        self.assertIn("ReduceLROnPlateau", upstream)
        dataset = (self.native_code / "spectrogram_dataset.py").read_text()
        self.assertIn("idx_sum = np.random.choice", dataset)
        self.assertNotIn("np.random.seed()", dataset)

    def test_zero_and_one_beat_native_tempo_targets_are_masked(self):
        from spectrogram_dataset import dataset_processing

        song = np.zeros((16, 5, 128), dtype=np.float32)
        for annotation in (np.asarray([], dtype=np.float32), np.asarray([0.5], dtype=np.float32)):
            rows = {"fixture": [[], [], [song]]}
            annotations = {"fixture": [[], [], [annotation]]}
            audio = {"fixture": [[], [], ["fixture.npy"]]}
            native = dataset_processing(
                rows,
                annotations,
                audio,
                mode="train",
                fold=0,
                fps=44100 / 1024,
                sample_size=16,
                num_folds=3,
            )
            self.assertEqual(len(native), 1)
            self.assertTrue(np.all(native.tempi[0] == -1))


if __name__ == "__main__":
    unittest.main()
