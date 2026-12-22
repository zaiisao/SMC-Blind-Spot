"""Dependency-light contracts for BeatLab planning and prediction utilities."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from beatlab.predictions import load_predictions
from beatlab.scheduler.runner import run_plan
from beatlab.scheduler.swarm import ADAPTERS

BeatThisAdapter = ADAPTERS["beat_this"]
ExploreThisAdapter = ADAPTERS["explore_this"]
AlignBeatAdapter = ADAPTERS["alignbeat"]
MSCNNCASMAdapter = ADAPTERS["mscnn_casm"]
TCNCASMAdapter = ADAPTERS["tcn_casm"]


class AdapterContractTests(unittest.TestCase):
    def test_all_non_transformer_adapters_share_the_public_contract(self):
        adapters = (
            BeatThisAdapter(sys.executable),
            ExploreThisAdapter(sys.executable),
            AlignBeatAdapter(sys.executable),
            MSCNNCASMAdapter(sys.executable),
            TCNCASMAdapter(sys.executable),
        )
        for adapter in adapters:
            with self.subTest(model=adapter.name):
                for method in (
                    "pinned_revision",
                    "environment_requirements",
                    "prepare_data",
                    "training_command",
                    "inference_command",
                    "execution_environment",
                    "provenance",
                ):
                    self.assertTrue(callable(getattr(adapter, method)))


class PredictionContractTests(unittest.TestCase):
    def test_prediction_file_loads_and_rejects_duplicate_recordings(self):
        payload = {
            "schema": "beatlab.predictions.v1",
            "model": "fixture",
            "run_id": "run-1",
            "checkpoint": {"path": "/tmp/checkpoint.pt", "sha256": "a" * 64},
            "recordings": [
                {"recording_id": "set/one", "beat_times_seconds": [0.5, 1.0]},
            ],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "predictions.json"
            path.write_text(json.dumps(payload))
            self.assertEqual(load_predictions(path)["run_id"], "run-1")
            payload["recordings"].append(payload["recordings"][0])
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "duplicate prediction recording_id"):
                load_predictions(path)

    def test_failed_prediction_remains_explicit_in_prediction_file(self):
        payload = {
            "schema": "beatlab.predictions.v1",
            "checkpoint": {"path": "/tmp/checkpoint.pt", "sha256": "a" * 64},
            "recordings": [{"recording_id": "set/one", "status": "failed", "error": "fixture"}],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "predictions.json"
            path.write_text(json.dumps(payload))
            loaded = load_predictions(path)
            self.assertEqual(loaded["recordings"][0]["status"], "failed")


class SharedRunnerTests(unittest.TestCase):
    def test_runner_merges_adapter_environment_and_gpu_assignment(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan = {
                "command": [
                    sys.executable,
                    "-c",
                    "import os; assert os.environ['BEATLAB_FIXTURE'] == 'present'; "
                    "assert os.environ['CUDA_VISIBLE_DEVICES'] == '7'",
                ],
                "environment": {"BEATLAB_FIXTURE": "present"},
            }
            self.assertEqual(run_plan(plan, temporary_directory, gpu="7"), 0)


if __name__ == "__main__":
    unittest.main()
