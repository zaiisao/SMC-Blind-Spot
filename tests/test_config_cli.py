from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from beatlab.adapters.base import RunContext
from beatlab.cli import main
from beatlab.config import (
    PROJECT_ROOT,
    load_partition_config,
    load_yaml,
    resolve_path,
    resolve_swarm_config,
)
from beatlab.scheduler.swarm import ADAPTERS

BeatThisAdapter = ADAPTERS["beat_this"]
MSCNNCASMAdapter = ADAPTERS["mscnn_casm"]
TCNCASMAdapter = ADAPTERS["tcn_casm"]


class BeatLabConfigurationTests(unittest.TestCase):
    def test_migrated_smc_swarm_matches_previous_inline_models_and_commands(self):
        previous_text = subprocess.check_output(
            ["git", "show", "d15c662:configs/swarms/smc_excluded_first.yaml"], text=True
        )
        previous = yaml.safe_load(previous_text)
        current = resolve_swarm_config(load_yaml("configs/swarms/smc_excluded_first.yaml"))

        self.assertEqual(previous["seeds"], current["seeds"])
        self.assertEqual(previous["gpu"], current["gpu"])
        self.assertEqual(list(map(str, previous["gpu_pool"])), list(map(str, current["gpu_pool"])))
        self.assertEqual(
            previous["output_dir"], str(Path(current["output_dir"]).relative_to(PROJECT_ROOT))
        )
        self.assertEqual(
            {
                name: str(resolve_path(path))
                for name, path in load_yaml(previous["environment_config"])["models"].items()
            },
            current["environments"],
        )
        self.assertEqual(
            [
                {"name": partition["name"], "manifest": str(resolve_path(partition["manifest"]))}
                for partition in previous["partitions"]
            ],
            current["partitions"],
        )
        from beatlab.partitions.engine import load_manifest

        self.assertEqual(
            load_manifest(previous["partitions"][0]["manifest"])["recordings"],
            load_manifest(current["partitions"][0]["manifest"])["recordings"],
        )
        self.assertEqual(len(previous["models"]), len(current["models"]))
        for old_model, new_model in zip(previous["models"], current["models"]):
            self.assertEqual(old_model["name"], new_model["name"])
            self.assertEqual(
                old_model.get("initialization", "scratch"),
                new_model.get("initialization", "scratch"),
            )
            self.assertEqual(old_model["hyperparameters"], new_model["hyperparameters"])

            adapter = BeatThisAdapter() if old_model["name"] == "beat_this" else None
            if old_model["name"] == "explore_this":
                from beatlab.scheduler.swarm import ADAPTERS

                ExploreThisAdapter = ADAPTERS["explore_this"]

                adapter = ExploreThisAdapter()
            elif old_model["name"] == "alignbeat":
                from beatlab.scheduler.swarm import ADAPTERS

                AlignBeatAdapter = ADAPTERS["alignbeat"]

                adapter = AlignBeatAdapter()
            assert adapter is not None
            with tempfile.TemporaryDirectory() as temporary_directory:
                output_directory = Path(temporary_directory)
                partition = {"recordings": {"train": [], "validation": [], "test": []}}
                old_context = RunContext(
                    "same",
                    PROJECT_ROOT,
                    output_directory,
                    partition,
                    {**old_model, "seed": previous["seeds"][0]},
                )
                new_context = RunContext(
                    "same",
                    PROJECT_ROOT,
                    output_directory,
                    partition,
                    {**new_model, "seed": current["seeds"][0]},
                )
                self.assertEqual(
                    adapter.training_command(old_context),
                    adapter.training_command(new_context),
                )

    def test_migrated_casm_swarm_keeps_effective_settings_and_commands(self):
        previous = yaml.safe_load(
            subprocess.check_output(
                ["git", "show", "d15c662:configs/swarms/casm_smoke.yaml"], text=True
            )
        )
        current = resolve_swarm_config(load_yaml("configs/swarms/casm_smoke.yaml"))
        self.assertEqual(previous["seeds"], current["seeds"])
        self.assertEqual(list(map(str, previous["gpu_pool"])), list(map(str, current["gpu_pool"])))
        self.assertEqual(
            [part["name"] for part in previous["partitions"]],
            [part["name"] for part in current["partitions"]],
        )
        self.assertEqual(len(previous["models"]), len(current["models"]))

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            partition = {"recordings": {"train": [], "validation": [], "test": []}}
            for old_model, new_model, adapter_type in zip(
                previous["models"],
                current["models"],
                (MSCNNCASMAdapter, TCNCASMAdapter),
            ):
                defaults = load_yaml(f"configs/models/{old_model['name']}.yaml")
                effective_hyperparameters = {
                    **defaults["hyperparameters"],
                    **old_model["hyperparameters"],
                    "model": {
                        **defaults["hyperparameters"]["model"],
                        **old_model["hyperparameters"]["model"],
                    },
                }
                self.assertEqual(effective_hyperparameters, new_model["hyperparameters"])
                old_settings = {
                    "name": old_model["name"],
                    "training_recipe": old_model["training_recipe"],
                    "augmentation": old_model.get("augmentation", {}),
                    "hyperparameters": effective_hyperparameters,
                    "seed": previous["seeds"][0],
                }
                new_settings = {
                    key: new_model[key]
                    for key in ("name", "training_recipe", "augmentation", "hyperparameters")
                    if key in new_model
                }
                new_settings["seed"] = current["seeds"][0]
                adapter = adapter_type()
                old_context = RunContext(
                    "same", PROJECT_ROOT, output_directory, partition, old_settings
                )
                new_context = RunContext(
                    "same", PROJECT_ROOT, output_directory, partition, new_settings
                )
                self.assertEqual(
                    adapter.training_command(old_context),
                    adapter.training_command(new_context),
                )

    def test_model_file_reference_and_explicit_override_match_inline_settings(self):
        model_defaults = load_yaml("configs/models/beat_this.yaml")
        referenced = resolve_swarm_config(
            {
                "output_dir": "runs/config-test",
                "models": [
                    {
                        "model_config": "configs/models/beat_this.yaml",
                        "overrides": {"hyperparameters": {"max_epochs": 2, "batch_size": 2}},
                    }
                ],
                "partitions": [{"name": "p", "manifest": "partition.json"}],
            }
        )
        inline_model = {
            **model_defaults,
            "hyperparameters": {
                **model_defaults["hyperparameters"],
                "max_epochs": 2,
                "batch_size": 2,
            },
        }
        inline = resolve_swarm_config(
            {
                "output_dir": "runs/config-test",
                "models": [inline_model],
                "partitions": [{"name": "p", "manifest": "partition.json"}],
            }
        )
        self.assertEqual(referenced["models"], inline["models"])
        self.assertEqual(referenced["partitions"], inline["partitions"])
        self.assertEqual(referenced["seeds"], inline["seeds"])

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            output.mkdir(exist_ok=True)
            adapter = BeatThisAdapter()
            with patch.object(
                adapter, "_runtime_overlay", return_value=(adapter.repository, "source")
            ):
                left = RunContext(
                    "same",
                    PROJECT_ROOT,
                    output,
                    {"recordings": {"train": [], "validation": [], "test": []}},
                    referenced["models"][0],
                )
                right = RunContext(
                    "same",
                    PROJECT_ROOT,
                    output,
                    {"recordings": {"train": [], "validation": [], "test": []}},
                    inline["models"][0],
                )
                self.assertEqual(adapter.training_command(left), adapter.training_command(right))

    def test_inline_configuration_is_preserved_without_model_defaults(self):
        config = resolve_swarm_config(
            {
                "output_dir": "runs/inline",
                "models": [{"name": "beat_this", "hyperparameters": {"max_epochs": 7}}],
                "partitions": [{"name": "p", "manifest": "partition.json"}],
            }
        )
        self.assertEqual(
            config["models"], [{"name": "beat_this", "hyperparameters": {"max_epochs": 7}}]
        )

    def test_environment_and_model_paths_resolve_from_project_root(self):
        config = resolve_swarm_config(load_yaml("configs/swarms/smc_excluded_first.yaml"))
        self.assertEqual(
            config["environments"]["beat_this"],
            str(resolve_path("/home/sogang/mnt/db_2/anaconda3/envs/analyze-smc/bin/python")),
        )
        self.assertEqual(
            config["partitions"][0]["manifest"],
            str(PROJECT_ROOT / "configs/partitions/smc_blind_spot.json"),
        )
        self.assertEqual(config["models"][0]["name"], "beat_this")
        self.assertEqual(
            load_partition_config("configs/partitions/smc_blind_spot.yaml")["name"],
            "smc-blind-spot",
        )

    def test_all_swarm_configs_resolve_and_six_model_example_is_complete(self):
        for relative_path in (
            "configs/swarms/example.yaml",
            "configs/swarms/smc_excluded_first.yaml",
            "configs/swarms/casm_smoke.yaml",
            "configs/swarms/six_model_matrix.yaml",
        ):
            resolved = resolve_swarm_config(load_yaml(relative_path))
            self.assertTrue(resolved["models"])
            self.assertTrue(resolved["partitions"])
            self.assertTrue(
                all(Path(partition["manifest"]).is_file() for partition in resolved["partitions"])
            )
        six = resolve_swarm_config(load_yaml("configs/swarms/six_model_matrix.yaml"))
        self.assertEqual(
            {model["name"] for model in six["models"]},
            {
                "beat_this",
                "explore_this",
                "alignbeat",
                "beat_transformer",
                "mscnn_casm",
                "tcn_casm",
            },
        )
        self.assertEqual(len(six["partitions"]), 2)
        self.assertEqual(six["seeds"], [0, 1])
        self.assertEqual(six["gpu_pool"], [0, 1])
        transformer = resolve_swarm_config(
            {
                "environment_config": "configs/environments/beat_transformer.yaml",
                "output_dir": "runs/bt",
                "models": [{"model_config": "configs/models/beat_transformer.yaml"}],
                "partitions": [{"name": "p", "manifest": "partition.json"}],
            }
        )
        self.assertIn("beat_transformer", transformer["environments"])

    def test_unknown_and_conflicting_configuration_is_rejected(self):
        base = {
            "output_dir": "runs/invalid",
            "models": [{"name": "beat_this"}],
            "partitions": [{"name": "p", "manifest": "partition.json"}],
        }
        for changes, message in (
            ({"unexpected": True}, "unknown swarm field"),
            (
                {"environments": {"beat_this": "python"}, "environment_config": "env.yaml"},
                "either environment_config or environments",
            ),
            (
                {
                    "models": [{"name": "beat_this", "python_executable": "model-python"}],
                    "environments": {"beat_this": "environment-python"},
                },
                "conflicting Python paths",
            ),
            (
                {
                    "models": [
                        {
                            "model_config": "configs/models/beat_this.yaml",
                            "overrides": {"unknown_field": 3},
                        }
                    ]
                },
                "unknown model override",
            ),
            ({"seeds": [1, 1]}, "seeds must be unique"),
            ({"gpu_pool": [0, 0]}, "duplicate device"),
        ):
            config = {**base, **changes}
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                resolve_swarm_config(config)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "bad.yaml"
            path.write_text("name: x\nunknown: y\n")
            with self.assertRaisesRegex(ValueError, "unknown partition field"):
                load_partition_config(path)

    def test_relative_path_convention_uses_project_root(self):
        self.assertEqual(
            resolve_path("configs/models/beat_this.yaml"),
            PROJECT_ROOT / "configs/models/beat_this.yaml",
        )
        absolute = Path("/tmp/beatlab-config-test")
        self.assertEqual(resolve_path(absolute), absolute)


class BeatLabCliTests(unittest.TestCase):
    def test_main_dispatches_to_small_handler(self):
        with patch("beatlab.cli._dataset_inspect", return_value=19) as handler:
            self.assertEqual(main(["dataset", "inspect", "registry.jsonl"]), 19)
            handler.assert_called_once()

    def test_run_confirmation_is_checked_before_configuration_or_filesystem_work(self):
        with (
            patch("beatlab.cli._load_swarm") as load_config,
            patch("beatlab.cli.prepare_swarm") as prepare,
        ):
            with self.assertRaisesRegex(SystemExit, "requires explicit --execute"):
                main(
                    ["swarm", "run", "configs/swarms/example.yaml", "--registry", "registry.jsonl"]
                )
            load_config.assert_not_called()
            prepare.assert_not_called()
        with (
            patch("beatlab.cli._load_swarm") as load_config,
            patch("beatlab.cli.prepare_swarm") as prepare,
        ):
            with self.assertRaisesRegex(SystemExit, "requires explicit --execute"):
                main(
                    ["queue", "run", "configs/swarms/example.yaml", "--registry", "registry.jsonl"]
                )
            load_config.assert_not_called()
            prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
