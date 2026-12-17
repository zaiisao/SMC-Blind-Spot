"""Beat This adapter using its supported --data-dir native interface."""
from __future__ import annotations
import json, shutil
from pathlib import Path
from beatlab.adapters.base import RunContext

class BeatThisAdapter:
    name = "beat_this"
    def __init__(self, repository="third-party/beat_this"):
        self.repository = Path(repository)
    def environment_requirements(self):
        return {"python": ">=3.10", "native_repository": str(self.repository), "gpu": "cuda"}
    def prepare_data(self, context: RunContext) -> Path:
        """Materialize exactly the selected rows in Beat This's native layout."""
        dest = context.output_dir / "native_data"
        ann_root = dest / "annotations"
        spec_root = dest / "audio/spectrograms"
        for role in ("train", "validation", "test"):
            for rid in context.partition["recordings"][role]:
                if role == "test":
                    continue
                dataset, stem = rid.split("/", 1)
                src_ann = context.data_dir / "annotations" / dataset / "annotations/beats" / f"{stem}.beats"
                if not src_ann.exists(): raise FileNotFoundError(src_ann)
                target = ann_root / dataset / "annotations/beats" / f"{stem}.beats"
                target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src_ann, target)
                # This is a single-split export, so held-out explicit roles become
                # the native "val" label. A separate manifest preserves test.
                split = ann_root / dataset / "single.split"
                split.parent.mkdir(parents=True, exist_ok=True)
                with split.open("a") as f: f.write(f"{stem}\t{'train' if role == 'train' else 'val'}\n")
                info_src = context.data_dir / "annotations" / dataset / "info.json"
                info_target = ann_root / dataset / "info.json"
                if not info_target.exists(): shutil.copy2(info_src, info_target)
                if role in ("train", "validation"):
                    src_feat = context.data_dir / "audio/spectrograms" / dataset / f"{stem}/track.npy"
                    target_feat = spec_root / dataset / f"{stem}/track.npy"
                    if src_feat.exists():
                        target_feat.parent.mkdir(parents=True, exist_ok=True); target_feat.symlink_to(src_feat.resolve())
        # Keep the explicit test set in the immutable manifest but do not place it
        # in the native tree: upstream train.py unconditionally tests test_dataset.
        (dest / "beatlab_partition.json").write_text(json.dumps(context.partition, indent=2) + "\n")
        return dest
    def training_command(self, context: RunContext):
        args = {**context.config.get("hyperparameters", {}), "seed": context.config.get("seed", 0)}
        command = ["python", str(self.repository / "launch_scripts/train.py"), "--data-dir", str(context.output_dir / "native_data"), "--name", context.run_id, "--val", "--compile", "--no-tempo-augmentation", "--no-pitch-augmentation", "--no-mask-augmentation"]
        for key, value in sorted(args.items()):
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool): command.append(flag if value else "--no-" + key.replace("_", "-"))
            else: command.extend([flag, str(value)])
        return command
    def inference_command(self, context: RunContext, audio_path: str):
        return ["python", "-m", "beat_this.cli", audio_path]
    def collect_artifacts(self, context: RunContext):
        return [str(context.output_dir / "native_data/beatlab_partition.json"), str(context.output_dir / "provenance.json")]
