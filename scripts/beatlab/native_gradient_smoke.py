"""Run one real native dataset/training_step/backward check, without a Trainer.

Run this with the model's configured research interpreter and the matching
BeatLab-generated native overlay on PYTHONPATH. No optimizer or fit loop runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def move_batch(batch, device, torch):
    return {
        key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=("beat_this", "explore_this", "alignbeat"), required=True
    )
    parser.add_argument("--overlay", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-length", type=int, default=512)
    parser.add_argument("--grid-window-size", type=int, default=50)
    parser.add_argument("--transformer-dim", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=1)
    parser.add_argument("--expected-train", action="append", default=[])
    parser.add_argument("--expected-validation", action="append", default=[])
    args = parser.parse_args(argv)

    sys.path.insert(0, str(Path(args.overlay).resolve()))
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    if args.model == "explore_this":
        from explore_this.dataset import BeatDataModule
    else:
        from beat_this.dataset import BeatDataModule

    dm = BeatDataModule(
        args.data_dir,
        batch_size=1,
        train_length=args.train_length,
        spect_fps=50,
        num_workers=0,
        augmentations={},
        test_dataset="",
        length_based_oversampling_factor=0,
    )
    dm.setup(stage="fit")
    if args.expected_train and dm.train_items != args.expected_train:
        raise AssertionError(f"native train membership {dm.train_items} != {args.expected_train}")
    if args.expected_validation and dm.val_items != args.expected_validation:
        raise AssertionError(
            f"native validation membership {dm.val_items} != {args.expected_validation}"
        )

    batch = move_batch(next(iter(dm.train_dataloader())), args.device, torch)
    shared_kwargs = dict(
        spect_dim=128,
        fps=50,
        transformer_dim=args.transformer_dim,
        ff_mult=4,
        n_layers=args.n_layers,
        stem_dim=32,
        dropout={"frontend": 0.0, "transformer": 0.0},
        lr=8e-4,
        weight_decay=0.01,
        head_dim=32,
        warmup_steps=10,
        max_epochs=1,
        eval_trim_beats=5,
        partial_transformers=True,
    )
    beat_kwargs = {**shared_kwargs, "use_dbn": False, "sum_head": True}

    if args.model == "beat_this":
        from beat_this.model.pl_module import PLBeatThis

        model = PLBeatThis(
            **beat_kwargs,
            pos_weights=dm.get_train_positive_weights(widen_target_mask=3),
            loss_type="shift_tolerant_weighted_bce",
        )
    elif args.model == "explore_this":
        from explore_this.model.pl_module import PLExploreThis

        model = PLExploreThis(
            training_type="full",
            **shared_kwargs,
            grid_regularization_weight=0.1,
            grid_regularization_freq_scale=0.002,
            grid_regularization_phase_factor=2,
            grid_confidence_loss_weight=1e-5,
            grid_window_size=args.grid_window_size,
            grid_half_crossfade_frames=5,
            grid_min_freq=0.01,
            grid_bins_per_octave=3,
            grid_consistensy_prob_spread=0.05,
            grid_pred_prob_spread=0.05,
            grid_downbeat_weight=1,
            subgrid_transformer_layers=1,
            max_subgrid_meter=4,
            max_subgrid_downbeat_meter=15,
            subgrid_regularization_scale=1e-2,
            subgrid_loss_scale=1.0,
        )
    else:
        from alignbeat.constants import BPM_MAX
        from alignbeat.model.downsample import stages_from_tempo
        from alignbeat.training.priors import (
            get_train_class_prior,
            get_train_meter_prior,
            get_train_positive_weights,
        )
        from beat_this.model.pl_module import PLBeatThis

        meter_candidates = (2, 3, 4, 5, 6, 8)
        stages, candidates, tempo_floor = stages_from_tempo(args.train_length, 50, BPM_MAX)
        subset_kwargs = {
            "num_candidates": candidates,
            "train_length": args.train_length,
            "downsample_stages": stages,
            "detect_tau": 0.5,
            "attention_layers": 1,
            "onset_adjustment": False,
            "gamma": 1.0,
            "meter_prior": get_train_meter_prior(dm.train_dataset, candidates=meter_candidates),
            "data_prior": get_train_class_prior(dm.train_dataset),
            "match_event_cost": True,
            "latent_bar": False,
            "tempo_relative_b": False,
        }
        model = PLBeatThis(
            **beat_kwargs,
            pos_weights=get_train_positive_weights(dm, widen_target_mask=3),
            loss_type="shift_tolerant_weighted_bce",
            alignbeat=True,
            subset_kwargs=subset_kwargs,
        )

    model = model.to(args.device)
    model.train()
    with torch.autocast(
        device_type="cuda", dtype=torch.float16, enabled=args.device.startswith("cuda")
    ):
        loss = model.training_step(batch, 0)
    if not torch.isfinite(loss.detach()):
        raise AssertionError(f"non-finite native loss: {loss}")
    loss.float().backward()
    grad_l1 = sum(
        float(parameter.grad.detach().abs().sum())
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    if not grad_l1 > 0:
        raise AssertionError(f"no parameter gradients produced: {grad_l1}")
    print(
        json.dumps(
            {
                "model": args.model,
                "python": sys.executable,
                "torch": torch.__version__,
                "cuda_build": torch.version.cuda,
                "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device())
                if args.device.startswith("cuda")
                else None,
                "train_items": dm.train_items,
                "validation_items": dm.val_items,
                "spect_shape": list(batch["spect"].shape),
                "loss": float(loss.detach()),
                "gradient_l1_sum": grad_l1,
                "optimizer_steps": 0,
                "trainer_fit_calls": 0,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
