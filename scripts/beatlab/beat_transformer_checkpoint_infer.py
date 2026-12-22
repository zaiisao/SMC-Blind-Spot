#!/usr/bin/env python3
"""Native Beat Transformer inference from a trained BeatLab checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "scripts/paper"),
    str(ROOT / "third-party/Beat-Transformer/code"),
]
import madmom  # noqa: E402 - repository-relative import path is configured above.
import run_beat_transformer as native  # noqa: E402 - repository-relative import path is configured above.
from beat_transformer_infer import materialize_44100  # noqa: E402 - repository-relative import path is configured above.
from DilatedTransformer import Demixed_DilatedTransformerModel  # noqa: E402 - repository-relative import path is configured above.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio", type=Path, nargs="?")
    p.add_argument("--demixed-feature", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--repo-root", type=Path, default=ROOT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dmodel", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--d-hid", type=int, default=1024)
    p.add_argument("--nlayers", type=int, default=9)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--attn-len", type=int, default=5)
    a = p.parse_args()
    if bool(a.audio) == bool(a.demixed_feature):
        p.error("provide exactly one of audio or --demixed-feature")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for Beat Transformer inference")
    device = torch.device(a.device)
    if a.demixed_feature:
        features = np.load(a.demixed_feature, allow_pickle=False)
        if features.ndim != 3 or features.shape[1:] != (5, 128):
            raise ValueError(
                f"demixed feature must have shape (frames, 5, 128), got {features.shape}"
            )
    else:
        audio = materialize_44100(a.audio, a.output.with_suffix(".44100.wav"))
        features = native.audio_to_demixed_mel(audio)
    x = native.mel_to_model_input(features).to(device)
    model = Demixed_DilatedTransformerModel(
        attn_len=a.attn_len,
        instr=5,
        ntoken=2,
        dmodel=a.dmodel,
        nhead=a.nhead,
        d_hid=a.d_hid,
        nlayers=a.nlayers,
        norm_first=True,
        dropout=a.dropout,
    )
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("state_dict", state))
    model.to(device).eval()
    fps = 44100 / 1024
    with torch.no_grad():
        pred, tempo = model(x)
    beat_tracker = madmom.features.beats.DBNBeatTrackingProcessor(
        min_bpm=55.0, max_bpm=215.0, fps=fps, transition_lambda=10, threshold=0.05
    )
    downbeat_tracker = madmom.features.downbeats.DBNDownBeatTrackingProcessor(
        beats_per_bar=[3, 4], min_bpm=55.0, max_bpm=215.0, fps=fps, transition_lambda=10
    )
    beat_act = torch.sigmoid(pred[0, :, 0]).cpu().numpy()
    downbeat_act = torch.sigmoid(pred[0, :, 1]).cpu().numpy()
    beat = beat_tracker(beat_act)
    from beatlab.madmom_compat import patch_ragged_dbn_candidate_selection

    patch_ragged_dbn_candidate_selection()
    downbeat = downbeat_tracker(
        np.stack([np.maximum(beat_act - downbeat_act, 0), downbeat_act], axis=-1)
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.output,
        beat_times_frames=beat,
        downbeat_times_frames=downbeat,
        tempo_logits=tempo[0].cpu().numpy(),
        tempo_bpm=int(torch.argmax(tempo[0]).item()),
        beat_activations=beat_act,
        downbeat_activations=downbeat_act,
        fps=np.asarray(fps),
        feature_shape=features.shape,
    )
    print(
        json.dumps(
            {
                "device": str(device),
                "feature_shape": list(features.shape),
                "beats": len(beat),
                "downbeats": len(downbeat),
                "output": str(a.output),
            }
        )
    )


if __name__ == "__main__":
    main()
