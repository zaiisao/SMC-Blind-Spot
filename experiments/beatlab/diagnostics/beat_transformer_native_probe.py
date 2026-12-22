#!/usr/bin/env python3
"""Validate pinned Beat Transformer forward/loss/backward and native checkpoint inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "third-party/Beat-Transformer/code")]
from DilatedTransformer import Demixed_DilatedTransformerModel  # noqa: E402 - repository-relative import path is configured above.
from optimizer import Lookahead  # noqa: E402 - repository-relative import path is configured above.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--steps", type=int, default=1)
    a = p.parse_args()
    torch.manual_seed(77)
    np.random.seed(77)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA unavailable")
    sample = np.load(a.cache, mmap_mode="r", allow_pickle=False)
    T = min(sample.shape[0], 1600)
    raw = np.asarray(sample[:T], dtype=np.float32)
    # Native per-stem power_to_db(ref=max): same equation, retained here only to
    # isolate the model probe from the legacy environment's missing librosa import.
    x = np.stack(
        [
            10 * np.log10(np.maximum(raw[:, i, :], 1e-10))
            - 10 * np.log10(max(float(raw[:, i, :].max()), 1e-10))
            for i in range(5)
        ],
        axis=0,
    )
    model = Demixed_DilatedTransformerModel(
        attn_len=2,
        instr=5,
        ntoken=2,
        dmodel=32,
        nhead=4,
        d_hid=64,
        nlayers=1,
        norm_first=True,
        dropout=0.1,
    ).to(device)
    if a.checkpoint:
        state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("state_dict", state), strict=False)
    opt = Lookahead(torch.optim.RAdam(model.parameters(), lr=1e-3), k=5, alpha=0.5)
    criterion = nn.BCEWithLogitsLoss()
    x = torch.from_numpy(x[None]).to(device)
    gt = torch.zeros((1, T, 2), device=device)
    gt[:, ::25, 0] = 1
    gt[:, 1::50, 1] = 1
    gt[:, :, 1] = -1
    result = []
    for _ in range(a.steps):
        opt.zero_grad()
        pred, tempo = model(x)
        beat_loss = criterion(pred[:, :, 0], gt[:, :, 0])
        valid = gt[:, :, 1] != -1
        down_loss = (
            criterion(pred[:, :, 1][valid], gt[:, :, 1][valid]) if valid.any() else pred.sum() * 0
        )
        tempo_gt = torch.zeros_like(tempo)
        tempo_gt[:, 120] = 1
        tempo_loss = nn.BCELoss()(torch.softmax(tempo, dim=-1), tempo_gt)
        loss = beat_loss + down_loss + tempo_loss
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5))
        opt.step()
        result.append(
            {
                "loss": float(loss),
                "beat_loss": float(beat_loss),
                "masked_downbeat": True,
                "tempo_loss": float(tempo_loss),
                "grad_norm": grad,
                "output_shape": list(pred.shape),
            }
        )
    print(
        json.dumps(
            {
                "device": str(device),
                "torch": torch.__version__,
                "feature_shape": list(raw.shape),
                "result": result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
