"""Train a diffusion model on Beat This spectrograms: DDA's source-domain generator.

DDA (Gao et al., CVPR 2023) trains its diffusion model on the classifier's own source data.
Here the source is Beat This's training split of one CV fold, as Beat This itself sees it:
128-band log-mel spectrograms at 50 fps, with its tempo and pitch augmentation. Excerpts of
the held-out fold are never used, so the fold-k model can adapt fold-k test pieces.

Model and diffusion are OpenAI's guided-diffusion (MIT; third-party/guided-diffusion), the
family DDA used: an unconditional ADM U-Net (1 channel, learned variance) and 1000-step DDPM
with a linear schedule. Spectrogram crops (128 bands x 512 frames, ~10 s) are scaled to
[-1, 1] by x / 4.5 - 1 (Beat This values span 0 to ~8.8).

    python scripts/dda/specdiff_train.py --fold 0 --out cache/specdiff/fold0 --gpu 2
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third-party" / "guided-diffusion"))
sys.path.insert(0, str(Path.home() / "jaehoon" / "beat_this"))
from beat_this.dataset import BeatDataModule
from beat_this.dataset.dataset import BeatTrackingDataset
from guided_diffusion.resample import UniformSampler
from guided_diffusion.script_util import create_gaussian_diffusion
from guided_diffusion.unet import UNetModel

DATA = Path.home() / "jaehoon" / "beatFM" / "data_beatthis"
SCALE = 4.5


def to_model(spect):
    """(B, T, 128) Beat This spectrogram -> (B, 1, 128, T) in [-1, 1]"""
    return (spect.float() / SCALE - 1).transpose(1, 2).unsqueeze(1)


def from_model(x):
    return ((x.squeeze(1).transpose(1, 2) + 1) * SCALE).clamp(min=0)


def build(args):
    model = UNetModel(
        image_size=128, in_channels=1, model_channels=args.channels, out_channels=2,
        num_res_blocks=2, attention_resolutions=(8, 16), dropout=0.1,
        channel_mult=(1, 1, 2, 3, 4), num_heads=4, num_head_channels=64,
        use_scale_shift_norm=True, resblock_updown=True)
    diffusion = create_gaussian_diffusion(steps=1000, learn_sigma=True, noise_schedule="linear",
                                          use_kl=False, predict_xstart=False, rescale_timesteps=False,
                                          rescale_learned_sigmas=False, timestep_respacing="")
    return model, diffusion


def main(args):
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True      # A6000 tensor cores; fp32 storage
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dev = torch.device(f"cuda:{args.gpu}")
    out = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dm = BeatDataModule(DATA, batch_size=1, fold=args.fold, spect_fps=50, test_dataset="gtzan",
                        num_workers=0)
    dm.setup("fit")                                   # train_items exclude the held-out fold
    aug = {"tempo": {"min": -20, "max": 20, "stride": 4}, "pitch": {"min": -5, "max": 6}}
    ds = BeatTrackingDataset(dm.train_items, data_folder=DATA, spect_fps=50,
                             train_length=args.frames, deterministic=False, augmentations=aug)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    print(f"fold {args.fold}: {len(dm.train_items)} training pieces, {len(ds)} excerpts", flush=True)

    model, diffusion = build(args)
    model.to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    print(f"U-Net {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sampler = UniformSampler(diffusion)
    step, start = 0, 0
    ckpt = out / "last.pt"
    if ckpt.exists():
        s = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        step = start = s["step"]
        print(f"resumed at step {step}", flush=True)

    t0, running = time.time(), []
    while step < args.steps:
        for batch in loader:
            x = to_model(batch["spect"]).to(dev, non_blocking=True)
            t, w = sampler.sample(x.shape[0], dev)
            losses = diffusion.training_losses(model, x, t)    # fp32: guided-diffusion's attention mixes dtypes under autocast
            loss = (losses["loss"] * w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
            step += 1
            running.append(loss.item())
            if step % 100 == 0:
                rate = (step - start) / (time.time() - t0)
                print(f"step {step}  loss {np.mean(running):.4f}  {rate:.2f} it/s", flush=True)
                running = []
            if step % args.save_every == 0 or step == args.steps:
                state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                         "step": step, "fold": args.fold, "args": vars(args)}
                torch.save(state, ckpt)
                torch.save({"ema": ema.state_dict(), "step": step, "fold": args.fold, "args": vars(args)},
                           out / f"ema_{step:07d}.pt")
            if step >= args.steps:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--out", default="cache/specdiff/fold0")
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--frames", type=int, default=512, help="crop length at 50 fps")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--save-every", type=int, default=10_000)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
