"""Re-render SMC excerpts with MuseControlLite, keeping their melody and dynamics.

Test-time input adaptation in the spirit of DDA (Gao et al., CVPR 2023): project a hard
excerpt toward music a beat tracker handles well, while preserving the structure that
carries its timing. Here the preserved structure is MuseControlLite's own time-locked
conditions extracted from the excerpt itself -- melody (top-4 CQT pitches per frame) and
dynamics (energy curve) -- with NO rhythm condition, so no beat tracker is involved.
Beat annotations are never read.

MuseControlLite resamples every condition to its fixed 1024-latent / 47.55 s grid, so each
excerpt is zero-padded to exactly 2,097,152 samples before extraction and the output is
cut back to the excerpt's length; this keeps the output time-aligned with the original.

Run from inside beat-guidance-gen/musecontrollite in the musecontrollite env:
    cd ~/jaehoon/beat-guidance-gen/musecontrollite
    python ~/jaehoon/Analyze-SMC/scripts/dda/rerender_smc.py --out ~/jaehoon/Analyze-SMC/cache/rerender/melody_dyn
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.getcwd())
import MuseControlLite_setup as mcl  # noqa: E402
from config_inference import get_config  # noqa: E402

SR = 44100
SAMPLES = 2097152                       # MuseControlLite's fixed clip length (47.55 s)
SMC_AUDIO = Path("/disk1/jaehoon/dataset_store/audio_by_stem/smc")
PROMPTS = {
    "drums_bass": "A clear rhythmic arrangement of this piece with steady drums and bass",
    "none": "",
}


def main(args):
    out = Path(args.out).expanduser()
    (out / "padded").mkdir(parents=True, exist_ok=True)
    config = get_config()
    config.update({"condition_type": args.conditions, "output_dir": str(out),
                   "show_result_and_plt": False, "guidance_scale_con": args.guidance_con})
    dtype = torch.float16
    extractors, ckpt = mcl.initialize_condition_extractors(config)
    pipe = mcl.setup_MuseControlLite(config, dtype, ckpt).to("cuda")

    files = sorted(SMC_AUDIO.glob("smc_*.wav"))
    if args.limit:
        files = files[:args.limit]
    meta = {"conditions": args.conditions, "prompt": PROMPTS[args.prompt], "seed": args.seed,
            "guidance_scale_con": args.guidance_con, "pieces": {}}
    for i, f in enumerate(files):
        dst = out / f.name
        if dst.exists():
            continue
        wav, sr = sf.read(f, dtype="float32", always_2d=True)
        assert sr == SR, f"{f}: {sr} Hz"
        n = len(wav)
        padded = np.zeros((SAMPLES, wav.shape[1]), np.float32)
        padded[:min(n, SAMPLES)] = wav[:SAMPLES]
        pad_path = out / "padded" / f.name
        sf.write(pad_path, padded, SR)
        with torch.no_grad():
            cond, cond_audio = mcl.process_musical_conditions(
                config, str(pad_path), extractors, str(out), i, dtype, pipe)
            gen = pipe(extracted_condition=cond, extracted_condition_audio=cond_audio,
                       prompt=PROMPTS[args.prompt], negative_prompt="",
                       num_inference_steps=config["denoise_step"],
                       guidance_scale_text=config["guidance_scale_text"],
                       guidance_scale_con=config["guidance_scale_con"],
                       guidance_scale_audio=config["guidance_scale_audio"],
                       num_waveforms_per_prompt=1, audio_end_in_s=SAMPLES / SR,
                       generator=torch.Generator().manual_seed(args.seed)).audios
        y = gen[0].T.float().cpu().numpy()[:n]                           # back to the excerpt length
        sf.write(dst, y, pipe.vae.sampling_rate)
        pad_path.unlink()
        meta["pieces"][f.stem] = {"samples": int(n)}
        print(f"[{i + 1}/{len(files)}] {f.stem}", flush=True)
        with open(out / "meta.json", "w") as fh:
            json.dump(meta, fh, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", nargs="+", default=["melody_mono", "dynamics"],
                   help="MuseControlLite condition types; never 'rhythm' (that runs a beat tracker)")
    p.add_argument("--prompt", choices=list(PROMPTS), default="drums_bass")
    p.add_argument("--guidance-con", type=float, default=1.5, help="condition guidance (release default 1.5)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    main(p.parse_args())
