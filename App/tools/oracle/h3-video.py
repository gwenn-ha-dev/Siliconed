#!/usr/bin/env python3
"""MiniMax-H3's goldens (the video): what `siliconed check h3 <stage>` judges the engine against.

The recipe is the publisher's text-to-video-and-audio with a community turbo of the same form (Wuli's 8 steps): no
guidance, 24 frames a second, 17n + 5 frames (5n + 2 latent frames).

    h3-video.py vae [--size 768x512] [--frames 39]   the video VAE's decoder (diffusers 0.43
                                               `AutoencoderKLMiniMaxH3`, Comfy-Org's fp16 file as the app installs it,
                                               its original keys mapped by diffusers' own converter), tiled and cut in
                                               clips as published, in float32, on H3-Image's 512² trajectory's final
                                               latent panned one latent a frame: the frames in [0, 1] before the 8-bit
                                               truncation                -> goldens-h3-vae-<size>-<frames>
    h3-video.py vae-witness [--size …] [--frames …]   the same in float64  -> witness-h3-vae-f64-<size>-<frames>
    h3-video.py vae-bf16 [--size …] [--frames …] [--device mps]   the same in bfloat16, the float32-pinned modules
                                               kept so; on the GPU with `--device mps` (torch's bf16 products on the
                                               CPU ran past 34 minutes on the mini, 27/11, where float32 takes 3)
                                                                         -> witness-bf16-h3-vae-<size>-<frames>

The default case, 768 × 512 and 39 frames, is the smallest that reaches every path of the decoder: two clips (the
cross-fade of 5 frames between them), 4 × 3 tiles (both blends, h ≠ w for the orientation counter-test).

Goldens go in `<goldens>/h3/`; `--goldens DIR`, else `SILICONED_GOLDENS`, else `./goldens`. The latent is read from
`<goldens>/h3-image/goldens-h3-image-trajectory-compact-512` (`h3-image.py trajectory --size 512`): the two VAEs share
their latent space (the same 24 channels, the same `latents_mean` and `latents_std`).

Setup:  the environment of `h3-image.py` (tools/oracle/requirements-h3.txt, diffusers 0.43).
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import torch

sys.dont_write_bytecode = True      # the repository carries no caches
import common  # noqa: E402

h3_image = importlib.import_module("h3-image")     # the converter's key map and the pixels' scale, shared

PUBLISHER = "MiniMaxAI/MiniMax-H3"
COMFY = "Comfy-Org/MiniMax-H3"
VIDEO_VAE = "vae/minimax_h3_video_vae_fp16.safetensors"

torch.set_grad_enabled(False)

OUT: Path
DEVICE = torch.device("cpu")


def write(stem: str, payload: dict, extra: dict | None = None):
    common.write_golden(OUT, stem, payload, {"snapshot": common.REVISIONS[PUBLISHER], **(extra or {})})


def latent_frames(frames: int) -> int:
    """5n + 2 latent frames for 17n + 5 frames: what the pipeline's `num_frames` allows (`_encode`'s clips of 17 with
    3 latent frames dropped each)."""
    if frames < 22 or (frames - 5) % 17:
        sys.exit(f"{frames} frames: the pipeline takes 17n + 5 (22, 39, 56, …, 124 for 5 s)")
    return 5 * ((frames - 5) // 17) + 2


# ------------------------------------------------------------------ the video VAE's decoder

def load_vae(dtype: torch.dtype):
    """**The video VAE as the app installs it** (Comfy-Org's fp16 file, the original keys), each key mapped as diffusers'
    converter maps it (`h3-image.py`'s `vae_key`, 32 heads), into `AutoencoderKLMiniMaxH3` configured by the
    publisher's `vae/config.json`, every key loaded (strict), widened to `dtype`. Tiling on, as published (256 px,
    overlap at least 64, linear blend). In bfloat16, the modules `_keep_in_fp32_modules` names stay float32, as
    `from_pretrained(torch_dtype=torch.bfloat16)` keeps them."""
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
    from safetensors import safe_open
    root = common.snapshot(PUBLISHER, [], files=["vae/config.json"])
    config = {k: v for k, v in json.loads((root / "vae" / "config.json").read_text()).items() if not k.startswith("_")}
    path = common.snapshot(COMFY, [], files=[VIDEO_VAE]) / VIDEO_VAE
    heads = config["decoder_num_attention_heads"]
    state = {}
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():
            if key in ("latents_mean", "latents_std"):
                continue
            state.update(h3_image.vae_key(key, f.get_tensor(key).float(), heads))
    model = AutoencoderKLMiniMaxH3(**config)
    model.load_state_dict(state, strict=True)
    if dtype == torch.bfloat16:
        keep = model._keep_in_fp32_modules
        for name, parameter in model.named_parameters():
            parameter.data = parameter.data.to(torch.float32 if any(m in name.split(".") for m in keep) else dtype)
    else:
        model.to(dtype)
    assert model.use_tiling and model.tile_sample_min_height == 256 and model.tile_sample_min_overlap_height == 64
    return model.eval(), {"vae": {"repo": COMFY, "revision": common.REVISIONS[COMFY], "file": VIDEO_VAE},
                          "config": {"repo": PUBLISHER, "revision": common.REVISIONS[PUBLISHER], "file": "vae/config.json"},
                          "converter": {k: h3_image.DIFFUSERS_CONVERTER[k] for k in ("repo", "ref", "file", "sha256")}}


def vae_latent(size: str, frames: int) -> tuple[torch.Tensor, str]:
    """H3-Image's 512² trajectory's final latent `[24, 32, 32]`, repeated over a grid one latent wider per latent frame,
    each frame the window `[:, :h, t : t + w]`: `[24, 5n + 2, H/16, W/16]`, a pan of 16 px a latent frame over a latent
    the DiT made. Returns it and the case's name."""
    height, width, name = common.parse_size(size)
    lh, lw, count = height // 16, width // 16, latent_frames(frames)
    final = common.read_golden(OUT.parent / "h3-image", "goldens-h3-image-trajectory-compact-512",
                               "h3-image.py trajectory --size 512")["latent_final"]
    side = final.shape[1]
    wide = final.repeat(1, -(-lh // side), -(-(lw + count) // side))[:, :lh]
    latent = torch.stack([wide[:, :, t:t + lw] for t in range(count)], dim=1).contiguous()
    return latent, f"{name}-{frames}"


def decoded(model, latent: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """**The pipeline's video decoder step** (`MiniMaxH3VideoDecodeStep`, `modular_pipelines/minimax_h3/decoders.py`):
    `latent · std + mean` in float32 (float64 for the witness), `vae.decode` (its clips and tiles), then
    `· pixel_std + pixel_mean`, clamped to [0, 1]: the frames `[3, F, H, W]` before the 8-bit truncation."""
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    mean = torch.tensor(model.config.latents_mean, dtype=wide).view(1, -1, 1, 1, 1)
    std = torch.tensor(model.config.latents_std, dtype=wide).view(1, -1, 1, 1, 1)
    video = model.to(DEVICE).decode((latent[None].to(wide) * std + mean).to(dtype).to(DEVICE), return_dict=False)[0].cpu()
    pixel_mean = torch.tensor(h3_image.PIXEL_MEAN, dtype=wide).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(h3_image.PIXEL_STD, dtype=wide).view(1, -1, 1, 1, 1)
    return (video.to(wide) * pixel_std + pixel_mean).clamp(0, 1)[0]


def stage_vae(size: str, frames: int, dtype: torch.dtype):
    """The decoder on `vae_latent(size, frames)`: float32 -> goldens-h3-vae-<case> (`latent`, `video`); float64 ->
    witness-h3-vae-f64-<case>; bfloat16 -> witness-bf16-h3-vae-<case> (`video`)."""
    latent, name = vae_latent(size, frames)
    model, recipe = load_vae(dtype)
    video = decoded(model, latent, dtype)
    assert video.shape[1] == frames, f"{video.shape[1]} frames decoded for {frames}"
    print(f"  {name}: latent {list(latent.shape)}, video {list(video.shape)} mean {float(video.double().mean()):.4f}", flush=True)
    stem = {torch.float32: "goldens-h3-vae", torch.float64: "witness-h3-vae-f64",
            torch.bfloat16: "witness-bf16-h3-vae"}[dtype] + f"-{name}"
    payload = {"latent": latent, "video": video.float()} if dtype == torch.float32 else {"video": video.float()}
    write(stem, payload, {"size": size, "frames": frames, "dtype": str(dtype).removeprefix("torch."), "device": DEVICE.type, **recipe,
                          "input": "goldens-h3-image-trajectory-compact-512 latent_final, panned one latent a frame"})


def main() -> None:
    global OUT, DEVICE
    common.unbuffered()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["vae", "vae-witness", "vae-bf16"])
    p.add_argument("--size", default="768x512", help="vae, vae-witness, vae-bf16: WIDTHxHEIGHT, or one side")
    p.add_argument("--frames", type=int, default=39, help="vae, vae-witness, vae-bf16: 17n + 5")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu", help="vae-bf16: where torch computes")
    p.add_argument("--goldens", help="output folder (default: $SILICONED_GOLDENS, else ./goldens)")
    args = p.parse_args()
    DEVICE = torch.device(args.device)
    if args.device != "cpu" and args.stage != "vae-bf16":
        p.error("--device mps goes with vae-bf16: the goldens and the fp64 witness are the CPU's")
    OUT = common.goldens_directory(args.goldens) / "h3"
    OUT.mkdir(parents=True, exist_ok=True)
    {"vae": lambda: stage_vae(args.size, args.frames, torch.float32),
     "vae-witness": lambda: stage_vae(args.size, args.frames, torch.float64),
     "vae-bf16": lambda: stage_vae(args.size, args.frames, torch.bfloat16)}[args.stage]()


if __name__ == "__main__":
    main()
