#!/usr/bin/env python3
"""MiniMax-H3's goldens (the video): what `siliconed check h3 <stage>` judges the engine against.

The recipe is the publisher's text-to-video-and-audio with a community turbo of the same form (Wuli's 8 steps): no
guidance, 24 frames a second, 17n + 5 frames (5n + 2 latent frames).

    h3-video.py vae [--size 768x512] [--frames 39] [--device mps]   the video VAE's decoder (diffusers 0.43
                                               `AutoencoderKLMiniMaxH3`, Comfy-Org's fp16 file as the app installs it,
                                               its original keys mapped by diffusers' own converter), tiled and cut in
                                               clips as published, in float32, on the latent the publisher's encoder
                                               makes of a pan over H3-Image's 2048² render: the frames in [0, 1]
                                               before the 8-bit truncation  -> goldens-h3-vae-<size>-<frames>
    h3-video.py vae-witness [--size …] [--frames …]   the same in float64  -> witness-h3-vae-f64-<size>-<frames>
    h3-video.py vae-bf16 [--size …] [--frames …] [--device mps]   the same in bfloat16, the float32-pinned modules
                                               kept so; on the GPU with `--device mps` (torch's bf16 products on the
                                               CPU ran past 34 minutes on the mini, 27/11, where float32 takes 3)
                                                                         -> witness-bf16-h3-vae-<size>-<frames>
    h3-video.py audio [--frames 124]          the audio VAE's decoder (diffusers 0.43 `AutoencoderKLMiniMaxH3Audio`,
                                               Comfy-Org's fp32 file as the app installs it, its `weight_norm` folded),
                                               the pipeline's audio decode step around it, in float32, on the latent
                                               its own encoder gives a synthetic stereo clip: the two channels'
                                               waveforms in [-1, 1]          -> goldens-h3-audio-<frames>
    h3-video.py audio-witness [--frames …]    the same in float64        -> witness-h3-audio-f64-<frames>

The audio case is the render's own length, 124 frames (5 s): 207 latents a channel, 165 600 samples. No bf16 witness:
diffusers keeps the whole audio VAE in float32 under a bfloat16 pipeline (`_keep_in_fp32_modules`, "roughly 20 dB
quieter decodes" in bfloat16), so the reference the engine is held to is the float32 oracle's own distance to float64.

The default case, 768 × 512 and 39 frames, is the smallest that reaches every path of the decoder: two clips (the
cross-fade of 5 frames between them), 4 × 3 tiles (both blends, h ≠ w for the orientation counter-test).

Goldens go in `<goldens>/h3/`; `--goldens DIR`, else `SILICONED_GOLDENS`, else `./goldens`. The video case's picture is
read from `<goldens>/h3-image/goldens-h3-image-render-2048` (`h3-image.py render --size 2048`); its latent is the
publisher's encoder's, written in the golden (`latent`) and read back by the witnesses.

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
AUDIO_VAE = "vae/minimax_h3_audio_vae_fp32.safetensors"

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


def pan(size: str, frames: int) -> torch.Tensor:
    """**A pan the eye can judge**, `[1, 3, F, H, W]` in uint8 as the pipeline takes pixels: H3-Image's 2048² render
    (`goldens-h3-image-render-2048` `image`) brought to 1024² (bilinear, antialiased), a `W × H` window 64 px from its
    top, starting 64 px from its left and moving right 4 px a frame (96 px a second at 24, 152 px over 39 frames)."""
    height, width, _ = common.parse_size(size)
    image = common.read_golden(OUT.parent / "h3-image", "goldens-h3-image-render-2048", "h3-image.py render --size 2048")["image"]
    canvas = torch.nn.functional.interpolate(image[None].float(), size=(1024, 1024), mode="bilinear", antialias=True, align_corners=False)[0]
    step, top, left = 4, 64, 64
    if top + height > 1024 or left + step * (frames - 1) + width > 1024:
        sys.exit(f"{size} over {frames} frames: the window leaves the 1024² canvas")
    window = torch.stack([canvas[:, top:top + height, left + step * f:left + step * f + width] for f in range(frames)], dim=1)
    return (window.clamp(0, 1) * 255).round().to(torch.uint8)[None]


def vae_latent(size: str, frames: int) -> tuple[torch.Tensor, str]:
    """**A latent the VAE itself made of a moving picture**: `pan(size, frames)` through the publisher's full video VAE
    (`MiniMaxAI/MiniMax-H3` `vae/`, float32, the only one that carries the encoder), as the pipeline encodes a frame
    stack (`encode_vae_condition`: ImageNet-normalized pixels, clips of 17, tiled) but the posterior's mode rather than
    a seeded sample, normalized by `latents_mean` and `latents_std`: `[24, 5n + 2, H/16, W/16]` float32. Returns it and
    the case's name."""
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
    height, width, name = common.parse_size(size)
    root = common.snapshot(PUBLISHER, ["vae"])
    vae = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae", torch_dtype=torch.float32).eval().to(DEVICE)
    assert vae.use_tiling
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    pixel_mean = torch.tensor(h3_image.PIXEL_MEAN).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(h3_image.PIXEL_STD).view(1, -1, 1, 1, 1)
    pixels = (pan(size, frames).float().div(255.0) - pixel_mean) / pixel_std
    z = vae.encode(pixels.to(DEVICE), return_dict=False)[0].mode().float().cpu()
    del vae
    latent = ((z - mean) / std)[0].contiguous()
    assert latent.shape == (24, latent_frames(frames), height // 16, width // 16), f"latent {list(latent.shape)}"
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
    if dtype == torch.float32:
        latent, name = vae_latent(size, frames)
    else:
        name = f"{common.parse_size(size)[2]}-{frames}"
        latent = common.read_golden(OUT, f"goldens-h3-vae-{name}", f"h3-video.py vae --size {size} --frames {frames}")["latent"]
    model, recipe = load_vae(dtype)
    video = decoded(model, latent, dtype)
    assert video.shape[1] == frames, f"{video.shape[1]} frames decoded for {frames}"
    print(f"  {name}: latent {list(latent.shape)}, video {list(video.shape)} mean {float(video.double().mean()):.4f}", flush=True)
    stem = {torch.float32: "goldens-h3-vae", torch.float64: "witness-h3-vae-f64",
            torch.bfloat16: "witness-bf16-h3-vae"}[dtype] + f"-{name}"
    payload = {"latent": latent, "video": video.float()} if dtype == torch.float32 else {"video": video.float()}
    write(stem, payload, {"size": size, "frames": frames, "dtype": str(dtype).removeprefix("torch."), "device": DEVICE.type, **recipe,
                          "input": {"latent": "the publisher's encoder's mode of `pan`: goldens-h3-image-render-2048 image at 1024², a window moving 4 px a frame",
                                    "encoder": {"repo": PUBLISHER, "revision": common.REVISIONS[PUBLISHER], "folder": "vae"}}})


# ------------------------------------------------------------------ the audio VAE's decoder

def load_audio_vae(dtype: torch.dtype):
    """**The audio VAE as the app installs it** (Comfy-Org's fp32 file: the `weight_norm` of every convolution already
    folded into its `weight`, the original keys otherwise) into `AutoencoderKLMiniMaxH3Audio` configured by the
    publisher's `audio_vae/config.json`, its `weight_norm` removed first so that the folded weights load as they are,
    every key loaded (strict), in `dtype`. Every anti-aliasing filter of the file is one and the same 12 taps (asserted):
    the engine reads one per stage."""
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio
    from safetensors import safe_open
    root = common.snapshot(PUBLISHER, [], files=["audio_vae/config.json"])
    config = {k: v for k, v in json.loads((root / "audio_vae" / "config.json").read_text()).items() if not k.startswith("_")}
    path = common.snapshot(COMFY, [], files=[AUDIO_VAE]) / AUDIO_VAE
    with safe_open(str(path), framework="pt") as f:
        state = {key: f.get_tensor(key) for key in f.keys() if key not in ("latents_mean", "latents_std")}
        for name in ("latents_mean", "latents_std"):
            assert torch.equal(f.get_tensor(name).float(), torch.tensor(config[name]).float()), f"{name} differs from the config's"
    filters = [v for k, v in state.items() if k.endswith(".filter")]
    # 7 stages of 3 AMP blocks of 6 activations, then `activation_post`: each its upsampler's and its downsampler's.
    assert len(filters) == 2 * (7 * 3 * 6 + 1), f"{len(filters)} filters"
    assert all(torch.equal(v, filters[0]) for v in filters), "the anti-aliasing filters differ"
    model = AutoencoderKLMiniMaxH3Audio(**config)
    for module in model.modules():
        if hasattr(module, "weight_g"):
            torch.nn.utils.remove_weight_norm(module)
    model.load_state_dict(state, strict=True)
    model.to(dtype)
    return model.eval(), {"vae": {"repo": COMFY, "revision": common.REVISIONS[COMFY], "file": AUDIO_VAE},
                          "config": {"repo": PUBLISHER, "revision": common.REVISIONS[PUBLISHER], "file": "audio_vae/config.json"},
                          "filters": len(filters)}


def audio_latents(frames: int) -> int:
    """`audio_latent_num_frames`: 40 latents a second of a video at 24 frames a second, rounded."""
    return int(round(frames / 24 * 40))


def clip(samples: int, rate: int = 32_000) -> torch.Tensor:
    """**A synthetic stereo clip** `[2, 1, samples]` in float64: a melody of ten notes (five harmonics, an attack of
    10 ms and an exponential decay), drums every 250 ms (white noise of seed 0, a decay of 30 ms), the channels mixed
    apart and the melody 7 ms later on the right; peak 0.8. What the encoder makes of it is the latent decoded."""
    g = torch.Generator().manual_seed(0)
    t = torch.arange(samples, dtype=torch.float64) / rate
    notes = [220.0, 277.18, 329.63, 440.0, 329.63, 277.18, 246.94, 293.66, 369.99, 493.88]
    span = samples // len(notes)
    melody = torch.zeros(samples, dtype=torch.float64)
    for i, f in enumerate(notes):
        u = t[: samples - i * span] if i == len(notes) - 1 else t[:span]
        envelope = torch.clamp(u / 0.01, max=1) * torch.exp(-u / 0.35)
        tone = sum(torch.sin(2 * torch.pi * f * k * u) / k for k in range(1, 6))
        melody[i * span : i * span + u.numel()] = envelope * tone
    drums = torch.zeros(samples, dtype=torch.float64)
    beat = rate // 4
    noise = torch.randn(samples, generator=g, dtype=torch.float64)
    for start in range(0, samples, beat):
        u = t[: min(beat, samples - start)]
        drums[start : start + u.numel()] = noise[start : start + u.numel()] * torch.exp(-u / 0.03)
    delay = int(0.007 * rate)
    late = torch.cat([torch.zeros(delay, dtype=torch.float64), melody[:-delay]])
    stereo = torch.stack([0.6 * melody + 0.3 * drums, 0.45 * late + 0.4 * drums])
    return (0.8 * stereo / stereo.abs().max())[:, None]


def stage_audio(frames: int, dtype: torch.dtype):
    """The pipeline's audio decode step (`MiniMaxH3AudioDecodeStep`): `latent · std + mean`, `audio_vae.decode` (the two
    channels as two batch items), on the latent `[2, 32, n]` the encoder gives `clip` (its mean, normalized as the DiT
    sees it): float32 -> goldens-h3-audio-<frames> (`latent`, `audio` `[2, 800 n]`); float64 -> witness-h3-audio-f64."""
    n = audio_latents(frames)
    model, recipe = load_audio_vae(torch.float32)
    mean = torch.tensor(model.config.latents_mean, dtype=torch.float64).view(1, -1, 1)
    std = torch.tensor(model.config.latents_std, dtype=torch.float64).view(1, -1, 1)
    if dtype == torch.float32:
        z = model.encode(clip(n * model.hop_length).float()).latent_dist.mode().double()
        latent = ((z - mean) / std).float()
    else:
        latent = common.read_golden(OUT, f"goldens-h3-audio-{frames}", f"h3-video.py audio --frames {frames}")["latent"]
    model.to(dtype)
    audio = model.decode((latent.to(torch.float64) * std + mean).to(dtype), return_dict=False)[0][:, 0]
    print(f"  {frames} frames: latent {list(latent.shape)}, audio {list(audio.shape)} rms {float(audio.double().pow(2).mean().sqrt()):.4f}", flush=True)
    stem = {torch.float32: "goldens-h3-audio", torch.float64: "witness-h3-audio-f64"}[dtype] + f"-{frames}"
    payload = {"latent": latent, "audio": audio.float()} if dtype == torch.float32 else {"audio": audio.float()}
    write(stem, payload, {"frames": frames, "latents": n, "dtype": str(dtype).removeprefix("torch."), **recipe,
                          "input": "the encoder's mean of a synthetic stereo clip (`clip`), normalized"})


def main() -> None:
    global OUT, DEVICE
    common.unbuffered()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["vae", "vae-witness", "vae-bf16", "audio", "audio-witness"])
    p.add_argument("--size", default="768x512", help="vae, vae-witness, vae-bf16: WIDTHxHEIGHT, or one side")
    p.add_argument("--frames", type=int, help="17n + 5: vae, vae-witness, vae-bf16 (default 39); audio, audio-witness (124)")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu", help="vae, vae-bf16: where torch computes")
    p.add_argument("--goldens", help="output folder (default: $SILICONED_GOLDENS, else ./goldens)")
    args = p.parse_args()
    DEVICE = torch.device(args.device)
    if args.device != "cpu" and args.stage not in ("vae", "vae-bf16"):
        p.error("--device mps goes with vae and vae-bf16: MPS has no float64, the audio VAE takes seconds on the CPU")
    frames = args.frames or (124 if args.stage.startswith("audio") else 39)
    OUT = common.goldens_directory(args.goldens) / "h3"
    OUT.mkdir(parents=True, exist_ok=True)
    {"vae": lambda: stage_vae(args.size, frames, torch.float32),
     "vae-witness": lambda: stage_vae(args.size, frames, torch.float64),
     "vae-bf16": lambda: stage_vae(args.size, frames, torch.bfloat16),
     "audio": lambda: stage_audio(frames, torch.float32),
     "audio-witness": lambda: stage_audio(frames, torch.float64)}[args.stage]()


if __name__ == "__main__":
    main()
