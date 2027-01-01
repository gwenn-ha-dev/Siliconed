#!/usr/bin/env python3
"""MiniMax-H3's goldens (the video): what `silicheck h3 <stage>` judges the engine against.

The recipe is the publisher's fl2va (text and keyframes to video and audio) on the official weights in Comfy-Org's
pruned int8 file: CFG-distilled, one evaluation a step and no guidance, 24 frames a second, 17n + 5 frames (5n + 2
latent frames). The speed comes from a turbo LoRA (`TURBO`, LightX2V's 4-step v1.2 768p in drbaph's rank-64 resize),
judged on its own goldens. The DiT's goldens say `official` in their names: the 8-step turbo of Wuli the app rendered
before had its own, kept in the cold stock.

    h3-video.py vae [--size 768x512] [--frames 39] [--device mps]   the video VAE's decoder (diffusers 0.43
                                               `AutoencoderKLMiniMaxH3`, Comfy-Org's fp16 file as the app installs it,
                                               its original keys mapped by diffusers' own converter), tiled and cut in
                                               clips as published, in float32, on the latent the publisher's encoder
                                               makes of a pan over H3-Image's 2048² render: the frames in [0, 1]
                                               before the 8-bit rounding  -> goldens-h3-vae-<size>-<frames>
    h3-video.py vae-witness [--size …] [--frames …]   the same in float64  -> witness-h3-vae-f64-<size>-<frames>
    h3-video.py vae-bf16 [--size …] [--frames …] [--device mps]   the same in bfloat16, the float32-pinned modules
                                               kept so; on the GPU with `--device mps` (torch's bf16 products on the
                                               CPU ran past 34 minutes on the mini, 27/11, where float32 takes 3)
                                                                         -> witness-bf16-h3-vae-<size>-<frames>
    h3-video.py keyframe [--size 768x512]     a first frame's condition (fl2va): H3-Image's 2048² render in 8 bits put
                                               on the canvas by the pipeline's own resize (PIL's Lanczos, stretched), the
                                               video VAE's encoder on that one frame (the spatial CNN alone, tiled as
                                               published, Comfy-Org's fp16 file widened to float32), the posterior's
                                               moments, its sample at seed 42 rounded to fp16 and normalized, as
                                               `encode_vae_condition` gives it  -> goldens-h3-keyframe-<size>
    h3-video.py keyframe-witness [--size …]   the same in float64 (the moments; the sample on the same float32 draws)
                                                                         -> witness-h3-keyframe-f64-<size>
    h3-video.py keyframe-text [--size 768x512]   the keyframe's presentation to Qwen3-VL-32B as
                                               `MiniMaxH3FL2VATextEncoderStep` builds it: the publisher's processor on
                                               the canvas, `<Picture 1>: ` and the vision block then `KEYFRAME_PROMPT`;
                                               the vision tower (the file's bf16 weights in float32), then the language
                                               model on the dequantized int8 layers in float32 to layer
                                               `KEYFRAME_TEXT_LAYERS − 1`: the deepstack additions (after layers 0, 1, 2)
                                               and the three-axis RoPE are past by then  -> goldens-h3-keyframe-text-<size>
    h3-video.py keyframe-text-w8a8 [--size …]   the same in bfloat16, the int8 layers by ComfyUI's int8 product
                                                                         -> witness-w8a8-h3-keyframe-text-<size>
    h3-video.py audio [--frames 124]          the audio VAE's decoder (diffusers 0.43 `AutoencoderKLMiniMaxH3Audio`,
                                               Comfy-Org's fp32 file as the app installs it, its `weight_norm` folded),
                                               the pipeline's audio decode step around it, in float32, on the latent
                                               its own encoder gives a synthetic stereo clip: the two channels'
                                               waveforms in [-1, 1]          -> goldens-h3-audio-<frames>
    h3-video.py audio-witness [--frames …]    the same in float64        -> witness-h3-audio-f64-<frames>
    h3-video.py dit [--size 768x512] [--frames 22]   one evaluation of the official DiT (Comfy-Org's pruned int8 file),
                                               diffusers 0.43 `MiniMaxH3Transformer3DModel` in float32 on its int8 weights
                                               dequantized by comfy_kitchen, the curve form's recipe by ComfyUI's own code
                                               (rank 8), at step `DIT_STEP` of the published schedule (`PUBLISHED_POINTS`
                                               σ): the seed's video and audio noise, `[text | audio | video]` packed by the
                                               pipeline's own layout step, each stream at its own t; the boundaries and
                                               both velocities              -> goldens-h3-dit-official-<size>-<frames>
    h3-video.py dit-w8a8 [--size …] [--frames …]   the same in bfloat16, every int8 layer by ComfyUI's default int8
                                               product (`quantized.Int8Products`)   -> witness-w8a8-h3-dit-official-…
    h3-video.py dit-lora [--size …] [--frames …]   `dit` with the turbo LoRA (`TURBO`) merged into the float32 weights
                                               (`h3-image.py dit-lora`'s conversion)  -> goldens-h3-dit-lora-turbo-official-…
    h3-video.py dit-lora-w8a8 [--size …] [--frames …]   its bar: `dit-w8a8`, the LoRA beside each product in bfloat16
                                                                    -> witness-w8a8-h3-dit-lora-turbo-official-…
    h3-video.py dit-keyframe [--size 768x512] [--frames 22] [--anchors first]   the same evaluation with keyframes
                                               (fl2va), `--anchors` `first`, `last` or `first,last` (`keyframe_images`): their
                                               presentation to hidden_states[50] in float32 (each vision block tagged
                                               video), each keyframe's latent noised to t = 0.999 (their noises drawn
                                               first, in packed order), their rows first among the video's at their
                                               anchors, held at 0.999
                                                       -> goldens-h3-dit-keyframe[-<anchors>]-official-<size>-<frames>
    h3-video.py dit-keyframe-w8a8 [--size …] [--frames …] [--anchors …]   the same in W8A8 on that golden's text
                                                                         -> witness-w8a8-h3-dit-keyframe[-<anchors>]-…
    h3-video.py trajectory [--size 768x512] [--frames 22]   the first `TRAJECTORY_STEPS` steps of the published
                                               schedule of `PUBLISHED_POINTS` σ in float32 on the same weights (its σ all
                                               written), the two published schedulers' update (the `x_t` / `x0` blend) on
                                               each stream    -> goldens-h3-trajectory-official-<size>-<frames>
    h3-video.py trajectory-w8a8 [--size …] [--frames …]   each step in W8A8 from the reference's latents at that step
                                                                  -> witness-w8a8-h3-trajectory-official-…
    h3-video.py render [--size 896x512] [--frames 124]   the render with the turbo LoRA, end to end in float32 on the
                                               dequantized int8 weights, the LoRA merged: `RENDER_PROMPT` through the
                                               pipeline's tokenizer step, Qwen3-VL-32B to hidden_states[50], the LoRA's
                                               `TURBO_STEPS` steps on the published schedulers, both decoders
                                                                  -> goldens-h3-render-turbo-official-<size>-<frames>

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
import types
from pathlib import Path

import torch

sys.dont_write_bytecode = True      # the repository carries no caches
import common  # noqa: E402
import quantized  # noqa: E402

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
    `· pixel_std + pixel_mean`, clamped to [0, 1]: the frames `[3, F, H, W]` before the 8-bit rounding."""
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


# ------------------------------------------------------------------ the keyframe's condition (fl2va)

def keyframe_source():
    """**The keyframe the cases start from**: H3-Image's 2048² render (`goldens-h3-image-render-2048` `image`, in [0, 1])
    truncated to 8 bits, a PIL RGB image — any picture would do; the golden keeps its bytes."""
    from PIL import Image
    image = common.read_golden(OUT.parent / "h3-image", "goldens-h3-image-render-2048", "h3-image.py render --size 2048")["image"]
    pixels = (image.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).contiguous()
    return Image.fromarray(pixels.numpy(), "RGB")


def keyframe_canvas(size: str):
    """The source and the keyframe on the canvas `size`, as `MiniMaxH3ResizeStep` puts the first one there: the
    pipeline's `VaeImageProcessor(vae_scale_factor=16).resize` (`resize_mode="default"`: PIL's `resize((w, h), LANCZOS)`),
    stretched."""
    from diffusers.image_processor import VaeImageProcessor
    height, width, _ = common.parse_size(size)
    source = keyframe_source()
    return source, VaeImageProcessor(vae_scale_factor=16).resize(source, height=height, width=width)


def stage_keyframe(size: str, dtype: torch.dtype):
    """**A first frame's condition latent**, `encode_vae_condition` step by step on the encoder's own `_encode` (one
    frame: the spatial CNN alone, tiled): the pixels `/255` in float32, ImageNet's scale; the moments `[48, H/16, W/16]`;
    the posterior's sample under `torch.Generator().manual_seed(42)` (`keyframe_encode_seed`), rounded to fp16, then
    `(z − latents_mean) / latents_std` -> `goldens-h3-keyframe-<size>` (`source` and `keyframe` `[H, W, 3]` uint8,
    `pixels` `[3, H, W]`, `moments`, `latent` `[24, H/16, W/16]`), checked equal to `encode_vae_condition` itself. In
    float64 -> `witness-h3-keyframe-f64-<size>`: the moments, and the sample of them on the same float32 draws."""
    import numpy as np
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    height, width, name = common.parse_size(size)
    source, keyframe = keyframe_canvas(size)
    model, recipe = load_vae(dtype)
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    raw = torch.from_numpy(np.array(keyframe)).permute(2, 0, 1)[None, :, None]
    pixel_mean = torch.tensor(h3_image.PIXEL_MEAN).view(1, -1, 1, 1, 1).to(wide)
    pixel_std = torch.tensor(h3_image.PIXEL_STD).view(1, -1, 1, 1, 1).to(wide)
    pixels = (raw.to(wide).div(255.0) - pixel_mean) / pixel_std
    moments = model._encode(pixels.to(dtype))
    mean, logvar = moments.chunk(2, dim=1)
    draws = torch.randn(mean.shape, generator=torch.Generator().manual_seed(42), dtype=torch.float32)
    sample = (mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * draws.to(dtype)).to(torch.float16).to(wide)
    latents_mean = torch.tensor(model.config.latents_mean).view(1, -1, 1, 1, 1).to(wide)
    latents_std = torch.tensor(model.config.latents_std).view(1, -1, 1, 1, 1).to(wide)
    latent = ((sample - latents_mean) / latents_std)[0, :, 0]
    if dtype == torch.float32:
        published = encode_vae_condition(model, raw, h3_image.PIXEL_MEAN, h3_image.PIXEL_STD, 42)[0, :, 0]
        assert torch.equal(published, latent.float()), f"encode_vae_condition differs: {float((published - latent).abs().max())}"
    assert latent.shape == (24, height // 16, width // 16), f"latent {list(latent.shape)}"
    print(f"  {name}: moments {list(moments.shape)} rms {float(moments.double().pow(2).mean().sqrt()):.4f}, latent rms "
          f"{float(latent.double().pow(2).mean().sqrt()):.4f}", flush=True)
    payload = {"moments": moments[0, :, 0].float(), "latent": latent.float()}
    if dtype == torch.float32:
        payload = {"source": torch.from_numpy(np.array(source)), "keyframe": torch.from_numpy(np.array(keyframe)),
                   "pixels": pixels[0, :, 0].float(), **payload}
    stem = ("goldens-h3-keyframe" if dtype == torch.float32 else "witness-h3-keyframe-f64") + f"-{name}"
    write(stem, payload, {"size": size, "dtype": str(dtype).removeprefix("torch."), "seed": 42, **recipe,
                          "source": "goldens-h3-image-render-2048 image, truncated to 8 bits",
                          "canvas": "VaeImageProcessor(vae_scale_factor=16).resize: PIL LANCZOS, stretched"})


#: A first frame's prompt (the publisher's guide, FL2VA: the picture named, what moves, the sound).
KEYFRAME_PROMPT = ("integrated_multimodal_description: [Shot 1] The woman of <Picture 1> turns her head toward the sea and "
                   "smiles; the waves break behind her and the camera slowly pushes in.\n"
                   "overall_soundscape: Breaking waves, wind.\nnon_diegetic_music: None.")
#: The language model's layers the keyframe-text case runs: the deepstack additions end after layer 2.
KEYFRAME_TEXT_LAYERS = 4


#: A last frame's prompt, alone or after a first (the publisher's guide: the pictures named, what moves between them).
LAST_PROMPT = ("integrated_multimodal_description: [Shot 1] The woman turns away from the sea and walks along the shore "
               "until the scene becomes <Picture {last}>; the camera follows her.\n"
               "overall_soundscape: Breaking waves, wind, footsteps on wet sand.\nnon_diegetic_music: None.")


def keyframe_images(size: str, anchors: tuple[str, ...]) -> list:
    """**The keyframes of a case on the canvas**, in packed order, as `MiniMaxH3ResizeStep` prepares them: the first
    frame's source is the keyframe golden's (`keyframe_source`), the last frame's the same picture mirrored left to right
    (another picture, its rows distinguishable). The first given is stretched (`keyframe_canvas`'s resize); a second is
    cover-cropped by MiniMax-H3's arithmetic (`round`, centred by `(src − w) // 2`, PIL's Lanczos) — the step's own."""
    from PIL import Image, ImageOps
    from diffusers.image_processor import VaeImageProcessor
    height, width, _ = common.parse_size(size)
    source = keyframe_source()
    sources = [source if a == "first" else ImageOps.mirror(source) for a in anchors]
    out = []
    for index, keyframe in enumerate(sources):
        if index == 0:
            out.append(VaeImageProcessor(vae_scale_factor=16).resize(keyframe, height=height, width=width))
            continue
        scale = max(width / keyframe.size[0], height / keyframe.size[1])
        resized = (max(width, round(keyframe.size[0] * scale)), max(height, round(keyframe.size[1] * scale)))
        left, top = max(0, (resized[0] - width) // 2), max(0, (resized[1] - height) // 2)
        out.append(keyframe.resize(resized, Image.Resampling.LANCZOS).crop((left, top, left + width, top + height)))
    return out


def keyframe_presentation(size: str, anchors: tuple[str, ...] = ("first",)) -> types.SimpleNamespace:
    """**The keyframes' presentation** as `MiniMaxH3FL2VATextEncoderStep` builds it: the canvases (`keyframe_images`)
    through the publisher's `Qwen3VLProcessor` (`processor/`), batched; for each in order the tokens `<Picture i>: `,
    `<|vision_start|>`, the `<|image_pad|>` of its merged grid, `<|vision_end|>`; then the prompt (`KEYFRAME_PROMPT` for a
    first frame alone, `LAST_PROMPT` otherwise; no special token); the vision blocks' rows tagged video (0), the rest text
    (1); `mm_token_type_ids` by the processor."""
    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
    keyframes = keyframe_images(size, anchors)
    root = common.snapshot(PUBLISHER, ["tokenizer", "processor"], files=["text_encoder/config.json"])
    h3_image._SNAP = root
    tokenizer, processor = Qwen2TokenizerFast.from_pretrained(root / "tokenizer"), Qwen3VLProcessor.from_pretrained(root / "processor")
    vision = processor.image_processor(images=keyframes, return_tensors="pt")
    grid = vision["image_grid_thw"]
    ids, tags = [], []
    for index in range(len(keyframes)):
        pads = int(grid[index].prod()) // processor.image_processor.merge_size ** 2
        label = tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
        block = ([tokenizer.convert_tokens_to_ids("<|vision_start|>")] + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * pads
                 + [tokenizer.convert_tokens_to_ids("<|vision_end|>")])
        ids, tags = ids + label + block, tags + [1] * len(label) + [0] * len(block)
    text = KEYFRAME_PROMPT if anchors == ("first",) else LAST_PROMPT.format(last=len(anchors))
    prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids, tags = ids + prompt, tags + [1] * len(prompt)
    print(f"  {len(ids)} tokens: {len(keyframes)} pictures (grids {grid.tolist()}), prompt {len(prompt)}", flush=True)
    return types.SimpleNamespace(ids=ids, tags=tags, grid=grid, pixel_values=vision["pixel_values"], keyframes=keyframes, prompt=text,
                                 mm=torch.tensor(processor.create_mm_token_type_ids([ids]), dtype=torch.long))


def stage_keyframe_text(size: str, dtype: torch.dtype):
    """**The keyframe's presentation to the encoder** (`keyframe_presentation`), the tower alone (its outputs `merged`
    and `deepstack<j>`), then the language model to layer `KEYFRAME_TEXT_LAYERS − 1`. float32: the tower's bf16 weights
    widened, the int8 layers dequantized -> goldens-h3-keyframe-text-<size> (`ids`, `tags`, `pixel_values`,
    `image_grid_thw`, the outputs); bfloat16 with ComfyUI's int8 products -> witness-w8a8-…"""
    p = keyframe_presentation(size)
    model, published = h3_image.vision_encoder(dtype)
    products = quantized.Int8Products(model, published) if dtype == torch.bfloat16 else None
    payload = h3_image.vision_encode(model, p, dtype, tuple(range(KEYFRAME_TEXT_LAYERS)))
    for k, v in payload.items():
        print(f"  {k}: {list(v.shape)} rms {float(v.double().pow(2).mean().sqrt()):.4f}", flush=True)
    manifest = {"size": size, "prompt": KEYFRAME_PROMPT, "layers": KEYFRAME_TEXT_LAYERS, "weights": published.describe(),
                "vision": "the file's `visual.` tensors, bfloat16 as published"}
    if dtype == torch.float32:
        payload = {"ids": torch.tensor(p.ids, dtype=torch.int32), "tags": torch.tensor(p.tags, dtype=torch.int32),
                   "pixel_values": p.pixel_values.float(), "image_grid_thw": p.grid[0].to(torch.int32), **payload}
        write(f"goldens-h3-keyframe-text-{common.parse_size(size)[2]}", payload, {**manifest, "dtype": "float32"})
    else:
        write(f"witness-w8a8-h3-keyframe-text-{common.parse_size(size)[2]}", payload, {**manifest, "dtype": "bfloat16", **products.describe()})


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


# ------------------------------------------------------------------ the DiT

SEED = 42
BLOCKS = (0, 1, 25, 49)          # the blocks whose output is recorded
#: The published schedule's σ (`num_inference_steps` = 50 by default in the modular pipeline: 50 σ, the terminal 0
#: included, 49 evaluations).
PUBLISHED_POINTS = 50
#: The step `dit` evaluates on it: past step 0 (where both streams sit at t = 0, one point of the curve), the video at
#: t = 0.0054 and the audio at 0.0213, two points apart — each stream's own time is judged.
DIT_STEP = 3
#: The steps `trajectory` runs of the published schedule: users render H3 by a turbo LoRA, never the 49 steps.
TRAJECTORY_STEPS = 8
#: The turbo LoRA judged (LightX2V's `minimax_h3_fl2v_turbo_4step_v1.2_768p` in drbaph's rank-64 resize, the source's
#: alpha / rank baked into `lora_B`: strength 1 is the source's scale), and its steps: four evaluations, the published
#: schedulers' grid of `TURBO_STEPS + 1` σ (shifts 12 and 3) — the grid the publisher of the LoRA writes for NFE = 4
#: (github.com/ModelTC/Minimax-H3-Turbo, « Note on shift », at 02e26d59).
TURBO = dict(repo="drbaph/MiniMax-H3-Turbo-Lora-ComfyUI", revision="bb2bc497cbaca89dadd0bcf1856eed4f8275be20",
             file="minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_resized_avg_rank_64_bf16.safetensors",
             sha256="cb56009d143305987c3db6cc089b468efa84382fd68e9d4d0ba2d3b193a8889e")
TURBO_STEPS = 4
#: `keyframe_noise_aug`: the t a keyframe is noised to and held at.
KEYFRAME_NOISE_AUG = 0.999
MODALITIES = ("visual", "text", "audio")
GAINS = [f"{g}_{m}" for g in ("s1", "t1", "g1", "s2", "t2", "g2") for m in MODALITIES]


def dit_file():
    """The official DiT as the app installs it (`quantized.SOURCES`), its sha256 checked, opened lazily."""
    from safetensors import safe_open
    source = quantized.SOURCES["h3"]["int8"]
    return safe_open(str(quantized.pinned(source)), framework="pt"), source


def load_dit(dtype: torch.dtype, lora: dict | None = None):
    """`MiniMaxH3Transformer3DModel` on `meta`, configured by the publisher's `transformer/config.json`, from the
    int8 stack's file (`quantized.Int8File`: the int8 codes dequantized by comfy_kitchen in float32, rounded once to `dtype`;
    the blocks streamed), the curve form's recipe set in by ComfyUI's code as for H3-Image (`h3-image.py`'s `CurveTime`,
    `CurveModulation`, `curve_norm_out`): the time as `_time_embedding`, each `adaln_proj` and the final layer's as
    `AdalnProj` in float32. The patch projections and the two heads stay float32 (`_keep_in_fp32_modules`)."""
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed, MiniMaxH3Transformer3DModel as Model
    AdalnProj, time_embedding, digest = h3_image.comfy_curves()
    root = common.snapshot(PUBLISHER, [], files=["transformer/config.json"])
    config = {k: v for k, v in json.loads((root / "transformer" / "config.json").read_text()).items() if not k.startswith("_")}
    with torch.device("meta"):
        model = Model(**config)
    model.eval()
    # `inv_freq` is no tensor of the file (diffusers recomputes it from the config): made here, off `meta`.
    model.rope = MiniMaxH3RotaryPosEmbed(model.config.rope_freq_dim, model.config.rope_theta)
    f, source = dit_file()
    published = quantized.Int8File("h3", "int8")
    if lora:
        published = h3_image.LoraMerged(published, lora)
    curve_keys = ("time_proj.", "time_embedder.", "norm_out.linear.")
    wanted = {k for k in model.state_dict() if not k.startswith(curve_keys) and ".adaln_proj." not in k}
    if set(published.keys) != wanted:
        missing, extra = sorted(wanted - set(published.keys)), sorted(set(published.keys) - wanted)
        raise SystemExit(f"keys: {len(missing)} missing {missing[:4]}, {len(extra)} extra {extra[:4]}")
    f32 = ("proj_in.", "audio_proj_in.", "proj_out.", "audio_proj_out.")
    model.load_state_dict({k: published.tensor(k, torch.float32 if k.startswith(f32) else dtype)
                           for k in published.keys if not k.startswith("transformer_blocks.")}, strict=False, assign=True)
    table = f.get_tensor("adaln_t_table")
    rank, width = table.shape[1], model.config.hidden_size

    def projection(prefix, expand, modalities):
        p = AdalnProj(rank, width, expand, modalities, apply_silu=False, dtype=torch.float32, device="cpu", operations=torch.nn)
        p.linear.load_state_dict({"weight": f.get_tensor(prefix + "weight").float(), "bias": f.get_tensor(prefix + "bias").float()})
        return p.eval()
    model.time_proj, model.time_embedder = h3_image.CurveTime(time_embedding, table), h3_image.CurveIdentity()
    for i, block in enumerate(model.transformer_blocks):
        block.adaln_proj = h3_image.CurveModulation(projection(f"blocks.{i}.adaln_proj.linear.", 6, 3), dtype)
        h3_image.StreamedBlock(block, f"transformer_blocks.{i}.", published, dtype)
    final = projection("final_layer.adaln_proj.linear.", 2, 1)
    model.norm_out.forward = types.MethodType(h3_image.curve_norm_out(final), model.norm_out)
    model.published = published
    model.recipe = {"comfyui": {**h3_image.COMFY_H3, "sha256": digest}, "rank": rank,
                    "weights": {k: source[k] for k in ("repo", "revision", "file", "sha256")},
                    "config": {"repo": PUBLISHER, "revision": common.REVISIONS[PUBLISHER], "file": "transformer/config.json"}}
    return model


def schedules(points: int = PUBLISHED_POINTS):
    """The two published schedulers as `MiniMaxH3SetTimestepsStep` drives them: `MiniMaxH3Scheduler` of shift 12 (the
    video's) and 3 (the audio's), `set_timesteps(points)`: `points` σ, the terminal 0 included, `points − 1`
    evaluations."""
    from diffusers import MiniMaxH3Scheduler
    out = []
    for folder in ("scheduler", "audio_scheduler"):
        root = common.snapshot(PUBLISHER, [], files=[f"{folder}/scheduler_config.json"])
        s = MiniMaxH3Scheduler.from_config(json.loads((root / folder / "scheduler_config.json").read_text()))
        s.set_timesteps(points)
        out.append(s)
    return out


def turbo_lora() -> tuple[dict, dict]:
    """The turbo LoRA (`TURBO`, pinned, its sha256 checked) as diffusers loads it (`h3-image.py`'s `read_lora`) and its
    manifest."""
    path = quantized.pinned(TURBO)
    pairs = h3_image.read_lora(path)
    print(f"  {path.name}: {len(pairs)} map modules, ranks {min(a.shape[0] for a, _ in pairs.values())}"
          f"–{max(a.shape[0] for a, _ in pairs.values())}", flush=True)
    return pairs, {"lora": dict(TURBO), "lora_modules": len(pairs), "lora_weight": 1.0,
                   "lora_converter": "diffusers 0.43 _convert_non_diffusers_minimax_h3_lora_to_diffusers"}


def dit_inputs(size: str, frames: int, text: torch.Tensor | None = None, tags: torch.Tensor | None = None,
               conditions: list[torch.Tensor] = (), anchors: tuple[str, ...] = ()) -> types.SimpleNamespace:
    """What every evaluation of a case reads, as the modular pipeline builds it (t2va, no keyframe): H3-Image's text
    golden (the same encoder and prompt: `goldens-h3-image-text-compact` `hidden`), the seed's noise drawn in the
    pipeline's order — the video's `randn(1, 24, F, H/16, W/16)`, then the audio's in row layout `randn(2A, 32)` —, the
    `[text | audio | video]` layout of `MiniMaxH3PrepareLayoutStep.build_packed_sequence`. `text`: another prompt's
    hidden_states[50] (the render's), `tags` its rows' (1 text, 0 a vision block's).

    `conditions` (fl2va, `MiniMaxH3FL2VACoreDenoiseStep`): each keyframe's latent `[24, h, w]` in packed order, `anchors`
    theirs — one noise a keyframe drawn first, in that order, before the video's, each latent noised to
    `keyframe_noise_aug` by `scale_noise` (the level a float32 tensor) and patched on its own, their rows first among the
    video's: the layout `[text | conditions | audio | video]`."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep, patchify_video_latents
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
    from diffusers.utils.torch_utils import randn_tensor
    height, width, name = common.parse_size(size)
    lt, lh, lw, audio = latent_frames(frames), height // 16, width // 16, audio_latent_num_frames(frames)
    if text is None:
        text = common.read_golden(OUT.parent / "h3-image", "goldens-h3-image-text-compact", "h3-image.py text --stack int8")["hidden"]
    generator = torch.Generator("cpu").manual_seed(SEED)
    assert len(conditions) == len(anchors), (len(conditions), anchors)
    noised, packed = [], [torch.zeros(0, 96)]
    for condition in conditions:
        clean = condition[None, :, None].float()
        draw = randn_tensor(clean.shape, generator=generator, dtype=torch.float32)
        noised.append(schedules()[0].scale_noise(clean, torch.tensor(KEYFRAME_NOISE_AUG), draw))
        packed.append(patchify_video_latents(noised[-1], (1, 2, 2)))
    condition_rows = torch.cat(packed)
    noise = randn_tensor((1, 24, lt, lh, lw), generator=generator, dtype=torch.float32)
    audio_rows = randn_tensor((2 * audio, 32), generator=generator, dtype=torch.float32)
    text_tags = torch.ones(text.shape[0], dtype=torch.long) if tags is None else tags.to(torch.long)
    positions, tags, video_indices, audio_indices, text_indices, held, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_tags, lt, lh, lw, audio, (1, 2, 2), 2, 2, 0, tuple(anchors))
    assert held == condition_rows.shape[0], (held, condition_rows.shape)
    rows = torch.cat([condition_rows, patchify_video_latents(noise, (1, 2, 2))])
    return types.SimpleNamespace(text=text, noise=noise, rows=rows, audio=audio_rows, held=held,
                                 noised=torch.cat(noised) if noised else None, anchors=tuple(anchors),
                                 lt=lt, lh=lh, lw=lw, audio_latents=audio, name=f"{name}-{frames}", positions=positions, tags=tags,
                                 video_indices=video_indices, audio_indices=audio_indices, text_indices=text_indices)


def evaluate_dit(model, i: types.SimpleNamespace, dtype: torch.dtype) -> tuple[dict, dict]:
    """**One evaluation at step `DIT_STEP`** of the case `i` (`dit_inputs`), as the denoise loop calls the transformer:
    the row timestep plan of `MiniMaxH3SetTimestepsStep.build_row_timesteps` (the video's and the text's rows at the
    video scheduler's t, the audio's at the audio scheduler's, a first frame's at `max(t, keyframe_noise_aug)`). Returns
    the payload (inputs, `model_out` `[24, F, h, w]` of the generated frames, `audio_out` `[2A, 32]`, the boundaries)
    and its manifest."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep  # noqa: F401
    video, audio_s = schedules()
    t_v, t_a = float(video.timesteps[DIT_STEP]), float(audio_s.timesteps[DIT_STEP])
    assert t_v != t_a, (t_v, t_a)
    unique, indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
        i.video_indices, i.audio_indices, i.held, 0, i.text.shape[0], t_v, t_a, max(t_v, KEYFRAME_NOISE_AUG), 1.0)
    assert len(unique) == 2 + (i.held > 0), unique
    taps = {}

    def keep(name):
        def hook(_m, _i, o):
            taps[name] = o[0].float().clone()
        return hook
    model.proj_in.register_forward_hook(keep("video_in_out"))
    model.audio_proj_in.register_forward_hook(keep("audio_in_out"))
    model.token_refiner.register_forward_hook(keep("text_in"))
    model.transformer_blocks[0].attn.register_forward_hook(keep("block0_attn_out"))
    model.transformer_blocks[0].ff.register_forward_hook(keep("block0_ff_out"))
    for b in BLOCKS:
        model.transformer_blocks[b].register_forward_hook(keep(f"block{b}_out"))
    v, a = model(hidden_states=i.rows[None].to(dtype), audio_hidden_states=i.audio[None].to(dtype),
                 encoder_hidden_states=i.text[None].to(dtype), timestep=unique, timestep_indices=indices, token_tags=i.tags,
                 position_ids=i.positions, video_indices=i.video_indices, audio_indices=i.audio_indices,
                 text_indices=i.text_indices, return_dict=False)
    # The generated rows' velocity alone: the scheduler never reads a condition row's.
    velocity = v[0, i.held:].float().reshape(i.lt, i.lh // 2, i.lw // 2, 24, 2, 2).permute(3, 0, 1, 4, 2, 5).reshape(24, i.lt, i.lh, i.lw)
    # Block 49's modulation, each modality's at its rows' t, in the engine's order (`MiniMaxH3Block.Streams.gains`): the
    # table's modality at the t of a row of each kind (the generated video's, the text's first, the audio's, the
    # condition's).
    t_emb = model.time_proj(unique)
    parts = model.transformer_blocks[49].adaln_proj.projection(t_emb)     # six [t · 3, d]: row t · 3 + modality
    kinds = [(0, i.video_indices[i.held]), (1, i.text_indices[0]), (2, i.audio_indices[0])] + ([(0, i.video_indices[0])] if i.held else [])
    row_of = [int(indices[int(r)]) * 3 + m for m, r in kinds]
    order = {"s1": (1, True), "t1": (0, False), "g1": (2, False), "s2": (4, True), "t2": (3, False), "g2": (5, False)}
    modulation = torch.stack([parts[order[g][0]][r] + (1.0 if order[g][1] else 0.0) for g in order for r in row_of])
    payload = {"latent_in": i.noise[0].clone(), "audio_in": i.audio.clone(), "model_out": velocity, "audio_out": a[0].float(),
               "block49_modulation": modulation.float(), **taps}
    if i.held:
        payload["condition_in"] = i.noised.clone()      # [K, 24, 1, h, w], packed order
    for k, x in payload.items():
        print(f"  {k}: {list(x.shape)} rms {float(x.double().pow(2).mean().sqrt()):.4f}")
    modalities = MODALITIES + (("condition",) if i.held else ())
    gains = [f"{g}_{m}" for g in ("s1", "t1", "g1", "s2", "t2", "g2") for m in modalities]
    return payload, {"step": DIT_STEP, "points": PUBLISHED_POINTS, "t_video": t_v, "t_audio": t_a, "seed": SEED, "condition_rows": i.held, "anchors": list(i.anchors),
                     "text_rows": int(i.text.shape[0]), "audio_latents": i.audio_latents, "gains": gains,
                     "input": "h3-image/goldens-h3-image-text-compact hidden", **model.recipe, "dequantized": model.published.describe()}


def stage_dit(size: str, frames: int):
    """The official DiT's reference: diffusers in float32 on the dequantized int8 weights -> goldens-h3-dit-official-<case>."""
    model = load_dit(torch.float32)
    payload, manifest = evaluate_dit(model, dit_inputs(size, frames), torch.float32)
    write(f"goldens-h3-dit-official-{common.parse_size(size)[2]}-{frames}", payload, {**manifest, "size": size, "frames": frames, "dtype": "float32"})


def stage_dit_w8a8(size: str, frames: int):
    """The official DiT's bar: the same in bfloat16, every int8 layer computed by ComfyUI's default int8 product
    (`quantized.Int8Products`), the curve form's rows rounded to bf16 as ComfyUI rounds them -> witness-w8a8-…"""
    model = load_dit(torch.bfloat16)
    products = quantized.Int8Products(model, model.published)
    payload, manifest = evaluate_dit(model, dit_inputs(size, frames), torch.bfloat16)
    assert products.calls == len(products.layers), (products.calls, len(products.layers))
    write(f"witness-w8a8-h3-dit-official-{common.parse_size(size)[2]}-{frames}",
          {k: v for k, v in payload.items() if k not in ("latent_in", "audio_in")},
          {**manifest, "size": size, "frames": frames, "dtype": "bfloat16", "products": "ComfyUI int8_linear (W8A8)"})


def stage_dit_lora(size: str, frames: int):
    """`dit` with the turbo LoRA (`TURBO`) merged into the float32 dequantized weights, strength 1 (`h3-image.py`'s
    `read_lora` and `LoraMerged`), on the `dit` golden's own inputs; what the LoRA moves against the DiT alone said ->
    goldens-h3-dit-lora-turbo-official-<case>."""
    pairs, lora = turbo_lora()
    model = load_dit(torch.float32, lora=pairs)
    payload, manifest = evaluate_dit(model, dit_inputs(size, frames), torch.float32)
    assert model.published.merged == set(model.published.factors), "LoRA modules never read"
    case = f"{common.parse_size(size)[2]}-{frames}"
    base = common.read_golden(OUT, f"goldens-h3-dit-official-{case}", f"h3-video.py dit --size {size} --frames {frames}")
    moved = {}
    for key in ("text_in", "block0_out", "block49_out", "model_out", "audio_out"):
        x, y = payload[key].double(), base[key].double()
        moved[key] = float((x - y).norm() / y.norm())
        print(f"  the LoRA moves {key}: |d|/|alone| = {moved[key]:.3e}")
    write(f"goldens-h3-dit-lora-turbo-official-{case}", payload,
          {**manifest, "size": size, "frames": frames, "dtype": "float32", **lora, "lora_vs_alone": moved})


def stage_dit_lora_w8a8(size: str, frames: int):
    """The bar of `dit-lora`: `dit-w8a8` with the turbo LoRA beside each product it adapts, in bfloat16 as PEFT adds it,
    the int8 codes untouched (`h3-image.py`'s `LoraBeside`) -> witness-w8a8-h3-dit-lora-turbo-official-<case>."""
    pairs, lora = turbo_lora()
    model = load_dit(torch.bfloat16)
    products = quantized.Int8Products(model, model.published)
    adapted = 0
    for name, m in model.named_modules():
        if name in pairs:
            assert isinstance(m, torch.nn.Linear), name
            m.forward = h3_image.LoraBeside(m.forward, *pairs[name])
            adapted += 1
    assert adapted == len(pairs), f"{len(pairs) - adapted} LoRA modules without a linear"
    payload, manifest = evaluate_dit(model, dit_inputs(size, frames), torch.bfloat16)
    assert products.calls == len(products.layers), (products.calls, len(products.layers))
    write(f"witness-w8a8-h3-dit-lora-turbo-official-{common.parse_size(size)[2]}-{frames}",
          {k: v for k, v in payload.items() if k not in ("latent_in", "audio_in")},
          {**manifest, "size": size, "frames": frames, "dtype": "bfloat16", "products": "ComfyUI int8_linear (W8A8)", **lora,
           "lora_beside": "each product in bfloat16 (PEFT's), the codes untouched"})


def keyframe_kind(anchors: tuple[str, ...]) -> str:
    """The goldens' name of a case with keyframes: the first frame's alone is the first case's, unsuffixed."""
    return "dit-keyframe" if anchors == ("first",) else "dit-keyframe-" + "-".join(anchors)


def keyframe_latents(p: types.SimpleNamespace) -> torch.Tensor:
    """**Each keyframe's condition latent** `[K, 24, h, w]`: `encode_vae_condition` itself on each canvas (a generator of
    seed 42 each, `keyframe_encode_seed`), the video VAE in float32 as `stage_keyframe` runs it."""
    import numpy as np
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    model, _ = load_vae(torch.float32)
    out = [encode_vae_condition(model, torch.from_numpy(np.array(k)).permute(2, 0, 1)[None, :, None], h3_image.PIXEL_MEAN,
                                h3_image.PIXEL_STD, 42)[0, :, 0] for k in p.keyframes]
    return torch.stack(out).float()


def stage_dit_keyframe(size: str, frames: int, anchors: tuple[str, ...]):
    """**The same evaluation with keyframes** (fl2va): their presentation (`keyframe_presentation`) to hidden_states[50]
    in float32 on the dequantized layers, each vision block's rows tagged video; each keyframe's latent as its condition
    (`dit_inputs`: the first case's the keyframe golden's, the others' `keyframe_latents`), then diffusers in float32 ->
    goldens-h3-<kind>-official-<case>: the evaluation's (`condition_in` the noised conditions `[K, 24, 1, h, w]`,
    `model_out` the generated frames'), `hidden` and `tags`; `condition_clean` `[K, 24, h, w]` but in the first case."""
    import gc
    name = common.parse_size(size)[2]
    p = keyframe_presentation(size, anchors)
    if anchors == ("first",):
        clean = common.read_golden(OUT, f"goldens-h3-keyframe-{name}", f"h3-video.py keyframe --size {size}")["latent"][None]
    else:
        clean = keyframe_latents(p)
        gc.collect()
    encoder, _ = h3_image.vision_encoder(torch.float32)
    text = h3_image.vision_encode(encoder, p, torch.float32, (h3_image.TEXT_LAYER - 1,))[f"layer{h3_image.TEXT_LAYER - 1}_out"]
    del encoder
    gc.collect()
    tags = torch.tensor(p.tags)
    model = load_dit(torch.float32)
    payload, manifest = evaluate_dit(model, dit_inputs(size, frames, text=text, tags=tags, conditions=list(clean), anchors=anchors), torch.float32)
    extra = {} if anchors == ("first",) else {"condition_clean": clean}
    write(f"goldens-h3-{keyframe_kind(anchors)}-official-{name}-{frames}",
          {**payload, "hidden": text, "tags": tags.to(torch.int32), **extra},
          {**manifest, "size": size, "frames": frames, "dtype": "float32", "prompt": p.prompt,
           "keyframes": "goldens-h3-image-render-2048 image in 8 bits; a last frame's mirrored left to right",
           "input": "the keyframes' presentation to hidden_states[50]; the conditions "
                    + (f"goldens-h3-keyframe-{name} latent" if anchors == ("first",) else "encode_vae_condition on each canvas")})


def stage_dit_keyframe_w8a8(size: str, frames: int, anchors: tuple[str, ...]):
    """The official DiT's bar for `dit-keyframe`: the f32 golden's text, tags and conditions, the same evaluation in
    bfloat16 with ComfyUI's int8 products -> witness-w8a8-h3-<kind>-official-<case>."""
    name, kind = f"{common.parse_size(size)[2]}-{frames}", keyframe_kind(anchors)
    flag = "" if anchors == ("first",) else " --anchors " + ",".join(anchors)
    reference = common.read_golden(OUT, f"goldens-h3-{kind}-official-{name}", f"h3-video.py dit-keyframe --size {size} --frames {frames}{flag}")
    if anchors == ("first",):
        clean = common.read_golden(OUT, f"goldens-h3-keyframe-{common.parse_size(size)[2]}", f"h3-video.py keyframe --size {size}")["latent"][None]
    else:
        clean = reference["condition_clean"]
    model = load_dit(torch.bfloat16)
    products = quantized.Int8Products(model, model.published)
    i = dit_inputs(size, frames, text=reference["hidden"], tags=reference["tags"], conditions=list(clean), anchors=anchors)
    payload, manifest = evaluate_dit(model, i, torch.bfloat16)
    assert products.calls == len(products.layers), (products.calls, len(products.layers))
    write(f"witness-w8a8-h3-{kind}-official-{name}",
          {k: v for k, v in payload.items() if k not in ("latent_in", "audio_in", "condition_in")},
          {**manifest, "size": size, "frames": frames, "dtype": "bfloat16", "products": "ComfyUI int8_linear (W8A8)"})


# ------------------------------------------------------------------ the steps

def velocities(model, i: types.SimpleNamespace, video: torch.Tensor, audio: torch.Tensor, step: int, dtype: torch.dtype,
               points: int = PUBLISHED_POINTS):
    """**Step `step`'s two velocities** as the denoise loop asks them (`MiniMaxH3LoopDenoiser`) on the schedule of
    `points` σ: the video latent `[24, F, h, w]` patched into rows, the audio's rows `[2A, 32]`, the row timestep plan
    of `build_row_timesteps` (the video's and the text's rows at the video scheduler's t, the audio's at the audio
    scheduler's). Returns the video's velocity planar `[24, F, h, w]` and the audio's rows, float32."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep, patchify_video_latents
    video_s, audio_s = schedules(points)
    t_v, t_a = float(video_s.timesteps[step]), float(audio_s.timesteps[step])
    unique, indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
        i.video_indices, i.audio_indices, 0, 0, i.text.shape[0], t_v, t_a, max(t_v, KEYFRAME_NOISE_AUG), 1.0)
    rows = patchify_video_latents(video[None], (1, 2, 2))
    v, a = model(hidden_states=rows[None].to(dtype), audio_hidden_states=audio[None].to(dtype),
                 encoder_hidden_states=i.text[None].to(dtype), timestep=unique, timestep_indices=indices, token_tags=i.tags,
                 position_ids=i.positions, video_indices=i.video_indices, audio_indices=i.audio_indices,
                 text_indices=i.text_indices, return_dict=False)
    planar = v[0].float().reshape(i.lt, i.lh // 2, i.lw // 2, 24, 2, 2).permute(3, 0, 1, 4, 2, 5).reshape(24, i.lt, i.lh, i.lw)
    return planar, a[0].float()


def run_steps(model, i: types.SimpleNamespace, points: int, count: int) -> dict:
    """**The seed's noise through the first `count` steps of the schedule of `points` σ**, each stream by its own
    scheduler's `step` (`MiniMaxH3LoopSchedulerStep`: `x0 = x_t + (1 − t) · v` with the t the DiT read, then
    `x' = r · x_t + (1 − r) · x0`, r = σ next / σ, in float32). The update is element by element: on the planar latent
    it is the pipeline's on its rows. `sigmas` and `audio_sigmas` are the whole schedule's."""
    video_s, audio_s = schedules(points)
    assert count <= len(video_s.timesteps), (count, len(video_s.timesteps))
    video, audio = i.noise[0].clone(), i.audio.clone()
    payload = {"latent_init": video.clone(), "audio_init": audio.clone(),
               "sigmas": video_s.sigmas.float().clone(), "audio_sigmas": audio_s.sigmas.float().clone()}
    for step in range(count):
        t_v, t_a = video_s.timesteps[step], audio_s.timesteps[step]
        v, a = velocities(model, i, video, audio, step, torch.float32, points)
        video = video_s.step(v, t_v, video, return_dict=False)[0]
        audio = audio_s.step(a, t_a, audio, return_dict=False)[0]
        payload.update({f"velocity_{step}": v.clone(), f"audio_velocity_{step}": a.clone(),
                        f"latent_{step + 1}": video.clone(), f"audio_{step + 1}": audio.clone()})
        print(f"  step {step}: sigma {float(video_s.sigmas[step]):.6f} / {float(audio_s.sigmas[step]):.6f}, velocity rms "
              f"{float(v.pow(2).mean().sqrt()):.4f} / {float(a.pow(2).mean().sqrt()):.4f}", flush=True)
    payload["latent_final"], payload["audio_final"] = video.clone(), audio.clone()
    return payload


def stage_trajectory(size: str, frames: int):
    """**The first `TRAJECTORY_STEPS` steps of the published schedule in float32** on the dequantized int8 weights, as
    the modular pipeline runs them -> `goldens-h3-trajectory-official-<case>`: `latent_init` and `audio_init`, the
    schedule's `PUBLISHED_POINTS` σ of each stream (`sigmas`, `audio_sigmas`), `velocity_<i>` and `audio_velocity_<i>`,
    `latent_<i+1>` and `audio_<i+1>`, `latent_final` and `audio_final` (after the last step run): the video planar
    `[24, F, h, w]`, the audio in rows `[2A, 32]`."""
    model = load_dit(torch.float32)
    i = dit_inputs(size, frames)
    payload = run_steps(model, i, PUBLISHED_POINTS, TRAJECTORY_STEPS)
    assert payload["sigmas"].numel() == PUBLISHED_POINTS == payload["audio_sigmas"].numel()
    write(f"goldens-h3-trajectory-official-{i.name}", payload,
          {"size": size, "frames": frames, "seed": SEED, "points": PUBLISHED_POINTS, "steps": TRAJECTORY_STEPS,
           "dtype": "float32", **model.recipe, "dequantized": model.published.describe(),
           "input": "h3-image/goldens-h3-image-text-compact hidden"})


def stage_trajectory_w8a8(size: str, frames: int):
    """**Each step in W8A8 from the reference's own latents at that step** (the official DiT's bar, as `dit-w8a8`) ->
    `witness-w8a8-h3-trajectory-official-<case>`: `velocity_<i>`, `audio_velocity_<i>`."""
    i = dit_inputs(size, frames)
    reference = common.read_golden(OUT, f"goldens-h3-trajectory-official-{i.name}", f"h3-video.py trajectory --size {size} --frames {frames}")
    model = load_dit(torch.bfloat16)
    products = quantized.Int8Products(model, model.published)
    out = {}
    for step in range(TRAJECTORY_STEPS):
        video = reference["latent_init" if step == 0 else f"latent_{step}"]
        audio = reference["audio_init" if step == 0 else f"audio_{step}"]
        out[f"velocity_{step}"], out[f"audio_velocity_{step}"] = velocities(model, i, video, audio, step, torch.bfloat16)
        for name, planes in ((f"velocity_{step}", 24), (f"audio_velocity_{step}", 2)):
            got, exact = out[name].reshape(planes, -1).double(), reference[name].reshape(planes, -1).double()
            errors = (got - exact).norm(dim=1) / exact.norm(dim=1)
            print(f"  {name}: W8A8 vs float32 - worst plane {float(errors.max()):.3e}, median {float(errors.median()):.3e}", flush=True)
    write(f"witness-w8a8-h3-trajectory-official-{i.name}", out,
          {"size": size, "frames": frames, "dtype": "bfloat16", "points": PUBLISHED_POINTS, "steps": TRAJECTORY_STEPS,
           "int8": products.describe(), "inputs": f"goldens-h3-trajectory-official-{i.name}"})


# ------------------------------------------------------------------ the render

#: The render's prompt, written by the publisher's guide (`docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md`, T2VA: three
#: fields, one shot, the camera's motion, the soundscape): a subject that moves, a camera that tracks, sound to hear.
RENDER_PROMPT = (
    "integrated_multimodal_description: [Shot 1] A handheld cinematic medium shot on a wild Atlantic beach at golden hour. "
    "A young woman in her late twenties with long auburn hair blown by the wind and light freckles, wearing a black "
    "wetsuit, walks from left to right along the wet sand, a white surfboard under her right arm. The camera tracks "
    "slowly alongside her at walking speed with a gentle sway. Behind her, rolling waves break into white foam, dark "
    "granite rocks covered in seaweed close the beach, and the low sun on the horizon casts a warm orange light across "
    "the water and a rim light on her hair. Halfway through, she turns her head toward the sea and smiles.\n"
    "overall_soundscape: The steady roar of breaking waves, the hiss of foam on the sand, wind gusting past the "
    "microphone, her bare feet on wet sand, a few distant gulls.\n"
    "non_diegetic_music: None.")


def stage_render(size: str, frames: int):
    """**The render with the turbo LoRA, end to end in float32 on the dequantized int8 weights**, the LoRA merged
    (`TURBO`, strength 1): `RENDER_PROMPT` through the t2va tokenizer step (`MiniMaxH3TextEncoderStep`: the prompt
    verbatim, no special token, no cut), Qwen3-VL-32B to hidden_states[50] (H3-Image's encoder: the same file), the
    LoRA's `TURBO_STEPS` steps on the published schedulers (`TURBO_STEPS + 1` σ) at that size and length, the video
    decoder tiled and cut in clips as published, the audio decoder -> goldens-h3-render-turbo-official-<case>: `ids`,
    both `sigmas`, `latent_final` and `audio_final`, `video` `[3, F, H, W]` in [0, 1] before the 8-bit rounding, `audio`
    `[2, samples]`."""
    import gc
    from transformers import Qwen2TokenizerFast
    root = common.snapshot(PUBLISHER, ["tokenizer"], files=["text_encoder/config.json"])
    # H3-Image's encoder helpers read its own snapshot's config: the same Qwen3-VL-32B, here from the video's repository.
    h3_image._SNAP = root
    ids = Qwen2TokenizerFast.from_pretrained(root / "tokenizer")(RENDER_PROMPT, add_special_tokens=False)["input_ids"]
    print(f"  prompt: {len(ids)} tokens", flush=True)
    encoder, text_published = h3_image.load_text_encoder(torch.float32)
    text = h3_image.encode(encoder, ids)["hidden"]
    del encoder
    gc.collect()
    pairs, lora = turbo_lora()
    model = load_dit(torch.float32, lora=pairs)
    i = dit_inputs(size, frames, text)
    steps = run_steps(model, i, TURBO_STEPS + 1, TURBO_STEPS)
    assert model.published.merged == set(model.published.factors), "LoRA modules never read"
    latent, audio_rows = steps["latent_final"], steps["audio_final"]
    sigmas, audio_sigmas = steps["sigmas"], steps["audio_sigmas"]
    recipe_dit, dequantized = model.recipe, model.published.describe()
    del model, steps
    gc.collect()
    vae, recipe = load_vae(torch.float32)
    video = decoded(vae, latent, torch.float32)
    del vae
    gc.collect()
    # `MiniMaxH3AfterDenoiseStep` and `MiniMaxH3AudioDecodeStep`: the rows channel-major, the two channels two items.
    audio_vae, audio_recipe = load_audio_vae(torch.float32)
    z = audio_rows.reshape(2, i.audio_latents, 32).permute(0, 2, 1).contiguous()
    mean = torch.tensor(audio_vae.config.latents_mean).view(1, -1, 1)
    std = torch.tensor(audio_vae.config.latents_std).view(1, -1, 1)
    audio = audio_vae.decode(z * std + mean, return_dict=False)[0].float()[:, 0]
    print(f"  {i.name}: video {list(video.shape)} mean {float(video.double().mean()):.4f}, audio {list(audio.shape)} "
          f"rms {float(audio.double().pow(2).mean().sqrt()):.4f}", flush=True)
    write(f"goldens-h3-render-turbo-official-{i.name}",
          {"ids": torch.tensor(ids, dtype=torch.int32), "sigmas": sigmas, "audio_sigmas": audio_sigmas,
           "latent_final": latent, "audio_final": audio_rows, "video": video.float(), "audio": audio},
          {"size": size, "frames": frames, "seed": SEED, "prompt": RENDER_PROMPT, "tokens": len(ids), "dtype": "float32",
           "steps": TURBO_STEPS, "dit": recipe_dit, "dequantized": dequantized, **lora,
           "text_weights": text_published.describe(), "video_vae": recipe, "audio_vae": audio_recipe})


def main() -> None:
    global OUT, DEVICE
    common.unbuffered()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["vae", "vae-witness", "vae-bf16", "keyframe", "keyframe-witness", "keyframe-text", "keyframe-text-w8a8", "dit-keyframe", "dit-keyframe-w8a8", "audio", "audio-witness", "dit", "dit-w8a8", "dit-lora", "dit-lora-w8a8",
                                      "trajectory", "trajectory-w8a8", "render"])
    p.add_argument("--size", help="WIDTHxHEIGHT, or one side (default 768x512; render 896x512)")
    p.add_argument("--frames", type=int, help="17n + 5: vae, vae-witness, vae-bf16 (default 39); audio, audio-witness, render (124); dit, dit-w8a8, dit-lora, dit-lora-w8a8, dit-keyframe, dit-keyframe-w8a8, trajectory, trajectory-w8a8 (22)")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu", help="vae, vae-bf16: where torch computes")
    p.add_argument("--anchors", default="first", choices=["first", "last", "first,last"],
                   help="dit-keyframe, dit-keyframe-w8a8: the keyframes, in packed order (default first)")
    p.add_argument("--goldens", help="output folder (default: $SILICONED_GOLDENS, else ./goldens)")
    args = p.parse_args()
    DEVICE = torch.device(args.device)
    if args.device != "cpu" and args.stage not in ("vae", "vae-bf16"):
        p.error("--device mps goes with vae and vae-bf16: MPS has no float64, the audio VAE takes seconds on the CPU")
    frames = args.frames or (124 if args.stage.startswith("audio") or args.stage == "render"
                             else 22 if args.stage.startswith(("dit", "trajectory")) else 39)
    args.size = args.size or ("896x512" if args.stage == "render" else "768x512")
    OUT = common.goldens_directory(args.goldens) / "h3"
    OUT.mkdir(parents=True, exist_ok=True)
    {"vae": lambda: stage_vae(args.size, frames, torch.float32),
     "vae-witness": lambda: stage_vae(args.size, frames, torch.float64),
     "vae-bf16": lambda: stage_vae(args.size, frames, torch.bfloat16),
     "keyframe": lambda: stage_keyframe(args.size, torch.float32),
     "keyframe-witness": lambda: stage_keyframe(args.size, torch.float64),
     "keyframe-text": lambda: stage_keyframe_text(args.size, torch.float32),
     "keyframe-text-w8a8": lambda: stage_keyframe_text(args.size, torch.bfloat16),
     "dit-keyframe": lambda: stage_dit_keyframe(args.size, frames, tuple(args.anchors.split(","))),
     "dit-keyframe-w8a8": lambda: stage_dit_keyframe_w8a8(args.size, frames, tuple(args.anchors.split(","))),
     "audio": lambda: stage_audio(frames, torch.float32),
     "audio-witness": lambda: stage_audio(frames, torch.float64),
     "dit": lambda: stage_dit(args.size, frames),
     "dit-w8a8": lambda: stage_dit_w8a8(args.size, frames),
     "dit-lora": lambda: stage_dit_lora(args.size, frames),
     "dit-lora-w8a8": lambda: stage_dit_lora_w8a8(args.size, frames),
     "trajectory": lambda: stage_trajectory(args.size, frames),
     "trajectory-w8a8": lambda: stage_trajectory_w8a8(args.size, frames),
     "render": lambda: stage_render(args.size, frames)}[args.stage]()


if __name__ == "__main__":
    main()
