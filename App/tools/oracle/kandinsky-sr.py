#!/usr/bin/env python3
"""Kandinsky ImageSR 2.0's goldens: what `silicheck kandinsky-sr <stage>` judges the engine against.

    kandinsky-sr.py image                   the pipeline on two tiles, ×4    -> goldens-kandinsky-image-1792x1024
    kandinsky-sr.py dit [--stack int8]      its DiT on the first tile        -> goldens-kandinsky-dit[-compact]-1024
    kandinsky-sr.py bf16                    the same in bf16, as published   -> witness-bf16-kandinsky-dit-1024
    kandinsky-sr.py w8a8                    the int8 file's own products     -> witness-w8a8-kandinsky-dit-compact-1024

`image` first: the others read the first tile's latent there. The reference is the publisher's package
(github.com/kandinskylab/kandinsky-image-sr at f8119222e190be41486adda7c5153751c198ff39, MIT), importable, in float32 on
the CPU: its attention rounds q and k to bf16 whatever the model's type, which the float32 runs leave out (`exact`), the
bf16 and W8A8 runs keep.

The picture is the oracle's own (`inputs/border-collie-beach.png`) at 448×256: two tiles side by side, 64 pixels of the
source shared. Strength 4 of 8: time 0.244.
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
import common
import quantized

REPOSITORY = "kandinskylab/Kandinsky-ImageSR-2.0"
WIDTH, HEIGHT, FACTOR, TIME = 448, 256, 4, 0.244
#: Kept in float32 by the publisher's bf16 file.
WIDE = ("time_embed_table", "xattn_bias_table", "out_layer.modulation.")
BLOCKS = (0, 1, 24, 49)
torch.set_grad_enabled(False)


def exact(model) -> None:
    """`model` in float32: the attention processor's rounding of q and k to bf16 left out, and the published forward, which
    refuses to run but under a half-precision autocast, written out module by module."""
    import diffusers.models.transformers.transformer_kandinsky as module
    module.torch = types.SimpleNamespace(**{**vars(torch), "bfloat16": torch.float32})

    def forward(hidden_states, encoder_hidden_states=None, timestep=None, pooled_projections=None, visual_rope_pos=None,
                text_rope_pos=None, scale_factor=None, return_dict=False, baked_timestep_indices=None):
        x = model.visual_embeddings(hidden_states)
        shape = x.shape
        rope = model.visual_rope_embeddings(shape[:-1], visual_rope_pos).flatten(1, 3)
        time = model.time_embed_table.index_select(0, baked_timestep_indices)
        x = x.flatten(1, 3)
        for block in model.visual_transformer_blocks:
            x = block(x, time, rope, None, baked_timestep_indices)
        return (model.out_layer(x.reshape(shape), None, time),)
    model.forward = forward


def build(dtype: torch.dtype, stack: str | None = None):
    import diffusers.models.transformers.transformer_kandinsky as module
    from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel
    from safetensors import safe_open
    root = common.snapshot(REPOSITORY, [], files=["transformer/config.json"])
    config = {k: v for k, v in json.loads((root / "transformer/config.json").read_text()).items() if not k.startswith("_")}
    with torch.device("meta"):
        model = KandinskyImageSRBakedTransformer3DModel.from_config(config)
    published = quantized.Int8File("kandinsky-sr", stack) if stack else None
    kept = lambda k: torch.float32 if any(w in k for w in WIDE) else dtype
    if published:
        state = {k: published.tensor(k, kept(k)) for k in published.keys}
    else:
        path = common.snapshot(REPOSITORY, [], files=["transformer/diffusion_pytorch_model.safetensors"])
        with safe_open(str(path / "transformer/diffusion_pytorch_model.safetensors"), framework="pt") as f:
            state = {k: f.get_tensor(k).to(kept(k)) for k in f.keys()}
    model.load_state_dict(state, assign=True)
    model.visual_rope_embeddings = module.Kandinsky5RoPE3D(config["axes_dims"])     # its tables, off `meta`
    return model.eval(), config, published


def evaluate(model, config: dict, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The pipeline's `_predict_latents`, its answer alone."""
    line = torch.tensor([config["baked_timesteps"].index(TIME)])
    places = (torch.arange(1), torch.arange(x.shape[2] // 2), torch.arange(x.shape[3] // 2))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        y = model(x.permute(0, 2, 3, 1).unsqueeze(1).to(dtype), None, torch.tensor([TIME * 1000]), None, places, None,
                  return_dict=False, baked_timestep_indices=line)
    y = y[0] if isinstance(y, tuple) else y
    return y.squeeze(1).permute(0, 3, 1, 2).float()


def image(goldens: Path) -> None:
    """The publisher's pipeline whole, each stage's tensors read on the way."""
    from diffusers import AutoencoderKL
    from kandinsky_image_sr import KandinskyImageSRPipeline
    from PIL import Image, ImageOps
    picture = Image.open(Path(__file__).resolve().parent / "inputs" / common.START_PICTURE).convert("RGB")
    picture = ImageOps.fit(picture, (WIDTH, HEIGHT), Image.LANCZOS)
    vae = AutoencoderKL.from_pretrained(common.snapshot(REPOSITORY, [], files=["vae/config.json", "vae/diffusion_pytorch_model.safetensors"]) / "vae", torch_dtype=torch.float32).eval()
    model, config, _ = build(torch.float32)
    exact(model)
    pipeline = KandinskyImageSRPipeline(model, vae)
    kept = {"in_image": torch.from_numpy(np.asarray(picture).copy()).permute(2, 0, 1)}
    encode, predict, decode = pipeline._encode, pipeline._predict_latents, pipeline._decode
    turns = {"encode": 0, "predict": 0, "decode": 0}

    def told(name, run, before, after):
        def call(x, *rest):
            i = turns[name]
            turns[name] += 1
            y = run(x, *rest)
            if before:
                kept[f"{before}_{i}"] = x.float()
            kept[f"{after}_{i}"] = y.float()
            print(name, i, flush=True)
            return y
        return call
    pipeline._encode = told("encode", encode, "pixels", "latent")
    pipeline._predict_latents = told("predict", predict, None, "restored")
    pipeline._decode = told("decode", decode, None, "decoded")
    kept["image"] = pipeline(picture, upscale_factor=FACTOR, one_step_t=TIME, output_type="pt").images
    common.write_golden(goldens, "goldens-kandinsky-image-1792x1024", kept, {
        "factor": FACTOR, "time": TIME, "dtype": "float32", "device": "cpu", "config": config})


def dit(goldens: Path, stack: str | None, half: bool) -> None:
    """The DiT's answer on the first tile, and its stream after `BLOCKS`; `half`: in bf16 as published, its int8 layers by
    the publisher's int8 products (W8A8) with a stack."""
    dtype = torch.bfloat16 if half else torch.float32
    x = common.read_golden(goldens, "goldens-kandinsky-image-1792x1024", "kandinsky-sr.py image")["latent_0"]
    model, config, published = build(dtype, stack)
    if not half:
        exact(model)
    products = quantized.Int8Products(model, published) if half and stack else None
    rec = common.Recorder()
    for i in BLOCKS:
        rec.output(model.visual_transformer_blocks[i], f"block_{i}")
    rec.keep("in_latent", x)
    rec.keep("out", evaluate(model, config, x, dtype))
    base = ("witness-w8a8-" if products else "witness-bf16-" if half else "goldens-") + "kandinsky-dit-1024"
    common.write_golden(goldens, quantized.stem(base, stack), rec.tensors, {
        "time": TIME, "dtype": str(dtype).removeprefix("torch."), "device": "cpu", "config": config,
        **({"weights": published.describe()} if published else {}), **({"int8": products.describe()} if products else {})}, summary_extra=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["image", "dit", "bf16", "w8a8"])
    parser.add_argument("--stack", choices=["int8"])
    parser.add_argument("--goldens")
    a = parser.parse_args()
    directory = common.goldens_directory(a.goldens)
    if a.stage == "image":
        image(directory)
    else:
        dit(directory, "int8" if a.stage == "w8a8" else a.stack, a.stage != "dit")
