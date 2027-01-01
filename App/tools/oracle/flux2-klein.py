#!/usr/bin/env python3
"""FLUX.2 [klein]'s goldens, the 4B's and, with `--model 9b`, the 9B's: what `silicheck flux2-klein-4b <stage>` and
`silicheck flux2-klein-9b <stage>` judge the engine against.

The recipe is the publisher's: 4 steps, one transformer pass a step (distilled: no guidance), 1024 x 1024, seed 42.

    float stack (the publisher's bf16 files)                    int8 stack (Botoni's int8 convrot DiT; the 4B's encoder Disty0's SDNQ int8, the 9B's Botoni's convrot)
    text             -> goldens-text                            text --stack int8        -> goldens-text-compact
    text-bf16        -> witness-bf16-text                       text-bf16 --stack int8   -> witness-bf16-text-compact (4B)
                                                                text-w8a8 --stack int8   -> witness-w8a8-text-compact (9B)
    dit              -> goldens-dit-1024                        dit --stack int8         -> goldens-dit-compact-1024
    dit-bf16         -> witness-bf16-dit-1024                   dit-w8a8                 -> witness-w8a8-dit-compact-1024
    trajectory       -> goldens-trajectory-1024
    trajectory-bf16  -> witness-bf16-trajectory-1024
    vae-final        -> goldens-vae-final-1024
    render-bf16      -> witness-bf16-render-1024
    vae              -> goldens-vae-1024                        (one VAE for both stacks)
    vae-bf16         -> witness-bf16-vae-1024
    vae-witness      -> witness-vae-f64-1024                    the same decoding in fp64

    all [--stack int8] --part text|image    the stages above, in order, a process each

Goldens go in `<goldens>/flux2-klein-4b/` or `flux2-klein-9b/`; `--goldens DIR`, else `SILICONED_GOLDENS`, else `./goldens`.

**diffusers' `Flux2KleinPipeline` does the computation**: it tokenizes and takes the encoder's three states, draws the
noise, walks the schedule; its `Flux2Transformer2DModel` and `AutoencoderKLFlux2` are the modules. What this script does
around it: weights brought in one block at a time (`common.Streamed`), what a stage holds already handed over, hooks.

The published pipeline runs in bfloat16: the time the transformer is told is ROUNDED (`t` to bf16, then `/ 1000` in
bf16). The fp32 reference is told that time too, or it would not be the published model.

The 4B's encoder is read from Z-Image's repository, the one the app installs: the publisher's own is the same, tensor for
tensor, in every layer read here (the embedding and layers 0 to 26; compared whole, by their sha256). The 9B's repository
is gated: its small files come from an open copy, each the publisher's by its git hash (`LICENSE.md`, the configurations,
the tokenizer), and its weights are those the app installs.

The files are the app's (their sha256 below), searched in each `--weights DIR`; no weight is downloaded.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True      # the repository carries no caches

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import common  # noqa: E402
import quantized  # noqa: E402
from common import Checkpoint, Streamed  # noqa: E402

SMALL_FILES = ["model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json", "transformer/config.json",
               "vae/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/chat_template.jinja",
               "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/added_tokens.json"]
PROMPT = 'A florist in a green apron arranging tulips behind a shop window at dawn, the words "OPEN AT SEVEN" painted on the glass.'
SEED = 42
STEPS = 4
LAYERS = (9, 18, 27)            # the pipeline's own default, checked in `states_of`

ENCODER = "composants/z-image/text_encoder"
VAE = {"composants/ideogram-4.6/vae.safetensors": "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04"}
# A model: its family, where its small files are read, how its int8 encoder is written; (component, stack) -> its files under
# a `--weights` folder and the sha256 the app pins (`Manifests/<family>.json`).
MODELS = {
    "4b": dict(family="flux2-klein-4b", repository="black-forest-labs/FLUX.2-klein-4B",
               revision="e7b7dc27f91deacad38e78976d1f2b499d76a294", encoder="sdnq", files={
        ("dit", "float"): {"flux-2-klein-4b.safetensors": "ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343"},
        ("dit", "int8"): {"flux-2-klein-4b-int8-convrot.safetensors": "ac629fa69e0700ae689bce6b694ac0fc90ba5c24de15bd6c47195ad0c16fe90e"},
        ("text", "float"): {f"{ENCODER}/model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
                            f"{ENCODER}/model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
                            f"{ENCODER}/model-00003-of-00003.safetensors": "7ca841ee75b9c61267c0c6148fd8d096d3d21b6d3e161256a9b878154f91fc52"},
        ("text", "int8"): {f"{ENCODER}-sdnq-int8/model.safetensors": "21a5e09e4d05ddb2900dc5c51db5e2bc7bc8b3fa08ba10b372798fba3c594677"},
        ("vae", "float"): VAE}),
    "9b": dict(family="flux2-klein-9b", repository="ModelsLab/FLUX.2-klein-9B",
               revision="04fb1c9d319931d1891a3fa3342c0da4970599e9", encoder="convrot", files={
        ("dit", "float"): {"flux-2-klein-9b.safetensors": "0975d6b77b5f510b99547d6724a208e36527df654e8f6134f59ece3f9f30da58"},
        ("dit", "int8"): {"flux-2-klein-9b_int8_convrot.safetensors": "031aa8bd2ebe749ee49739d5708a19ffd8bc8bc91aba5a584a1f5c6bba4dffca"},
        ("text", "float"): {"qwen_3_8b.safetensors": "f0ff9239d56269ca1d05e5f86da6a79fac111af464955681f11c7ab0ec5ef6c1"},
        ("text", "int8"): {"qwen_3_8b_int8_convrot.safetensors": "d7c84f7e1b456f889f4cab9e11867b6697954d0d26ae550df04f89962a06b4cc"},
        ("vae", "float"): VAE}),
}
SUBFOLDERS = ["", "telechargements"]

torch.set_grad_enabled(False)

MODEL: str
FAMILY: str
REPOSITORY: str
REVISION: str
FILES: dict
OUT: Path
WEIGHTS: list[Path] = []
_FOUND: dict = {}


# ------------------------------------------------------------------ the files

def weights(component: str, stack: str) -> Path:
    """The first of a component's pinned files, all in the first `--weights` folder that holds them, their sha256 checked."""
    key = (component, stack)
    if key not in _FOUND:
        names = FILES[key]
        found = [d / sub for d in WEIGHTS for sub in SUBFOLDERS if all((d / sub / n).is_file() for n in names)]
        if not found:
            raise SystemExit(f"{component} ({stack}): no --weights folder holds {list(names)}")
        for name, sha256 in names.items():
            with open(found[0] / name, "rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != sha256:
                raise SystemExit(f"{found[0] / name}: sha256 {digest}, the app pins {sha256}")
        _FOUND[key] = found[0] / next(iter(names))
    return _FOUND[key]


def provenance(component: str, stack: str) -> dict:
    return {Path(n).name: sha256 for n, sha256 in FILES[(component, stack)].items()}


def published() -> Path:
    common.REVISIONS.setdefault(REPOSITORY, REVISION)
    return common.snapshot(REPOSITORY, [], files=SMALL_FILES)


def configuration(component: str) -> dict:
    return {k: v for k, v in json.loads((published() / component / "config.json").read_text()).items() if not k.startswith("_")}


def write(stem: str, payload: dict, extra: dict | None = None):
    common.write_golden(OUT, stem, payload, {"prompt": PROMPT, "seed": SEED, "steps": STEPS,
                                             "repository": f"{REPOSITORY}@{REVISION}", **(extra or {})})


def read(stem: str, producer: str) -> dict:
    return common.read_golden(OUT, stem, f"flux2-klein.py --model {MODEL} {producer}")


def named(kind: str, stack: str, size: str | None = None) -> str:
    """`goldens-dit-compact-1024`: the int8 stack's files carry `-compact`."""
    return f"goldens-{kind}{quantized.tag(None if stack == 'float' else stack)}" + (f"-{size}" if size else "")


def coded() -> bool:
    """The int8 encoder is ComfyUI's convrot: its bar is ComfyUI's own int8 product, as the DiT's."""
    return MODELS[MODEL]["encoder"] == "convrot"


def bar(stem: str, w8a8: bool = False) -> str:
    return stem.replace("goldens-", "witness-w8a8-" if w8a8 else "witness-bf16-")


def producer(stage: str, stack: str) -> str:
    return stage + (" --stack int8" if stack == "int8" else "")


def relative(exact: torch.Tensor, got: torch.Tensor) -> float:
    return float((got.double() - exact.double()).norm() / exact.double().norm())


# ------------------------------------------------------------------ the pipeline and its modules

def pipeline(transformer=None, encoder=None, vae=None):
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline
    from transformers import AutoTokenizer
    root = published()
    pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(root / "scheduler"), vae=vae,
                              text_encoder=encoder, tokenizer=AutoTokenizer.from_pretrained(root / "tokenizer"),
                              transformer=transformer, is_distilled=json.loads((root / "model_index.json").read_text())["is_distilled"])
    assert pipe.vae_scale_factor == 8, "without its VAE the pipeline takes FLUX's factor, the same"
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_text_encoder(dtype, stack: str, w8a8: bool = False):
    """transformers' `Qwen3Model`, its layers streamed, cut after the last one read: state 27 is what layer 26 gives. A
    layer more is kept (28), for the last state is normed and state 27 is not."""
    from transformers import AutoConfig
    from transformers.models.qwen3 import Qwen3Model
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    config = AutoConfig.from_pretrained(published() / "text_encoder")
    config.num_hidden_layers = LAYERS[-1] + 1
    config.layer_types = config.layer_types[:config.num_hidden_layers]
    first, at = weights("text", stack), "model."
    if stack == "int8" and coded():
        checkpoint, at = int8_file(first, f"{FAMILY}-text"), ""
    elif stack == "int8":
        checkpoint = SDNQ(first)
    else:
        checkpoint = Checkpoint(first.parent, first.name if len(FILES[("text", stack)]) == 1 else "model.safetensors.index.json")
    with torch.device("meta"):
        model = Qwen3Model(config)
    model.eval()
    Streamed(model.embed_tokens, f"{at}embed_tokens.", checkpoint, dtype)
    for i, layer in enumerate(model.layers):
        Streamed(layer, f"{at}layers.{i}.", checkpoint, dtype)
    model.norm.load_state_dict({"weight": checkpoint.tensor(f"{at}norm.weight", dtype)}, assign=True)
    products = quantized.Int8Products(model, checkpoint) if w8a8 else None
    model.rotary_emb = Qwen3RotaryEmbedding(config)     # `to_empty()` would leave `inv_freq` at zero
    return model, products


class SDNQ(Checkpoint):
    """Disty0's int8 encoder: each product's `weight` I8 `[out, in]` and its `scale` `[out, 1]` read as one weight, their
    product taken in float32, where it is exact (Z-Image's oracle, `SDNQCheckpoint`, says why)."""

    def __init__(self, path: Path):
        super().__init__(path.parent, path.name)
        assert not any(k.endswith((".svd_up", ".svd_down", ".zero_point")) for k in self.keys), "SDNQ with SVD or zero points"
        self.keys = [k for k in self.keys if not k.endswith(".scale")]

    def tensor(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        raw = self.raw(key)
        if raw.dtype != torch.int8:
            return raw.to(dtype)
        scale = self.raw(key.removesuffix(".weight") + ".scale")
        assert scale.shape == (raw.shape[0], 1), (key, scale.shape)
        return (raw.float() * scale.float()).to(dtype)


def load_dit(dtype, stack: str, w8a8: bool = False):
    """`Flux2Transformer2DModel` on `meta`, its blocks streamed, the rest resident; the file's names and layout by
    diffusers' own converter (`quantized.to_map_names`)."""
    from diffusers import Flux2Transformer2DModel
    with torch.device("meta"):
        model = Flux2Transformer2DModel.from_config(configuration("transformer"))
    model.eval()
    path = weights("dit", stack)
    checkpoint = int8_file(path, FAMILY) if stack == "int8" else Converted(path)
    expected, have = set(model.state_dict()), set(checkpoint.keys)
    if have != expected:
        raise SystemExit(f"DiT keys: {sorted(expected - have)[:4]} missing, {sorted(have - expected)[:4]} extra")
    groups = ("transformer_blocks", "single_transformer_blocks")
    model.load_state_dict({k: checkpoint.tensor(k, dtype) for k in checkpoint.keys if not k.startswith(groups)}, strict=False, assign=True)
    for group in groups:
        for i, block in enumerate(getattr(model, group)):
            Streamed(block, f"{group}.{i}.", checkpoint, dtype)
    products = quantized.Int8Products(model, checkpoint) if w8a8 else None
    model.register_forward_pre_hook(round_time, with_kwargs=True)
    return model, products


class Converted(Checkpoint):
    """The publisher's file under diffusers' names, a published tensor converted alone, the last one kept."""

    def __init__(self, path: Path):
        super().__init__(path.parent, path.name)
        self.where = {}
        for name in self.keys:
            shape = self._open[self._shard[name]].get_slice(name).get_shape()
            for key in quantized.to_map_names(FAMILY, {name: torch.empty(shape, device="meta")}):
                self.where[key] = name
        self.keys, self.last = list(self.where), (None, {})

    def tensor(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        name = self.where[key]
        if self.last[0] != name:
            self.last = (name, quantized.to_map_names(FAMILY, {name: self.raw(name)}))
        return self.last[1][key].to(dtype).clone()


def int8_file(path: Path, family: str) -> quantized.Int8File:
    """The int8 file through `quantized.Int8File`, read where it is found: never a download."""
    pinned, quantized.pinned = quantized.pinned, lambda _source: path
    try:
        return quantized.Int8File(family, "int8")
    finally:
        quantized.pinned = pinned


def round_time(_module, args, kwargs):
    """The published pipeline's time, `t` to bf16 then `/ 1000` in bf16, told in every dtype (the file's head)."""
    t = kwargs["timestep"].float()
    return args, {**kwargs, "timestep": ((t * 1000).to(torch.bfloat16) / 1000).float()}


def load_vae(dtype):
    from diffusers import AutoencoderKLFlux2
    vae = AutoencoderKLFlux2.from_config(configuration("vae"))
    vae.load_state_dict(load_file(str(weights("vae", "float"))))
    return vae.to(dtype).eval()


# ------------------------------------------------------------------ the text encoder

def states_of(model, dtype):
    """The pipeline's own encoding: 512 identifiers, the prompt's count, `[512, 3 x 2560]` (the 9B, 3 x 4096)."""
    import inspect
    pipe, seen = pipeline(), {}
    assert inspect.signature(pipe._get_qwen3_prompt_embeds).parameters["hidden_states_layers"].default == LAYERS
    model.register_forward_pre_hook(lambda _m, _a, kwargs: seen.update(kwargs), with_kwargs=True)
    # The device given: the module's own would be `meta`, its weights brought in as they are read.
    states = pipe._get_qwen3_prompt_embeds(Placed(model, dtype), pipe.tokenizer, PROMPT, dtype=dtype, device=torch.device("cpu"))
    return seen["input_ids"][0].to(torch.int32), int(seen["attention_mask"].sum()), states[0]


class Placed(torch.nn.Module):
    """The encoder as the pipeline asks for its place: on the CPU."""
    device = torch.device("cpu")

    def __init__(self, model, dtype):
        super().__init__()
        self.inner, self.dtype = model, dtype

    def forward(self, **kwargs):
        return self.inner(**kwargs)


def stage_text(stack: str, half: bool, w8a8: bool = False):
    if half and w8a8 != (stack == "int8" and coded()):
        raise SystemExit("the bar of this encoder is " + ("text-bf16" if w8a8 else "text-w8a8"))
    dtype = torch.bfloat16 if half else torch.float32
    model, products = load_text_encoder(dtype, stack, w8a8)
    ids, length, states = states_of(model, dtype)
    if products:
        assert products.calls == len(products.layers), (products.calls, len(products.layers))
    stem = named("text", stack)
    print(f"  {length} tokens of {len(ids)}, states {list(states.shape)}")
    if half:
        golden = read(stem, producer("text", stack))
        assert torch.equal(golden["ids"], ids)
        print(f"  states against fp32: {relative(golden['states'], states):.3e}; the prompt's rows alone {relative(golden['states'][:length], states[:length]):.3e}")
        stem = bar(stem, w8a8)
    write(stem, {"ids": ids, "length": torch.tensor([float(length)]), "states": states.float()},
          {"tokens": length, "weights": provenance("text", stack), "dtype": str(dtype).removeprefix("torch."), **(products.describe() if products else {})})


# ------------------------------------------------------------------ the DiT

class Stop(Exception):
    pass


def walk(pipe, states: torch.Tensor, height: int, width: int, latents=None, stop: int | None = None):
    """**The pipeline's own `__call__`**, its text the one given: every call of the transformer recorded (the latent's
    tokens, the time it is told, its velocity's tokens), the schedule it walked, and the final latent's tokens."""
    calls, final = [], {}

    def record(_module, _args, kwargs, out):
        calls.append({"x": kwargs["hidden_states"][0].float().clone(), "t": kwargs["timestep"].float().clone(), "v": out[0][0].float().clone()})
        print(f"  call {len(calls)}: t = {float(kwargs['timestep'][0]):.6f}", flush=True)
        if len(calls) == stop:
            raise Stop

    def keep(_pipe, _i, _t, kwargs):
        final["z"] = kwargs["latents"][0].float().clone()
        return {}
    handle = pipe.transformer.register_forward_hook(record, with_kwargs=True)
    pipe._unpack_latents_with_ids = lambda *a, **k: (_ for _ in ()).throw(Stop())     # the walk done: decoded apart
    try:
        pipe(prompt=None, prompt_embeds=states[None], height=height, width=width, num_inference_steps=STEPS, guidance_scale=1.0,
             generator=torch.Generator("cpu").manual_seed(SEED), latents=latents, callback_on_step_end=keep)
    except Stop:
        pass
    finally:
        handle.remove()
    return calls, pipe.scheduler.sigmas.float().clone(), final.get("z")


def evaluate(model, states: torch.Tensor, tokens: torch.Tensor, t: torch.Tensor, height: int, width: int, dtype):
    """One call of the transformer as `__call__` makes it, from a latent's tokens and the time told."""
    pipe = pipeline()
    embeds, latent = states[None].to(dtype), planes(tokens, height, width)[None]
    return model(hidden_states=tokens[None].to(dtype), timestep=t.reshape(1), guidance=None, encoder_hidden_states=embeds,
                 txt_ids=pipe._prepare_text_ids(embeds), img_ids=pipe._prepare_latent_ids(latent),
                 joint_attention_kwargs=None, return_dict=False)[0][0].float()


def planes(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """`[cells, channels]` -> `[channels, h, w]`, the latent's cells of 16 pixels."""
    return tokens.T.reshape(-1, height // 16, width // 16).contiguous()


def tap_blocks(model, taps: dict):
    """The single blocks' outputs, the text's rows first: the first two, the middle one, the last."""
    singles = model.single_transformer_blocks
    for i in (0, 1, len(singles) // 2, len(singles) - 1):
        singles[i].register_forward_hook(common.tap(taps, f"single{i}_out", lambda o: o[0].float()))


def stage_dit(stack: str, size: str, half: bool):
    """The pipeline's FIRST call; `--bf16`, `--w8a8`: the same call from the golden's own latent, time and text."""
    height, width, name = common.parse_size(size)
    stem, taps = named("dit", stack, name), {}
    states = read(named("text", stack), producer("text", stack))["states"]
    if not half:
        model, _ = load_dit(torch.float32, stack)
        tap_blocks(model, taps)
        calls, sigmas, _ = walk(pipeline(model), states, height, width, stop=1)
        write(stem, {"latent_in": planes(calls[0]["x"], height, width), "timestep": calls[0]["t"], "text_in": states,
                     "model_out": planes(calls[0]["v"], height, width), **taps},
              {"sigma": float(sigmas[0]), "inputs": named("text", stack), "weights": provenance("dit", stack)})
        return
    golden = read(stem, producer("dit", stack))
    model, products = load_dit(torch.bfloat16, stack, w8a8=stack == "int8")
    tap_blocks(model, taps)
    out = evaluate(model, golden["text_in"], golden["latent_in"].flatten(1).T, golden["timestep"], height, width, torch.bfloat16)
    if products:
        assert products.calls == len(products.layers), (products.calls, len(products.layers))
    payload = {"model_out": planes(out, height, width), **taps}
    for k in payload:
        print(f"  {k} against fp32: {relative(golden[k], payload[k]):.3e}")
    write(bar(stem, stack == "int8"), payload, {"dtype": "bfloat16", "inputs": stem, "weights": provenance("dit", stack),
                                               **(products.describe() if products else {})})


# ------------------------------------------------------------------ the trajectory and the render

def stage_trajectory(size: str, half: bool):
    """The pipeline's whole walk in fp32; `-bf16`: each step's velocity from the fp32 walk's own latent at that step."""
    height, width, name = common.parse_size(size)
    stem = named("trajectory", "float", name)
    states = read("goldens-text", "text")["states"]
    if not half:
        calls, sigmas, final = walk(pipeline(load_dit(torch.float32, "float")[0]), states, height, width)
        assert len(calls) == STEPS and len(sigmas) == STEPS + 1
        payload = {"latent_init": calls[0]["x"], "latent_final": final, "sigmas": sigmas, "timesteps": torch.cat([c["t"] for c in calls])}
        for i, call in enumerate(calls):
            payload[f"velocity_{i}"] = call["v"]
            payload[f"latent_{i + 1}"] = calls[i + 1]["x"] if i + 1 < len(calls) else final.clone()
        write(stem, payload, {"inputs": "goldens-text", "weights": provenance("dit", "float")})
        return
    golden = read(stem, "trajectory")
    model, _ = load_dit(torch.bfloat16, "float")
    out = {}
    for i in range(STEPS):
        latent = golden["latent_init" if i == 0 else f"latent_{i}"]
        out[f"velocity_{i}"] = evaluate(model, states, latent, golden["timesteps"][i], height, width, torch.bfloat16)
        print(f"  step {i}: against fp32 {relative(golden[f'velocity_{i}'], out[f'velocity_{i}']):.3e}", flush=True)
    write(bar(stem), out, {"dtype": "bfloat16", "inputs": stem, "weights": provenance("dit", "float")})


def decode(vae, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The end of the pipeline's `__call__` on the DiT's planes `[128, h, w]`, in the VAE's dtype: the statistics, the
    cells laid out, the decoder. `(latent_z, image in [-1, 1])`."""
    pipe, dtype = pipeline(), vae.dtype
    z = latent[None].to(dtype)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dtype)
    z = pipe._unpatchify_latents(z * std + mean)
    return z[0], vae.decode(z, return_dict=False)[0][0].clamp(-1, 1)


def stage_vae_final(size: str):
    height, width, name = common.parse_size(size)
    latent = planes(read(named("trajectory", "float", name), "trajectory")["latent_final"], height, width)
    z, image = decode(load_vae(torch.float32), latent)
    write(f"goldens-vae-final-{name}", {"latent": latent, "latent_z": z, "image": image},
          {"inputs": named("trajectory", "float", name), "weights": provenance("vae", "float")})
    common.save_preview(image, OUT / f"reference-vae-final-{name}.png")


def stage_render_half(size: str):
    """**The pipeline in bf16, free**: its own walk on its own bf16 text, then its decoder in bf16 (the CPU's bf16
    convolutions with fp32 sums). The noise is the fp32 run's: a generator drawn in bf16 gives another picture."""
    height, width, name = common.parse_size(size)
    states = read("witness-bf16-text", "text-bf16")["states"].to(torch.bfloat16)
    noise = planes(read(named("trajectory", "float", name), "trajectory")["latent_init"], height, width)
    _, _, final = walk(pipeline(load_dit(torch.bfloat16, "float")[0]), states, height, width, latents=noise[None])
    common.bf16_convolutions_in_fp32()
    latent = planes(final, height, width)
    image = decode(load_vae(torch.bfloat16), latent)[1].float()
    golden = read(f"goldens-vae-final-{name}", "vae-final")["image"]
    rmse = (golden.double() - image.double()).pow(2).mean().sqrt()
    print(f"  against the fp32 picture: PSNR {float(20 * torch.log10(2 / rmse)):.2f} dB")
    write(f"witness-bf16-render-{name}", {"latent_final": latent, "image": image}, {"dtype": "bfloat16", "weights": provenance("dit", "float")})
    common.save_preview(image, OUT / f"reference-bf16-render-{name}.png")


# ------------------------------------------------------------------ the VAE

def stage_vae(size: str):
    """A realistic latent without the DiT: a test picture encoded as the pipeline encodes a reference, then decoded."""
    from PIL import Image
    height, width, name = common.parse_size(size)
    picture = Image.open(Path(__file__).resolve().parent / "inputs" / common.START_PICTURE).convert("RGB").resize((width, height), Image.LANCZOS)
    vae = load_vae(torch.float32)
    pipe = pipeline(vae=vae)
    latent = pipe._encode_vae_image(pipe.image_processor.preprocess(picture, height=height, width=width), torch.Generator("cpu"))[0]
    assert latent.shape == (128, height // 16, width // 16), latent.shape
    z, image = decode(vae, latent)
    write(f"goldens-vae-{name}", {"latent": latent, "latent_z": z, "image": image},
          {"picture": f"inputs/{common.START_PICTURE}, LANCZOS to {width}x{height}", "weights": provenance("vae", "float")})
    common.save_preview(image, OUT / f"reference-vae-{name}.png")


def stage_vae_half(size: str):
    name = common.parse_size(size)[2]
    golden = read(f"goldens-vae-{name}", "vae")
    common.bf16_convolutions_in_fp32()
    image = decode(load_vae(torch.bfloat16), golden["latent"])[1].float()
    print(f"  image against fp32: {relative(golden['image'], image):.3e}")
    write(f"witness-bf16-vae-{name}", {"image": image}, {"dtype": "bfloat16", "inputs": f"goldens-vae-{name}"})


def stage_vae_witness(size: str):
    """`vae`'s latent decoded in fp64, written in fp32, what the judge reads."""
    name = common.parse_size(size)[2]
    golden = read(f"goldens-vae-{name}", "vae")
    image = decode(load_vae(torch.float64), golden["latent"])[1]
    if image.dtype != torch.float64:
        raise SystemExit(f"the decoder did not run in fp64: {image.dtype}")
    worst, median, plane = common.per_plane(golden["image"], image)
    print(f"  fp32 against fp64: worst plane {worst:.3e} (plane {plane}), median {median:.3e}")
    write(f"witness-vae-f64-{name}", {"image": image.float()}, {"dtype": "float64", "inputs": f"goldens-vae-{name}"})


# ------------------------------------------------------------------ the command

PARTS = {
    ("float", "text"): ["text", "text-bf16"],
    ("float", "image"): ["vae", "vae-bf16", "vae-witness", "dit", "dit-bf16", "trajectory", "trajectory-bf16", "vae-final", "render-bf16"],
    ("int8", "text"): ["text", "text-w8a8"],     # `text-bf16` where the encoder is SDNQ's (`main`)
    ("int8", "image"): ["dit", "dit-w8a8"],
}
STAGES = {
    "text": lambda stack, size: stage_text(stack, False), "text-bf16": lambda stack, size: stage_text(stack, True),
    "text-w8a8": lambda stack, size: stage_text("int8", True, w8a8=True),
    "dit": lambda stack, size: stage_dit(stack, size, False), "dit-bf16": lambda stack, size: stage_dit("float", size, True),
    "dit-w8a8": lambda stack, size: stage_dit("int8", size, True),
    "trajectory": lambda stack, size: stage_trajectory(size, False), "trajectory-bf16": lambda stack, size: stage_trajectory(size, True),
    "vae": lambda stack, size: stage_vae(size), "vae-bf16": lambda stack, size: stage_vae_half(size),
    "vae-witness": lambda stack, size: stage_vae_witness(size), "vae-final": lambda stack, size: stage_vae_final(size),
    "render-bf16": lambda stack, size: stage_render_half(size),
}


def main() -> None:
    global MODEL, FAMILY, REPOSITORY, REVISION, FILES, OUT, WEIGHTS
    common.unbuffered()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["all", *STAGES])
    p.add_argument("--model", choices=list(MODELS), default="4b")
    p.add_argument("--stack", choices=["float", "int8"], default="float")
    p.add_argument("--part", choices=["text", "image"], help="all: the encoder's stages, or the DiT's and the VAE's")
    p.add_argument("--size", default="1024")
    p.add_argument("--weights", action="append", default=[], help="a folder holding the app's files (repeatable)")
    p.add_argument("--goldens", help="output folder (default: $SILICONED_GOLDENS, else ./goldens)")
    args = p.parse_args()
    MODEL, chosen = args.model, MODELS[args.model]
    FAMILY, REPOSITORY, REVISION, FILES = (chosen[k] for k in ("family", "repository", "revision", "files"))
    WEIGHTS = [Path(d) for d in args.weights]
    OUT = common.goldens_directory(args.goldens) / FAMILY
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage != "all":
        STAGES[args.stage](args.stack, args.size)
        return
    if not args.part:
        p.error("all takes --part text or --part image")
    passed = [a for d in args.weights for a in ("--weights", d)] + (["--goldens", args.goldens] if args.goldens else [])
    # One process a stage: each leaves its memory, and `vae-bf16`'s patch of torch, behind.
    for stage in PARTS[(args.stack, args.part)]:
        if stage == "text-w8a8" and not coded():
            stage = "text-bf16"
        common.banner(f"== flux2-klein.py {stage}", f"--model {MODEL} --stack {args.stack}")
        subprocess.run([sys.executable, __file__, stage, "--model", MODEL, "--stack", args.stack, "--size", args.size, *passed], check=True)


if __name__ == "__main__":
    main()
