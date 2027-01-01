#!/usr/bin/env python3
"""Ideogram 4.6 Dev's goldens: what `silicheck ideogram <stage>` judges the engine against.

The recipe is the publisher's: 12 steps, no guidance (one transformer pass a step: there is no negative prompt), the
resolution-aware logit-normal schedule of its defaults, 1024 x 1024, seed 42.

    float stack (`ideogram_4.6_bf16`, `qwen3vl_8b_bf16`)         int8 stack (`ideogram_4.6_int8_convrot`, `qwen3vl_8b_int8_convrot`)
    text               -> goldens-ideogram-text                  text --stack int8        -> goldens-ideogram-text-compact
    text-bf16          -> witness-bf16-ideogram-text             text-w8a8                -> witness-w8a8-ideogram-text-compact
    condition          -> goldens-ideogram-conditioned           condition --stack int8   -> goldens-ideogram-conditioned-compact
    condition-bf16     -> witness-bf16-ideogram-conditioned      condition-w8a8           -> witness-w8a8-ideogram-conditioned-compact
    dit                -> goldens-ideogram-dit-1024              dit --stack int8         -> goldens-ideogram-dit-compact-1024
    dit-bf16           -> witness-bf16-ideogram-dit-1024         dit-w8a8                 -> witness-w8a8-ideogram-dit-compact-1024
    trajectory         -> goldens-ideogram-trajectory-1024       trajectory --stack int8  -> ...-trajectory-compact-1024
    trajectory-bf16    -> witness-bf16-ideogram-trajectory-1024  trajectory-w8a8          -> witness-w8a8-...-trajectory-compact-1024
    vae-final          -> goldens-ideogram-vae-final-1024        vae-final --stack int8   -> ...-vae-final-compact-1024
    render-bf16        -> witness-bf16-ideogram-render-1024      render-w8a8              -> witness-w8a8-...-render-compact-1024
    vae                -> goldens-ideogram-vae-1024              (one VAE for both stacks)
    vae-bf16           -> witness-bf16-ideogram-vae-1024
    vae-witness        -> witness-ideogram-vae-f64-1024           the same decoding in fp64: what fp32 is itself off by

    check [--stack int8]    the files' headers against the publisher's modules, names and shapes: no computation
    all [--stack int8] --part text|image    the stages above, in order: `text` reads the encoder alone, `image` the DiT
                                            and the VAE, so only one of the two large files has to be on the disk

Goldens go in `<goldens>/ideogram/`; `--goldens DIR`, else `SILICONED_GOLDENS`, else `./goldens`.

**The publisher's code does the computation** (github.com/ideogram-oss/ideogram4.6 at `COMMIT`): its
`Ideogram4_6Pipeline` tokenizes, taps the language model, builds the packed sequence, draws the noise, walks the schedule
and decodes; its `Ideogram4_6Transformer` and `AutoEncoder` are the modules. What this script does around it, and nothing
more: weights are brought in one layer at a time (`common.Streamed`); the embedding table is read row by row; the
pipeline's text encoding and decoding are replaced where a stage holds their result already; hooks record.

Two things follow from how the published pipeline runs, in bfloat16 by default:
  - the flow's time is ROUNDED to bfloat16 before the sinusoid (`t.to(param_dtype)`), and it is scaled by 1e4: the fp32
    reference rounds it too, or it would not be the published model;
  - the VAE's file is FLUX.2 klein's in bfloat16 (the one the app installs), widened here: fp32 arithmetic on bf16 weights.

The files are the ones the app installs (their sha256 below), searched in each `--weights DIR` (the app's store, a
folder of downloads). The publisher's repository is gated: its tokenizer and encoder configuration come from it
(`hf auth login`, the license accepted), or from a copy of it given as `--publisher DIR`. No weight is downloaded.

Setup:  pip install -r tools/oracle/requirements.txt
"""
import argparse
import dataclasses
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True      # the repository carries no caches

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import common  # noqa: E402
import quantized  # noqa: E402
from common import Checkpoint, Streamed  # noqa: E402

SOURCE = "https://github.com/ideogram-oss/ideogram4.6"
COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
REPOSITORY = "ideogram-ai/Ideogram-4.6-dev"
REVISION = "3293483fef40536b15b2edbb9696ecb870432493"
SMALL_FILES = ["text_encoder/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
               "tokenizer/chat_template.jinja"]
PROMPT = 'A vintage travel poster of a lighthouse at dusk, the words "SEA LIGHT" in large cream letters across the top.'
SEED = 42
STEPS = 12                      # checked against the pipeline's own default

# (component, stack) -> the names a file is looked for under, and the sha256 the app pins (`Manifests/ideogram-4.6.json`).
FILES = {
    ("dit", "float"): (["ideogram_4.6_bf16.safetensors"], "33efa1039530cd9e1545fd8d169e11c2d68dcac6988f447b2f4be53cf7b30d29"),
    ("dit", "int8"): (["ideogram_4.6_int8_convrot.safetensors"], "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af"),
    ("text", "float"): (["qwen3vl_8b_bf16.safetensors"], "68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9"),
    ("text", "int8"): (["qwen3vl_8b_int8_convrot.safetensors"], "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f"),
    ("vae", "float"): (["composants/ideogram-4.6/vae.safetensors", "flux2-klein-4b-vae-bf16.safetensors"],
                       "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04"),
}
SUBFOLDERS = ["", "telechargements"]

torch.set_grad_enabled(False)

OUT: Path
WEIGHTS: list[Path] = []
CODE: Path
PUBLISHER: Path | None = None
_FOUND: dict = {}


# ------------------------------------------------------------------ the files and the publisher's code

def weights(component: str, stack: str) -> Path:
    """The pinned file of a component, in the first `--weights` folder that holds it, its sha256 checked."""
    key = (component, stack)
    if key not in _FOUND:
        names, sha256 = FILES[key]
        found = [d / sub / n for d in WEIGHTS for sub in SUBFOLDERS for n in names if (d / sub / n).is_file()]
        if not found:
            raise SystemExit(f"{component} ({stack}): none of {names} in the --weights folders")
        digest = hashlib.sha256()
        with open(found[0], "rb") as f:
            while block := f.read(1 << 24):
                digest.update(block)
        if digest.hexdigest() != sha256:
            raise SystemExit(f"{found[0]}: sha256 {digest.hexdigest()}, the app pins {sha256}")
        _FOUND[key] = found[0]
    return _FOUND[key]


def provenance(component: str, stack: str) -> dict:
    names, sha256 = FILES[(component, stack)]
    return {"file": Path(names[-1] if component == "vae" else names[0]).name, "sha256": sha256}


def code() -> Path:
    """The publisher's code at the pinned commit, fetched once."""
    if not CODE.exists():
        CODE.mkdir(parents=True)
        for command in (["init", "-q"], ["fetch", "-q", "--depth", "1", SOURCE, COMMIT], ["checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(CODE), *command], check=True)
    head = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise SystemExit(f"{CODE} is at {head}, not at the pinned {COMMIT}")
    return CODE


def published(name: str):
    """A module of the publisher's package, without the package's own `__init__` (its servers, its prompts). What it
    imports for what is never run here (4-bit weights, an edit's snapback) is an empty stand-in where absent."""
    if "ideogram4" not in sys.modules:
        package = types.ModuleType("ideogram4")
        package.__path__ = [str(code() / "src" / "ideogram4")]
        sys.modules["ideogram4"] = package
    absent = [n for n in ("bitsandbytes", "cv2") if n not in sys.modules and importlib.util.find_spec(n) is None]
    for n in absent:
        sys.modules[n] = types.ModuleType(n)
    if "bitsandbytes" in absent:       # named in annotations and base classes
        sys.modules["bitsandbytes"].nn = types.SimpleNamespace(Linear4bit=torch.nn.Linear, Params4bit=torch.nn.Parameter)
    try:
        return importlib.import_module(f"ideogram4.{name}")
    finally:
        for n in absent:
            sys.modules.pop(n, None)


def publisher_files() -> Path:
    if PUBLISHER:
        return PUBLISHER
    common.REVISIONS.setdefault(REPOSITORY, REVISION)
    return common.snapshot(REPOSITORY, [], files=SMALL_FILES)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(publisher_files() / "tokenizer")


def defaults() -> dict:
    """The sampler's defaults, read from the pipeline's own `__call__`."""
    call = inspect.signature(published("pipeline_ideogram4_6").Ideogram4_6Pipeline.__call__).parameters
    out = {name: call[name].default for name in ("num_steps", "mu", "std", "alpha")}
    assert out["num_steps"] == STEPS, out
    return out


def schedule(height: int, width: int):
    """The published schedule at a size, and its flow times at the step intervals (ascending)."""
    scheduler, d = published("scheduler"), defaults()
    s = scheduler.get_schedule_for_resolution((height, width), known_mean=d["mu"], std=d["std"], alpha=d["alpha"])
    return s, [s(u.unsqueeze(0)) for u in scheduler.make_step_intervals(STEPS)]


def sigmas(height: int, width: int) -> torch.Tensor:
    """sigma = 1 - t along the walk, noise first: 13 values, neither 1 nor 0 at the ends."""
    return (1 - torch.cat(schedule(height, width)[1][::-1]).double()).float()


def pipeline(transformer=None, encoder=None, vae=None, dtype=torch.float32):
    module = published("pipeline_ideogram4_6")
    # Without a transformer (the text, the VAE), the pipeline still reads its latent's channels: the config alone.
    transformer = transformer or types.SimpleNamespace(config=dit_config())
    return module.Ideogram4_6Pipeline(transformer, encoder, tokenizer(), vae, module.Ideogram4_6PipelineConfig(),
                                      torch.device("cpu"), dtype)


def write(stem: str, payload: dict, extra: dict | None = None):
    common.write_golden(OUT, stem, payload,
                        {"prompt": PROMPT, "seed": SEED, "steps": STEPS, "code": f"{SOURCE}@{COMMIT}",
                         "repository": f"{REPOSITORY}@{REVISION}", **(extra or {})})


def read(stem: str, producer: str) -> dict:
    return common.read_golden(OUT, stem, f"ideogram.py {producer}")


def named(kind: str, stack: str, size: str | None = None) -> str:
    """`goldens-ideogram-dit-compact-1024`: the int8 stack's files carry `-compact`."""
    return f"goldens-ideogram-{kind}{quantized.tag(None if stack == 'float' else stack)}" + (f"-{size}" if size else "")


def bar(stem: str, stack: str) -> str:
    """The publisher's reduced-precision run of a golden: bf16 for the float stack, W8A8 for the int8 one."""
    return stem.replace("goldens-", "witness-bf16-" if stack == "float" else "witness-w8a8-")


def producer(stage: str, stack: str) -> str:
    return stage + (" --stack int8" if stack == "int8" else "")


def relative(exact: torch.Tensor, got: torch.Tensor) -> float:
    return float((got.double() - exact.double()).norm() / exact.double().norm())


# ------------------------------------------------------------------ the weights, read as each stack publishes them

def int8_file(component: str) -> quantized.Int8File:
    """The int8 file through `quantized.Int8File` (dequantized by comfy_kitchen's own code), read where it is found."""
    family = "ideogram" if component == "dit" else "qwen-image-2.1-text"     # one encoder file with Qwen-Image 2.1
    if component == "dit":
        quantized.SOURCES[family] = {"int8": dict(repo="HuginnAI/Ideogram-4.6-dev-Comfy", format="convrot",
                                                  revision="0951061f8517d1d4714bbd17bd3b506da394683b",
                                                  file="diffusion_models/ideogram_4.6_int8_convrot.safetensors",
                                                  sha256=FILES[("dit", "int8")][1])}
    pinned, quantized.pinned = quantized.pinned, lambda _source: weights(component, "int8")     # never a download
    try:
        return quantized.Int8File(family, "int8")
    finally:
        quantized.pinned = pinned


class Plain:
    """A bf16 file under the interface `Streamed` reads, its keys less `prefix`."""

    def __init__(self, path: Path, prefix: str = ""):
        self.base, self.prefix = Checkpoint(path.parent, path.name), prefix
        self.keys = [k[len(prefix):] for k in self.base.keys if k.startswith(prefix)]

    def tensor(self, key, dtype):
        return self.base.tensor(self.prefix + key, dtype)

    def under(self, prefix, dtype):
        n = len(prefix)
        return {k[n:]: self.tensor(k, dtype) for k in self.keys if k.startswith(prefix)}


class Language:
    """The int8 encoder's file as the language model's layers and norm see it: what `Int8Products` asks of a file,
    the embedding table and the LM head left out (a table read by rows, a head a prompt never enters)."""

    def __init__(self, base: quantized.Int8File):
        self.base, self.prefix = base, "model.language_model."
        self.keys = [k[len(self.prefix):] for k in base.keys
                     if k.startswith((self.prefix + "layers.", self.prefix + "norm."))]
        self._where = {k: base._where[self.prefix + k] for k in self.keys}
        self._comfy_dequantize = base._comfy_dequantize

    def is_int8(self, key):
        return key in self._where and self.base.is_int8(self.prefix + key)

    def int8(self, key):
        return self.base.int8(self.prefix + key)

    def tensor(self, key, dtype):
        return self.base.tensor(self.prefix + key, dtype)

    def under(self, prefix, dtype):
        n = len(prefix)
        return {k[n:]: self.tensor(k, dtype) for k in self.keys if k.startswith(prefix)}


class Rows(torch.nn.Module):
    """The embedding table, never loaded whole: the rows of the identifiers, dequantized alone on the int8 file (a row's
    rotation needs no other row), in float32, then rounded once to `dtype`."""

    def __init__(self, path: Path, dtype: torch.dtype, dequantize=None):
        super().__init__()
        self.file, self.dtype, self.dequantize = safe_open(str(path), framework="pt"), dtype, dequantize

    def forward(self, ids):
        rows = lambda name: (lambda t: torch.cat([t[i:i + 1] for i in ids.flatten().tolist()]))(self.file.get_slice(name))
        table = rows("model.embed_tokens.weight")
        if table.dtype == torch.int8:
            config = json.loads(bytes(self.file.get_tensor("model.embed_tokens.comfy_quant").tolist()).decode())
            assert config.get("format") == "int8_tensorwise" and config.get("convrot") is True, config
            table = self.dequantize(table, rows("model.embed_tokens.weight_scale"), int(config.get("convrot_groupsize", 256)))
        return table.to(self.dtype).view(*ids.shape, -1)


# ------------------------------------------------------------------ the text encoder

def text_config():
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(publisher_files() / "text_encoder")


def load_text_encoder(dtype, stack: str, w8a8: bool = False, config=None):
    """transformers' `Qwen3VLModel` on `meta`, each layer of its language model streamed: the pipeline calls the layers
    itself and taps thirteen of them. The vision tower stays on `meta`: a prompt alone never enters it."""
    from transformers import Qwen3VLModel
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding
    config = config or text_config()
    with torch.device("meta"):
        model = Qwen3VLModel(config)
    model.eval()
    lm = model.language_model
    path = weights("text", stack)
    checkpoint = Language(int8_file("text")) if stack == "int8" else Plain(path, "model.")
    expected = {f"layers.{k}" for k in lm.layers.state_dict()} | {"norm.weight"}
    have = {k for k in checkpoint.keys if k.startswith(("layers.", "norm."))}
    if have != expected:
        raise SystemExit(f"text keys: {sorted(expected - have)[:4]} missing, {sorted(have - expected)[:4]} extra")
    lm.embed_tokens = Rows(path, dtype, checkpoint._comfy_dequantize if stack == "int8" else None)
    lm.rotary_emb = Qwen3VLTextRotaryEmbedding(config=config.text_config)      # `inv_freq` is no tensor of the file
    for i, layer in enumerate(lm.layers):
        Streamed(layer, f"layers.{i}.", checkpoint, dtype)
    products = quantized.Int8Products(lm, checkpoint) if w8a8 else None
    return model, products


def states_of(pipe, size: str):
    """The pipeline's `_build_inputs` then `_encode_text`, on the text's rows alone (attention is causal: the image's
    rows after them change nothing of theirs): `[tokens, 13 x 4096]`."""
    height, width, _ = common.parse_size(size)
    inputs = pipe._build_inputs([PROMPT], [[]], height, width)
    n = inputs["cond_len"]
    out = pipe._encode_text(inputs["token_ids"][:, :n], inputs["text_position_ids"][:, :n], inputs["indicator"][:, :n])
    return inputs["token_ids"][0, :n].to(torch.int32), out[0]


def stage_text(stack: str, half: bool, size: str):
    dtype = torch.bfloat16 if half else torch.float32
    model, products = load_text_encoder(dtype, stack, w8a8=half and stack == "int8")
    ids, states = states_of(pipeline(encoder=model, dtype=dtype), size)
    stem = named("text", stack)
    print(f"  {len(ids)} tokens, states {list(states.shape)}")
    if half:
        golden = read(stem, producer("text", stack))
        assert torch.equal(golden["ids"], ids)
        print(f"  states against fp32: {relative(golden['states'], states):.3e}")
        stem = bar(stem, stack)
    write(stem, {"ids": ids, "states": states},
          {"tokens": len(ids), "weights": provenance("text", stack), **(products.describe() if products else {})})


# ------------------------------------------------------------------ the DiT

def dit_config(**changes):
    return published("modeling_ideogram4_6").Ideogram4_6Config(**changes)


def load_dit(dtype, stack: str, w8a8: bool = False, config=None):
    """`Ideogram4_6Transformer` on `meta` in the layout its files keep (q, k, v fused), the parts outside the blocks
    resident, the blocks streamed. The rotary table is built apart, in float32 (`_build_transformer` restores it too)."""
    modeling = published("modeling_ideogram4_6")
    config = config or dit_config()
    with torch.device("meta"):
        model = modeling.Ideogram4_6Transformer(config)
    model.eval()
    model.rotary_emb = modeling.Ideogram4_6MRoPE(config.emb_dim // config.num_heads, config.rope_theta, config.mrope_section)
    checkpoint = int8_file("dit") if stack == "int8" else Plain(weights("dit", stack))
    # (`config.num_layers` may be 0, the conditioning alone: the file's blocks are then left unread.)
    inside = lambda k: k.startswith("layers.")
    expected = set(model.state_dict())
    have = {k for k in checkpoint.keys if not inside(k) or int(k.split(".")[1]) < config.num_layers}
    if have != expected:
        raise SystemExit(f"DiT keys: {sorted(expected - have)[:4]} missing, {sorted(have - expected)[:4]} extra")
    model.load_state_dict({k: checkpoint.tensor(k, dtype) for k in checkpoint.keys if not inside(k)},
                          strict=False, assign=True)
    for i, block in enumerate(model.layers):
        Streamed(block, f"layers.{i}.", checkpoint, dtype)
    products = quantized.Int8Products(model, checkpoint) if w8a8 else None
    model.register_forward_pre_hook(round_time, with_kwargs=True)
    return model, products


def round_time(_module, args, kwargs):
    """The published pipeline's `t.to(bfloat16)`, in every dtype (the file's head)."""
    return args, {**kwargs, "t": kwargs["t"].to(torch.bfloat16).float()}


class Stop(Exception):
    pass


def walk(pipe, states: torch.Tensor, height: int, width: int, stop: int | None = None, on_call=None):
    """**The pipeline's own `__call__`**, its text the one given: every call of the transformer recorded (the latent's
    tokens it is handed, its time, its velocity's tokens) and the latent it hands its decoder. `stop`: that many calls."""
    calls, final = [], {}
    n = len(states)

    def encode(token_ids, text_position_ids, indicator):
        out = torch.zeros(1, token_ids.shape[1], states.shape[1])
        out[indicator == published("constants").LLM_TOKEN_INDICATOR] = states
        return out

    def decode(z, *, grid_h, grid_w):
        final["z"] = z[0].clone()
        return []

    def record(_module, _args, kwargs, out):
        calls.append({"x": kwargs["x"][0, n:].clone(), "t": kwargs["t"].clone(), "v": out[0, n:].clone()})
        print(f"  call {len(calls)}: t = {float(kwargs['t'][0]):.6f}", flush=True)
        if len(calls) == stop:
            raise Stop

    pipe._encode_text, pipe._decode = encode, decode
    handle = pipe.conditional_transformer.register_forward_hook(record, with_kwargs=True)
    try:
        pipe(PROMPT, height=height, width=width, num_steps=STEPS, seed=SEED, snapback=False)
    except Stop:
        pass
    finally:
        handle.remove()
    return calls, final.get("z")


def evaluate(model, pipe, height: int, width: int, states: torch.Tensor, latent: torch.Tensor, t: torch.Tensor,
             conditioned: torch.Tensor | None = None, taps: dict | None = None, blocks=()):
    """One call of the transformer as `__call__` makes it, from a latent's tokens and a time. `conditioned`: the text's
    rows the blocks read, in place of the ones the module conditions from `states` — a reduced-precision run judged on
    the reference's own input, as the engine's DiT is."""
    inputs = pipe._build_inputs([PROMPT], [[]], height, width)
    n = inputs["cond_len"]
    features = torch.zeros(1, inputs["token_ids"].shape[1], states.shape[1])
    features[0, :n] = states
    x = torch.cat([torch.zeros(1, n, latent.shape[1]), latent[None]], dim=1)
    handles = []
    if len(model.layers):
        def enter(_module, args, kwargs):
            h = args[0]
            if conditioned is not None:
                h = h.clone()
                h[:, :n] = conditioned.to(h.dtype)
            if taps is not None:
                taps["adaln_input"] = kwargs["adaln_input"][0].float().clone()
                taps["block0_in"] = h[0].float().clone()
            return (h, *args[1:]), kwargs
        handles.append(model.layers[0].register_forward_pre_hook(enter, with_kwargs=True))
        for i in blocks:
            handles.append(model.layers[i].register_forward_hook(common.tap(taps, f"block{i}_out", lambda o: o[0].float())))
    else:
        def leave(_module, args):
            taps["text"] = args[0][0, :n].float().clone()
        handles.append(model.final_layer.register_forward_pre_hook(leave))
    try:
        out = model(llm_features=features, x=x, ref_latents=inputs["ref_latents"], t=t.reshape(1),
                    position_ids=inputs["position_ids"], segment_ids=inputs["segment_ids"], indicator=inputs["indicator"])
    finally:
        for handle in handles:
            handle.remove()
    return out[0, n:]


def stage_condition(stack: str, half: bool):
    """The text as the blocks read it (the graph `ideogram46.conditioner`): the publisher's transformer with NO block,
    what reaches its final layer at the text's rows — its `llm_cond_norm`, `llm_cond_proj` and indicators, by its own
    `forward`. The states: the text golden's (fp32), for the bf16 run too. A 256 x 256 sequence (its image's rows are
    not read)."""
    dtype = torch.bfloat16 if half else torch.float32
    states = read(named("text", stack), producer("text", stack))["states"]
    model, _ = load_dit(dtype, stack, config=dit_config(num_layers=0))
    taps = {}
    latent = torch.zeros(256, model.config.in_channels)
    evaluate(model, pipeline(dtype=dtype), 256, 256, states, latent, torch.tensor(0.5), taps=taps)
    stem = named("conditioned", stack)
    if half:
        print(f"  text against fp32: {relative(read(stem, producer('condition', stack))['text'], taps['text']):.3e}")
        stem = bar(stem, stack)
    write(stem, {"text": taps["text"]}, {"inputs": named("text", stack), "weights": provenance("dit", stack)})


def planes(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """`[rows, channels]` -> `[channels, h, w]`, the latent's cells of 16 pixels."""
    return tokens.T.reshape(-1, height // 16, width // 16).contiguous()


def stage_dit(stack: str, size: str):
    """The pipeline's FIRST call, walked to it: its inputs and its velocity, the blocks tapped. `text_in` is what the
    blocks read (`condition`'s, from the same forward), `timestep` the time the DiT is told."""
    height, width, name = common.parse_size(size)
    states = read(named("text", stack), producer("text", stack))["states"]
    model, _ = load_dit(torch.float32, stack)
    blocks = sorted({i for i in (0, 1, len(model.layers) // 3, 2 * len(model.layers) // 3, len(model.layers) - 1)})
    taps = {}
    last = [model.layers[i].register_forward_hook(common.tap(taps, f"block{i}_out", lambda o: o[0])) for i in blocks]

    def enter(_module, args, kwargs):
        taps["adaln_input"] = kwargs["adaln_input"][0].clone()
        taps["block0_in"] = args[0][0].clone()
    last.append(model.layers[0].register_forward_pre_hook(enter, with_kwargs=True))
    calls, _ = walk(pipeline(model), states, height, width, stop=1)
    for handle in last:
        handle.remove()
    first = calls[0]
    write(named("dit", stack, name), {"latent_in": planes(first["x"], height, width), "timestep": first["t"],
                                     "text_in": taps["block0_in"][:len(states)].clone(),
                                     "model_out": planes(first["v"], height, width), **taps},
          {"sigma": float(sigmas(height, width)[0]), "inputs": named("text", stack),
           "weights": provenance("dit", stack)})


def stage_dit_half(stack: str, size: str):
    """`dit` with the publisher's transformer in bf16 (W8A8 on the int8 file), on the golden's latent, time and
    conditioned text."""
    height, width, name = common.parse_size(size)
    stem = named("dit", stack, name)
    golden = read(stem, producer("dit", stack))
    states = read(named("text", stack), producer("text", stack))["states"]
    model, products = load_dit(torch.bfloat16, stack, w8a8=stack == "int8")
    blocks = sorted(int(k[5:-4]) for k in golden if k.startswith("block") and k.endswith("_out"))
    taps = {}
    tokens = golden["latent_in"].flatten(1).T
    out = evaluate(model, pipeline(dtype=torch.bfloat16), height, width, states, tokens, golden["timestep"],
                   conditioned=golden["text_in"], taps=taps, blocks=blocks)
    if products:
        assert products.calls == len(products.layers), (products.calls, len(products.layers))
    payload = {"model_out": planes(out.float(), height, width), **taps}
    for k in ("model_out", f"block{blocks[-1]}_out"):
        print(f"  {k} against fp32: {relative(golden[k], payload[k]):.3e}")
    write(bar(stem, stack), payload, {"dtype": "bfloat16", "inputs": stem, "weights": provenance("dit", stack),
                                      **(products.describe() if products else {})})


# ------------------------------------------------------------------ the trajectory and the render

def trajectory_of(calls: list, final: torch.Tensor, height: int, width: int) -> dict:
    told = torch.cat([c["t"] for c in calls]).to(torch.bfloat16).float()
    walked = torch.cat(schedule(height, width)[1][::-1])[:-1]
    assert torch.equal(torch.cat([c["t"] for c in calls]).to(torch.bfloat16), walked.to(torch.bfloat16)), "the walk left the schedule"
    payload = {"latent_init": calls[0]["x"], "latent_final": final, "sigmas": sigmas(height, width), "timesteps": told}
    for i, call in enumerate(calls):
        payload[f"velocity_{i}"] = call["v"]
        payload[f"latent_{i + 1}"] = calls[i + 1]["x"] if i + 1 < len(calls) else final.clone()
    return payload


def stage_trajectory(stack: str, size: str):
    """The pipeline's whole walk in fp32. The latent and the velocity stay the pipeline's tokens `[cells, 128]`; the
    velocity is `dz/dt`, t = 1 clean: the opposite of the derivative along sigma."""
    height, width, name = common.parse_size(size)
    states = read(named("text", stack), producer("text", stack))["states"]
    model, _ = load_dit(torch.float32, stack)
    calls, final = walk(pipeline(model), states, height, width)
    write(named("trajectory", stack, name), trajectory_of(calls, final, height, width),
          {"inputs": named("text", stack), "weights": provenance("dit", stack)})


def stage_trajectory_half(stack: str, size: str):
    """Each step's velocity in bf16 (W8A8), from the fp32 walk's own latent at that step and its conditioned text."""
    height, width, name = common.parse_size(size)
    stem = named("trajectory", stack, name)
    golden = read(stem, producer("trajectory", stack))
    states = read(named("text", stack), producer("text", stack))["states"]
    conditioned = read(named("dit", stack, name), producer("dit", stack))["text_in"]
    model, products = load_dit(torch.bfloat16, stack, w8a8=stack == "int8")
    pipe = pipeline(dtype=torch.bfloat16)
    times = schedule(height, width)[1][::-1]
    out = {}
    for i in range(STEPS):
        latent = golden["latent_init" if i == 0 else f"latent_{i}"]
        out[f"velocity_{i}"] = evaluate(model, pipe, height, width, states, latent, times[i], conditioned=conditioned).float()
        print(f"  step {i}: against fp32 {relative(golden[f'velocity_{i}'], out[f'velocity_{i}']):.3e}", flush=True)
    write(bar(stem, stack), out, {"dtype": "bfloat16", "inputs": stem, "weights": provenance("dit", stack),
                                  **(products.describe() if products else {})})


def decode(vae, tokens: torch.Tensor, height: int, width: int, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """The pipeline's `_decode` (denormalization, unpacking, decoder), the decoder's input and output recorded before
    the pipeline rounds its picture to 8 bits: `(latent_z, image in [-1, 1])`."""
    seen = {}

    def record(_module, inputs, output):
        seen["z"], seen["image"] = inputs[0][0].float().clone(), output[0].float().clamp(-1, 1)
    handle = vae.decoder.register_forward_hook(record)
    try:
        pipeline(vae=vae, dtype=dtype)._decode(tokens[None], grid_h=height // 16, grid_w=width // 16)
    finally:
        handle.remove()
    return seen["z"], seen["image"]


def stage_vae_final(stack: str, size: str):
    height, width, name = common.parse_size(size)
    latent = read(named("trajectory", stack, name), producer("trajectory", stack))["latent_final"]
    z, image = decode(load_vae(torch.float32), latent, height, width, torch.float32)
    stem = named("vae-final", stack, name)
    write(stem, {"latent": planes(latent, height, width), "latent_z": z, "image": image},
          {"inputs": named("trajectory", stack, name), "weights": provenance("vae", "float")})
    common.save_preview(image, OUT / f"reference-{stem.removeprefix('goldens-')}.png")


def stage_render_half(stack: str, size: str):
    """**The pipeline as published, free**: its own bf16 walk (W8A8 on the int8 file) on its own bf16 text, then its
    decoder in bf16 (the CPU's bf16 convolutions with fp32 sums, `common.bf16_convolutions_in_fp32`)."""
    height, width, name = common.parse_size(size)
    states = read(bar(named("text", stack), stack), "text-w8a8" if stack == "int8" else "text-bf16")["states"]
    model, _ = load_dit(torch.bfloat16, stack, w8a8=stack == "int8")
    _, final = walk(pipeline(model, dtype=torch.bfloat16), states, height, width)
    del model
    common.bf16_convolutions_in_fp32()
    _, image = decode(load_vae(torch.bfloat16), final, height, width, torch.bfloat16)
    stem = bar(named("render", stack, name), stack)
    write(stem, {"latent_final": final, "image": image},
          {"dtype": "bfloat16", "weights": {"dit": provenance("dit", stack), "vae": provenance("vae", "float")}})
    golden = OUT / f"{named('vae-final', stack, name)}.safetensors"
    if golden.exists():
        rmse = (load_file(str(golden))["image"].double() - image.double()).pow(2).mean().sqrt()
        print(f"  against the fp32 picture: PSNR {float(20 * torch.log10(2 / rmse)):.2f} dB")
    common.save_preview(image, OUT / f"reference-{stem.removeprefix('witness-')}.png")


# ------------------------------------------------------------------ the VAE

def load_vae(dtype, params=None):
    """The publisher's `AutoEncoder` on the app's file, its keys rewritten by the publisher's own converter."""
    module = published("autoencoder")
    model = module.AutoEncoder(params or module.AutoEncoderParams())
    state = module.convert_diffusers_state_dict(load_file(str(weights("vae", "float"))))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.to(dtype).eval()


def stage_vae(size: str):
    """A realistic latent without the DiT: a test picture encoded and packed by the pipeline's reference encoding, at
    the generation's patch of 2, then decoded by its `_decode`. `latent` is the DiT's space `[128, h, w]`."""
    from PIL import Image
    height, width, name = common.parse_size(size)
    picture = Image.open(Path(__file__).resolve().parent / "inputs" / common.START_PICTURE).convert("RGB")
    picture = picture.resize((width, height), Image.LANCZOS)
    vae = load_vae(torch.float32)
    pipe = pipeline(vae=vae)
    pipe.config = dataclasses.replace(pipe.config, reference_patch_size=pipe.config.patch_size)
    tokens, grid = pipe._encode_reference_image(picture)
    assert grid == (height // 16, width // 16), grid
    z, image = decode(vae, tokens, height, width, torch.float32)
    write(named("vae", "float", name), {"latent": planes(tokens, height, width), "latent_z": z, "image": image},
          {"picture": f"inputs/{common.START_PICTURE}, LANCZOS to {width}x{height}", "weights": provenance("vae", "float")})
    common.save_preview(image, OUT / f"reference-ideogram-vae-{name}.png")


def stage_vae_half(size: str):
    height, width, name = common.parse_size(size)
    stem = named("vae", "float", name)
    golden = read(stem, "vae")
    common.bf16_convolutions_in_fp32()
    _, image = decode(load_vae(torch.bfloat16), golden["latent"].flatten(1).T, height, width, torch.bfloat16)
    print(f"  image against fp32: {relative(golden['image'], image):.3e}")
    write(bar(stem, "float"), {"image": image}, {"dtype": "bfloat16", "inputs": stem})


def stage_vae_witness(size: str):
    """`vae`'s latent through the pipeline's `_decode` in fp64, the weights the same: the judge holds the engine to
    this picture, no further from it than the bf16 run."""
    height, width, name = common.parse_size(size)
    stem = named("vae", "float", name)
    golden = read(stem, "vae")
    f64 = torch.float64
    vae, reached = load_vae(f64), {}
    handle = vae.decoder.register_forward_hook(lambda _m, i, o: reached.update(z=i[0].dtype, image=o.dtype))
    _, image = decode(vae, golden["latent"].flatten(1).T.double(), height, width, f64)
    handle.remove()
    if set(reached.values()) != {f64}:
        raise SystemExit(f"the decoder did not run in fp64: {reached}")
    worst, median, plane = common.per_plane(golden["image"], image)
    print(f"  fp32 against fp64: worst plane {worst:.3e} (plane {plane}), median {median:.3e}")
    write(f"witness-ideogram-vae-f64-{name}", {"image": image}, {"dtype": "float64", "inputs": stem})


# ------------------------------------------------------------------ the headers

def stage_check(stack: str):
    """Names and shapes of the stack's files against the publisher's modules built on `meta`. No weight is computed."""
    failed = []

    def compare(label, expected: dict, found: dict):
        missing = sorted(set(expected) - set(found))
        extra = sorted(set(found) - set(expected))
        shapes = [(k, expected[k], found[k]) for k in set(expected) & set(found) if expected[k] != found[k]]
        ok = not (missing or extra or shapes)
        print(f"  {label}: {len(found)} tensors against {len(expected)}: "
              + ("names and shapes agree" if ok else f"missing {missing[:3]}, extra {extra[:3]}, shapes {shapes[:3]}"))
        if not ok:
            failed.append(label)

    def shapes(path):
        with safe_open(str(path), framework="pt") as f:
            return {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()
                    if not k.endswith((".weight_scale", ".comfy_quant", ".comfy_attention.config"))}

    def present(component, of):
        if any((d / sub / n).is_file() for d in WEIGHTS for sub in SUBFOLDERS for n in FILES[(component, of)][0]):
            return True
        print(f"  {component} ({of}): absent, not checked")
        return False

    modeling = published("modeling_ideogram4_6")
    with torch.device("meta"):
        dit = modeling.Ideogram4_6Transformer(dit_config())
    if present("dit", stack):
        compare("DiT", {k: tuple(v.shape) for k, v in dit.state_dict().items()}, shapes(weights("dit", stack)))
    if present("text", stack):
        from transformers import Qwen3VLForConditionalGeneration
        with torch.device("meta"):
            encoder = Qwen3VLForConditionalGeneration(text_config())
        # The file names the language model `model.…`, transformers `model.language_model.…`; the vision tower unread.
        expected = {k.replace("model.language_model.", "model."): tuple(v.shape) for k, v in encoder.state_dict().items()
                    if k.startswith("model.language_model.")}
        found = {k: v for k, v in shapes(weights("text", stack)).items()
                 if k.startswith(("model.layers.", "model.embed_tokens.", "model.norm."))}
        compare("text encoder", expected, found)
    if present("vae", "float"):
        module = published("autoencoder")
        with torch.device("meta"):
            vae = module.AutoEncoder(module.AutoEncoderParams())
        with safe_open(str(weights("vae", "float")), framework="pt") as f:
            converted = module.convert_diffusers_state_dict(
                {k: torch.empty(tuple(f.get_slice(k).get_shape()), device="meta") for k in f.keys()})
        compare("VAE", {k: tuple(v.shape) for k, v in vae.state_dict().items()},
                {k: tuple(v.shape) for k, v in converted.items()})
    if failed:
        raise SystemExit(f"check: {failed}")


# ------------------------------------------------------------------ the command

PARTS = {
    ("float", "text"): ["text", "text-bf16"],
    ("float", "image"): ["condition", "condition-bf16", "vae", "vae-bf16", "vae-witness", "dit", "dit-bf16", "trajectory", "trajectory-bf16",
                         "vae-final", "render-bf16"],
    ("int8", "text"): ["text", "text-w8a8"],
    ("int8", "image"): ["condition", "condition-w8a8", "dit", "dit-w8a8", "trajectory", "trajectory-w8a8", "vae-final",
                        "render-w8a8"],
}
STAGES = ["check", "all"] + sorted({s for stages in PARTS.values() for s in stages})


def run(stage: str, stack: str, size: str):
    if stage.endswith("-w8a8"):
        stage, stack, half = stage.removesuffix("-w8a8"), "int8", True
    else:
        half = stage.endswith("-bf16")
        stage = stage.removesuffix("-bf16")
        if half and stack == "int8":
            raise SystemExit("the int8 stack's reduced-precision runs are the `-w8a8` stages")
    {"check": lambda: stage_check(stack),
     "text": lambda: stage_text(stack, half, size),
     "condition": lambda: stage_condition(stack, half),
     "dit": lambda: (stage_dit_half if half else stage_dit)(stack, size),
     "trajectory": lambda: (stage_trajectory_half if half else stage_trajectory)(stack, size),
     "vae": lambda: (stage_vae_half if half else stage_vae)(size),
     "vae-witness": lambda: stage_vae_witness(size),
     "vae-final": lambda: stage_vae_final(stack, size),
     "render": lambda: stage_render_half(stack, size)}[stage]()


def main() -> None:
    global OUT, WEIGHTS, CODE, PUBLISHER
    common.unbuffered()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--stack", choices=["float", "int8"], default="float")
    p.add_argument("--part", choices=["text", "image"], help="all: the encoder's stages, or the DiT's and the VAE's")
    p.add_argument("--size", default="1024")
    p.add_argument("--weights", action="append", default=[], help="a folder holding the app's files (repeatable)")
    p.add_argument("--publisher", help="a copy of the publisher's repository's small files (tokenizer/, text_encoder/config.json)")
    p.add_argument("--code", help=f"the publisher's code at {COMMIT[:8]} (default: $SILICONED_IDEOGRAM_CODE, else fetched once)")
    p.add_argument("--goldens", help="output folder (default: $SILICONED_GOLDENS, else ./goldens)")
    args = p.parse_args()
    WEIGHTS = [Path(d) for d in args.weights]
    PUBLISHER = Path(args.publisher) if args.publisher else None
    CODE = Path(args.code or os.environ.get("SILICONED_IDEOGRAM_CODE")
                or Path(__file__).resolve().parents[2] / "oracle-env" / f"ideogram4.6-{COMMIT[:8]}")
    OUT = common.goldens_directory(args.goldens) / "ideogram"
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        if not args.part:
            p.error("all takes --part text or --part image")
        passed = [a for d in args.weights for a in ("--weights", d)]
        for name, value in (("--publisher", args.publisher), ("--code", args.code), ("--goldens", args.goldens)):
            passed += [name, value] if value else []
        # One process a stage: each leaves its memory, and `vae-bf16`'s patch of torch, behind.
        for stage in PARTS[(args.stack, args.part)]:
            common.banner(f"== ideogram.py {stage}", f"--stack {args.stack}")
            subprocess.run([sys.executable, __file__, stage, "--stack", args.stack, "--size", args.size, *passed], check=True)
    else:
        run(args.stage, args.stack, args.size)


if __name__ == "__main__":
    main()
