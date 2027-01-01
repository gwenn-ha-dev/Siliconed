#!/usr/bin/env python3
"""MiniMax-H3-Image's goldens: what `silicheck h3-image <stage>` judges the engine against.

The recipe is the publisher's: 6 distilled steps, one PDD head per step, no guidance, 2048 x 2048 at the least.

    h3-image.py tokenizer                      the identifiers of seven prompts, one past 4096 tokens  -> goldens-h3-image-tokenizer
    h3-image.py text --stack int8              Qwen3-VL-32B to layer 50 on the reference prompt, float32, on the int8 stack's
                                               published int8 encoder dequantized by comfy_kitchen (`quantized.py`): layers
                                               0, 24 and 49 (hidden_states[50])          -> goldens-h3-image-text-compact
    h3-image.py text-w8a8 --stack int8         the same in bfloat16, every int8 layer computed by ComfyUI's default int8
                                               product (the int8 stack's bar)            -> witness-w8a8-h3-image-text-compact
    h3-image.py text|text-w8a8 --stack int8 --long   the same on the long prompt (844 tokens): a palier of its own,
                                               hundreds of keys                          -> …-text-long-compact
    h3-image.py refiner [--long]               `context_embedder` and the token refiner (diffusers 0.43) on the text
                                               golden's hidden_states[50], float32, on the int8 stack's own weights (bf16 in
                                               its file): the projection, block 0, the refined text
                                                                                         -> goldens-h3-image-refiner[-long]
    h3-image.py refiner-bf16 [--long]          the same in bfloat16                      -> witness-bf16-h3-image-refiner[-long]
    h3-image.py tables                         the AdaLN rows of the 50 blocks and of the final layer at the 6 steps, from
                                               the pruned file's curve form (`adaln_t_table`), computed by ComfyUI's own
                                               code (the only reference that reads that form) -> goldens-h3-image-tables
    h3-image.py dit [--size 2048|1792x2368]   one evaluation at step 0 (σ = 1) of diffusers' transformer, float32, on the
                                               int8 stack's weights dequantized by comfy_kitchen, the curve form's recipe
                                               by ComfyUI's code (`load_dit`): the refined text, the image's embedding,
                                               block 0's attention and feed-forward, blocks 0, 1, 25, 49, block 49's
                                               modulation rows, the velocity  -> goldens-h3-image-dit-compact-<size>
    h3-image.py dit-lora --lora FILE [--size 512]   `dit` with a user's LoRA merged into the float32 dequantized weights, as
                                               diffusers 0.43 converts it (`_convert_non_diffusers_minimax_h3_lora_to_diffusers`),
                                               strength 1               -> goldens-h3-image-dit-lora-user-<size>
    h3-image.py dit-lora-w8a8 --lora FILE [--size 512]   its bar: `dit-w8a8`, the LoRA beside each product in bfloat16 as
                                               PEFT adds it (the int8 codes untouched)
                                                                 -> witness-w8a8-h3-image-dit-lora-user-<size>
    h3-image.py trajectory [--size 512]        the six steps in float32 (the published scheduler)
                                                                        -> goldens-h3-image-trajectory-compact-<size>
    h3-image.py trajectory-w8a8 [--size 512]   each step in W8A8 from the reference's latent
                                                                -> witness-w8a8-h3-image-trajectory-compact-<size>
    h3-image.py dit-w8a8 [--size …]            the same in bfloat16, every int8 layer by ComfyUI's default int8 product
                                               (the int8 stack's bar)    -> witness-w8a8-h3-image-dit-compact-<size>
    h3-image.py vae [--size 2048|1792x2368]   the publisher's VAE decoder (diffusers 0.43, its keys mapped by diffusers'
                                               own converter), tiled as published, in float32, on the 512² trajectory's
                                               final latent repeated over the size's grid: the picture in [0, 1] before
                                               the 8-bit truncation                -> goldens-h3-image-vae-<size>
    h3-image.py vae-witness [--size …]         the same in float64                -> witness-h3-image-vae-f64-<size>
    h3-image.py vae-bf16 [--size …]            the same in bfloat16, the float32-pinned modules kept so
                                                                                  -> witness-bf16-h3-image-vae-<size>
    h3-image.py edit-vae                       an edit's reference to its condition latent (`MiniMaxH3ImageEditVaeEncoderStep`):
                                               a 1100 × 1500 cut of the 2048² render kept at its size, cropped to the VAE's
                                               cells, the video's encoder on one frame tiled as published, the posterior
                                               sampled off the request's generator, f16, cropped to patches, normalized;
                                               a 600 × 800 cut through the resize step  -> goldens-h3-image-edit-vae
    h3-image.py edit-vae-witness               the same in float64 (the moments; the sample on the same float32 draws)
                                                                                  -> witness-h3-image-edit-vae-f64
    h3-image.py edit-text                      an edit's presentation, by `MiniMaxH3ImageEditTextEncoderStep` itself: the two
                                               references' vision copies, `Picture i: ` and a vision block each, the prompt;
                                               the 32B's tower, then layers 0 to 3 (the deepstack additions), float32 on the
                                               dequantized int8 layers               -> goldens-h3-image-edit-text
    h3-image.py edit-text-w8a8                 the same in bfloat16, the int8 layers by ComfyUI's int8 product
                                                                                  -> witness-w8a8-h3-image-edit-text
    h3-image.py edit-vision                    three cuts with a short edge of 1024 and a long one off the multiple of 32
                                               (a side up, a side up the other way, a side down), each through the resize
                                               step's vision copy and the processor's own resize (torch's uint8 bicubic)
                                                                                  -> goldens-h3-image-edit-vision
    h3-image.py dit-edit [--size 512]          an edit's evaluation at step 0, float32 on the dequantized int8 weights: the
                                               two references encoded and sampled off the request's generator (seed 3001),
                                               the presentation to hidden_states[50], `[text | references | image]`, the
                                               image's noise then the references', the references at 0.999
                                                                        -> goldens-h3-image-dit-edit-compact-<size>
    h3-image.py dit-edit-w8a8 [--size 512]     the same in bfloat16 on the golden's inputs, the int8 layers by ComfyUI's product
                                                                 -> witness-w8a8-h3-image-dit-edit-compact-<size>
    h3-image.py render [--size 2048]           the render end to end in float32 on its own prompt (236 tokens): the
                                               tokenizer step, the encoder, the six steps, the tiled decoder
                                                                                  -> goldens-h3-image-render-<size>
    h3-image.py tables-publisher               the modulation rows of the publisher's own DiT at the six steps (its time
                                               embedder and each block's full `adaln_proj`), float32, against the pruned
                                               file's curve (`tables`): the error per step -> witness-publisher-h3-image-tables
    h3-image.py render-publisher [--size 2048] `render` with the publisher's own DiT in place of the int8 stack's, the same
                                               text, noise and decoder     -> witness-publisher-h3-image-render-<size> (.png)

There is no float stack: the bf16 encoder and DiT are never installed by the app (`Manifests/h3-image.json`), so the int8 stack is
judged against its own int8 references. The two `-publisher` stages read the publisher's DiT (62 GB, `transformer/` of
the pinned snapshot, through HF_HUB_CACHE) to see what the int8 stack's file departs from: they judge the int8 stack's file,
not the engine.

Goldens go in `<goldens>/h3-image/`; `--goldens DIR`, else `SILICONED_GOLDENS`, else `./goldens`.

The reference is diffusers 0.43's modular pipeline (`MiniMaxH3ImageModularPipeline`), the first diffusers with H3: this
script runs in its own environment, so the other families' goldens stay written by diffusers 0.41. **The reference code
does the computation**: the tokenizer stage calls `MiniMaxH3ImageTextEncoderStep` itself, its text encoder replaced by
a recorder of the identifiers it is handed.

Setup:  in a fresh virtual environment, pip install -r tools/oracle/requirements-h3.txt
"""
import argparse
import sys
import types
from pathlib import Path

import torch

sys.dont_write_bytecode = True      # the repository carries no caches
import common  # noqa: E402
import quantized  # noqa: E402
from common import Streamed

REPOSITORY = "MiniMaxAI/MiniMax-H3-Image"
PROMPT = "a 30 year old woman posing in a library"      # the reference prompt
# The render's prompt: the family refuses a prompt under 150 tokens (`FamilyTraits.shortPrompt`), and the publisher
# expects a detailed description. The 236 tokens of the length ladder that rendered clean (26/11).
RENDER_PROMPT = 'A candid, high-resolution photograph of a 30-year-old woman standing in a quiet university library in the late afternoon. She has long, wavy dark brown hair falling past her shoulders, light olive skin, brown eyes and a calm, slightly amused expression, looking straight at the camera. She wears a fitted houndstooth wool blazer over a cream silk blouse and high-waisted ivory trousers; a thin gold ring on her right hand, small gold earrings. Her arms are loosely crossed, both hands visible and relaxed, five fingers each, natural nails. Behind her, tall white wooden shelves are packed with old hardcover books in faded red, navy, ochre and forest green, their spines worn, small white call-number labels at the bottom. Warm sunlight comes through a tall window on the left, casting soft shadows across the shelves and a gentle rim light on her hair; dust particles float in the light. Shot on a full-frame camera with an 85 mm lens at f/2, shallow depth of field, the books slightly out of focus, true-to-life colors, fine skin texture, no retouching, natural editorial portrait.'
EXTRA_PROMPTS = [       # tokenizer cases beyond the reference prompt
    "Une femme de trente ans pose dans une bibliothèque, éclairage doux — café crème ☕",
    "line one\nline two\n\n  indented, tab\there",
    '{"scene_graph":{"objects":[{"id":"o1","label":"woman","bbox":[0.1,0.2,0.6,0.9]}]},"style":"photo"}',
    "35 mm f/1.4, 1,000 px: 2026-10-25 (3.5%) don't we're",
    common.LONG_PROMPT,
    # Past the pipeline's 4096: the cut.
    "\n\n".join([common.LONG_PROMPT] * 6),
]

TEXT_LAYER = 50         # `text_encoder_layer`: hidden_states[50], the output of layer 49 before the final norm
TAPS = [0, 24, 49]      # the layers whose output is recorded

torch.set_grad_enabled(False)

OUT: Path
_SNAP: Path | None = None


def snap() -> Path:
    global _SNAP
    if _SNAP is None:
        _SNAP = common.snapshot(REPOSITORY, ["tokenizer"], files=["model_index.json", "modular_model_index.json",
                                                                  "text_encoder/config.json"])
    return _SNAP


def write(stem: str, payload: dict, extra: dict | None = None):
    common.write_golden(OUT, stem, payload, {"prompt": PROMPT, "snapshot": common.REVISIONS[REPOSITORY], **(extra or {})})


# ------------------------------------------------------------------ the tokenizer

def pipeline_ids():
    """`MiniMaxH3ImageTextEncoderStep.__call__` as a function of the prompt: the tokenizer without special tokens, cut at
    the pipeline's `max_sequence_length`. The encoder it then calls is replaced by a recorder: no weight is read.
    Returns `ids(prompt) -> (identifiers, tokens before the cut)` and the components."""
    from diffusers.modular_pipelines import PipelineState
    from diffusers.modular_pipelines.minimax_h3_image import encoders
    from diffusers.modular_pipelines.minimax_h3_image.modular_pipeline import MiniMaxH3ImageModularPipeline as Pipeline
    from transformers import Qwen2TokenizerFast

    seen = {}

    def recorder(text_encoder, processor, token_ids, extra, **_):
        seen["ids"] = list(token_ids)
        return torch.zeros(len(token_ids), 1)
    encoders.get_qwen3vl_prompt_embeds = recorder
    # The pipeline's own values, read from its class: its properties do not look at the instance.
    components = types.SimpleNamespace(
        tokenizer=Qwen2TokenizerFast.from_pretrained(snap() / "tokenizer"), processor=None,
        max_sequence_length=Pipeline.max_sequence_length.fget(None), text_encoder_layer=Pipeline.text_encoder_layer.fget(None),
        text_tag=Pipeline.text_tag.fget(None), _execution_device=torch.device("cpu"),
        text_encoder=types.SimpleNamespace(dtype=torch.float32))
    step = encoders.MiniMaxH3ImageTextEncoderStep()

    def ids(prompt: str) -> tuple[list[int], int]:
        state = PipelineState()
        state.set("prompt", prompt)
        step(components, state)
        return list(seen["ids"]), len(components.tokenizer(prompt, add_special_tokens=False)["input_ids"])
    return ids, components


def stage_tokenizer():
    """The identifiers of each prompt by the pipeline's own step (`pipeline_ids`)."""
    ids_of, components = pipeline_ids()
    payload, cases = {}, {}
    for i, prompt in enumerate([PROMPT, *EXTRA_PROMPTS]):
        ids, whole = ids_of(prompt)
        name = "ids" if i == 0 else f"ids_{i}"
        payload[name] = torch.tensor(ids, dtype=torch.int32)
        cases[name] = {"prompt": prompt, "tokens": len(ids), "before_the_cut": whole}
        print(f"  {name}: {len(ids)} tokens" + (f" (cut from {whole})" if whole != len(ids) else ""))
    write("goldens-h3-image-tokenizer", payload, {"cases": cases, "max_sequence_length": components.max_sequence_length})


# ------------------------------------------------------------------ the DiT's file

def dit_file():
    """The int8 stack's DiT as the app installs it (`quantized.SOURCES`), its sha256 checked, opened lazily."""
    from safetensors import safe_open
    source = quantized.SOURCES["h3-image"]["int8"]
    return safe_open(str(quantized.pinned(source)), framework="pt"), source


# ------------------------------------------------------------------ the text encoder

class Stop(Exception):
    """Raised after layer 49: the int8 stack's file has no layer past it, and nothing after it is the conditioning."""


def load_text_encoder(dtype: torch.dtype):
    """`Qwen3VLModel` on `meta` with the file's 50 layers, the embedding table resident, the layers streamed from the
    int8 stack's published file (`quantized.Int8File`, dequantized in float32 and rounded once to `dtype`). The vision
    tower and the final norm stay on `meta`: a prompt alone never enters the one, and the run stops before the other.

    `hidden_states[50]` of the 64-layer model is what layer 50 reads (transformers records each decoder layer's input,
    the last state replaced by the normed one): the output of layer 49. It is recorded here by a hook on layer 49, and
    the run stops there."""
    from transformers import AutoConfig, Qwen3VLModel
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding
    config = AutoConfig.from_pretrained(snap() / "text_encoder")
    assert config.text_config.num_hidden_layers > TEXT_LAYER, config.text_config.num_hidden_layers
    config.text_config.num_hidden_layers = TEXT_LAYER
    with torch.device("meta"):
        model = Qwen3VLModel(config)
    model.eval()
    lm = model.language_model
    published = quantized.Int8File("h3-image-text", "int8")
    wanted = {k for k in model.state_dict() if k.startswith("language_model.")} - {"language_model.norm.weight"}
    if set(published.keys) != wanted:
        missing, extra = sorted(wanted - set(published.keys)), sorted(set(published.keys) - wanted)
        raise SystemExit(f"keys: {len(missing)} missing {missing[:4]}, {len(extra)} extra {extra[:4]}")
    lm.embed_tokens.load_state_dict({"weight": published.tensor("language_model.embed_tokens.weight", dtype)}, assign=True)
    lm.rotary_emb = Qwen3VLTextRotaryEmbedding(config=config.text_config)    # `inv_freq` is no tensor of the file
    for i, layer in enumerate(lm.layers):
        Streamed(layer, f"language_model.layers.{i}.", published, dtype)
    return model, published


def encode(model, ids: list[int]) -> dict:
    """The reference's call (`get_qwen3vl_prompt_embeds`: the whole sequence, a full mask, text-only token types), the
    outputs of `TAPS` recorded."""
    out = {}

    def record(i):
        def hook(_module, _inputs, output):
            out[f"layer{i}_out"] = (output[0] if isinstance(output, tuple) else output)[0].float().clone()
            if i == TEXT_LAYER - 1:
                raise Stop
        return hook
    layers = model.language_model.layers
    for i in TAPS:
        layers[i].register_forward_hook(record(i))
    input_ids = torch.tensor([ids], dtype=torch.long)
    try:
        model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
              mm_token_type_ids=torch.zeros_like(input_ids), use_cache=False)
    except Stop:
        pass
    out["hidden"] = out[f"layer{TEXT_LAYER - 1}_out"].clone()      # its own storage: safetensors refuses a shared one
    return out


def reference_ids(long: bool) -> list[int]:
    """The identifiers the tokenizer stage wrote — the reference prompt's, or the long prompt's (`ids_5`): one thing
    judged at a time."""
    ids = common.read_golden(OUT, "goldens-h3-image-tokenizer", "h3-image.py tokenizer")
    return ids["ids_5" if long else "ids"].tolist()


def stage_text(long: bool):
    ids = reference_ids(long)
    model, published = load_text_encoder(torch.float32)
    out = encode(model, ids)
    for k, v in out.items():
        print(f"  {k}: {list(v.shape)} rms {float(v.double().pow(2).mean().sqrt()):.4f}")
    write(f"goldens-h3-image-text{'-long' if long else ''}-compact", {"ids": torch.tensor(ids, dtype=torch.int32), **out},
          {"taps": TAPS, "text_encoder_layer": TEXT_LAYER, "weights": published.describe(), "dtype": "float32", "long": long})


def stage_text_w8a8(long: bool):
    ids = reference_ids(long)
    model, published = load_text_encoder(torch.bfloat16)
    products = quantized.Int8Products(model, published)
    out = encode(model, ids)
    write(f"witness-w8a8-h3-image-text{'-long' if long else ''}-compact", out,
          {"taps": TAPS, "text_encoder_layer": TEXT_LAYER, "weights": published.describe(), "long": long, **products.describe()})


def vision_encoder(dtype: torch.dtype):
    """The encoder (`load_text_encoder`) with the tower too: the file's `visual.` tensors in `dtype` (Comfy-Org's file,
    the bytes H3's and H3-Image's repositories carry alike: one sha256). An edit's and a keyframe's (`h3-video.py`)."""
    from safetensors import safe_open
    model, published = load_text_encoder(dtype)
    with safe_open(str(published.path), framework="pt") as f:
        model.visual.load_state_dict({k.removeprefix("visual."): f.get_tensor(k).to(dtype) for k in f.keys() if k.startswith("visual.")},
                                     strict=True, assign=True)
    model.visual.rotary_pos_emb = type(model.visual.rotary_pos_emb)(model.visual.config)    # no tensor of the file
    return model, published


def vision_encode(model, p: types.SimpleNamespace, dtype: torch.dtype, layers: tuple[int, ...]) -> dict:
    """`get_qwen3vl_prompt_embeds` on the presentation (`text_encoder.model`: a full mask, the processor's token types,
    the pixels in the encoder's dtype), stopped after the last of `layers`: the tower's `merged` and `deepstack<j>`,
    each layer's `layer<i>_out` (before a deepstack addition; layer 49's is hidden_states[50]), float32."""
    pixel_values = p.pixel_values.to(dtype)
    out = model.visual(pixel_values, grid_thw=p.grid, return_dict=True)
    payload = {"merged": out.pooler_output.float()}
    for j, feature in enumerate(out.deepstack_features):
        payload[f"deepstack{j}"] = feature.float()
    hooks = []

    def record(i):
        def hook(_module, _inputs, output):
            payload[f"layer{i}_out"] = (output[0] if isinstance(output, tuple) else output)[0].float().clone()
            if i == layers[-1]:
                raise Stop
        return hook
    for i in layers:
        hooks.append(model.language_model.layers[i].register_forward_hook(record(i)))
    input_ids = torch.tensor([p.ids], dtype=torch.long)
    try:
        model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), mm_token_type_ids=p.mm, pixel_values=pixel_values,
              image_grid_thw=p.grid, use_cache=False)
    except Stop:
        pass
    for h in hooks:
        h.remove()
    return payload


# ------------------------------------------------------------------ the token refiner

def load_refiner(dtype: torch.dtype):
    """`MiniMaxH3ImageTransformer2DModel` on `meta` (its defaults, checked against the publisher's config), then its
    `context_embedder` and `token_refiner` loaded from the int8 stack's file — bf16 there, not quantized — by diffusers' own
    converter (`convert_minimax_h3_transformer_checkpoint_to_diffusers`: the names, `[q; k; v]` split, `[gate; value]`
    swapped for its SwiGLU)."""
    import json
    from diffusers.loaders.single_file_utils import convert_minimax_h3_transformer_checkpoint_to_diffusers as convert
    from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformer2DModel as Model
    with torch.device("meta"):
        model = Model()
    published = json.loads((common.snapshot(REPOSITORY, [], files=["transformer/config.json"]) / "transformer" / "config.json").read_text())
    c = model.config
    for ours, theirs in [("hidden_size", "hidden_size"), ("num_refiner_layers", "token_refiner_num_layers"),
                         ("num_attention_heads", "num_attention_heads"), ("attention_head_dim", "attention_head_dim"),
                         ("ffn_dim", "ffn_hidden_size"), ("text_dim", "text_dim"), ("norm_eps", "norm_eps"),
                         ("qk_norm_eps", "qk_norm_eps"), ("final_norm_eps", "final_norm_eps")]:
        assert c[ours] == published[theirs], (ours, c[ours], published[theirs])
    f, source = dit_file()
    raw = {k: f.get_tensor(k) for k in f.keys() if k.startswith(("token_refiner.", "condition_proj."))}
    assert raw and all(t.dtype == torch.bfloat16 for t in raw.values()), {k: t.dtype for k, t in raw.items()}
    state = convert(raw, dict(c))
    for name in ["context_embedder", "token_refiner"]:
        module = getattr(model, name)
        own = {k[len(name) + 1:]: v.to(dtype) for k, v in state.items() if k.startswith(name + ".")}
        assert set(own) == set(module.state_dict()), (name, sorted(set(module.state_dict()) ^ set(own))[:4])
        module.load_state_dict(own, assign=True)
    return model.context_embedder.eval(), model.token_refiner.eval(), source


def refined(embedder, refiner, hidden: torch.Tensor, dtype: torch.dtype) -> dict:
    """The transformer's own lines (`forward`, 1.): the text cast to the embedder's dtype, projected, refined; block 0's
    output recorded by a hook."""
    out = {}
    refiner.refiner_blocks[0].register_forward_hook(lambda _m, _i, o: out.__setitem__("block0", o[0].float().clone()))
    x = embedder(hidden.unsqueeze(0).to(dtype))
    out["projected"] = x[0].float().clone()
    out["refined"] = refiner(x)[0].float().clone()
    return out


def stage_refiner(long: bool, dtype: torch.dtype):
    stem = f"text{'-long' if long else ''}-compact"
    text = common.read_golden(OUT, f"goldens-h3-image-{stem}", f"h3-image.py text --stack int8{' --long' if long else ''}")
    embedder, refiner, source = load_refiner(dtype)
    out = refined(embedder, refiner, text["hidden"], dtype)
    for k, v in out.items():
        print(f"  {k}: {list(v.shape)} rms {float(v.double().pow(2).mean().sqrt()):.4f}")
    suffix = "-long" if long else ""
    stem = f"goldens-h3-image-refiner{suffix}" if dtype == torch.float32 else f"witness-bf16-h3-image-refiner{suffix}"
    write(stem, out, {"input": f"goldens-h3-image-{'text-long' if long else 'text'}-compact hidden",
                      "dtype": str(dtype).removeprefix("torch."), "long": long,
                      "weights": {k: source[k] for k in ("repo", "revision", "file", "sha256")}})


# ------------------------------------------------------------------ the AdaLN tables

COMFY_H3 = dict(repo="Comfy-Org/ComfyUI", commit="ede4e5fe8d15445c6fcd6828d70b202c22f9502c", file="comfy/ldm/minimax/model.py")


def comfy_h3():
    """ComfyUI's MiniMax-H3 model file at its pinned commit (the one that reads MiniMax-H3-Image, 10/11/2026), kept beside
    the other frozen Comfy files (`quantized.COMFY_DIR`, which git ignores: ComfyUI is GPL-3); its sha256 goes into
    the golden's manifest. Returns (its source, its sha256)."""
    import hashlib
    import os
    import urllib.request
    path = Path(quantized.COMFY_DIR) / f"comfyui-{COMFY_H3['commit'][:8]}" / COMFY_H3["file"]
    if not path.exists():
        url = f"https://raw.githubusercontent.com/{COMFY_H3['repo']}/{COMFY_H3['commit']}/{COMFY_H3['file']}"
        with urllib.request.urlopen(urllib.request.Request(url), timeout=120) as r:
            data = r.read()
        os.makedirs(path.parent, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    return data.decode(), hashlib.sha256(data).hexdigest()


def comfy_curves():
    """`AdalnProj` and `MiniMaxH3Model._time_embedding`, their source taken verbatim from ComfyUI's file with `ast` (the
    module imports half of ComfyUI); `comfy.model_management.cast_to` is the one name they read of it, a move to the
    device here."""
    import ast
    source, digest = comfy_h3()
    tree = ast.parse(source)
    adaln = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AdalnProj")
    model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniMaxH3Model")
    embedding = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "_time_embedding")
    comfy = types.SimpleNamespace(model_management=types.SimpleNamespace(cast_to=lambda t, device=None, **_: t.to(device)))
    ns = dict(torch=torch, nn=torch.nn, comfy=comfy)
    exec(compile(ast.Module(body=[adaln, embedding], type_ignores=[]), COMFY_H3["file"], "exec"), ns)
    return ns["AdalnProj"], ns["_time_embedding"], digest


def stage_tables():
    """For each step's timestep t = 1 − σ (diffusers' `row_timestep_plan`: one t for the text and the image), Comfy's
    `_time_embedding` on the pruned table, then each block's `AdalnProj` (6 parts, 3 modalities, no SiLU: the curve
    form's, in float32 as Comfy declares it) and the final layer's (2 parts, 1 modality). Kept: the image's rows
    (modality 0) and the text's (1); the audio's (2) are no row of an image."""
    import json
    AdalnProj, time_embedding, digest = comfy_curves()
    f, source = dit_file()
    sigmas = json.loads(f.metadata()["config"])["transformer"]["pdd_sigmas"]
    assert len(sigmas) == 7, sigmas
    t = torch.tensor([1.0 - s for s in sigmas[:-1]], dtype=torch.float32)
    table = f.get_tensor("adaln_t_table")
    curve = types.SimpleNamespace(use_adaln_curves=True, adaln_t_table=table)
    t_emb = torch.cat([time_embedding(curve, [float(x)], "cpu", torch.float32) for x in t])
    rank, width = table.shape[1], 5376

    def projection(prefix, expand, modalities):
        p = AdalnProj(rank, width, expand, modalities, apply_silu=False, dtype=torch.float32, device="cpu", operations=torch.nn)
        p.linear.load_state_dict({"weight": f.get_tensor(prefix + "weight").float(), "bias": f.get_tensor(prefix + "bias").float()})
        return p
    blocks = torch.empty(6, 50, 2, 6, width)
    for b in range(50):
        p = projection(f"blocks.{b}.adaln_proj.linear.", 6, 3)
        for s in range(6):
            parts = p(t_emb[s:s + 1])               # six [3, width]: rows modality 0, 1, 2
            blocks[s, b] = torch.stack(parts, dim=1)[:2]
    final = projection("final_layer.adaln_proj.linear.", 2, 1)
    finals = torch.stack([torch.cat(final(t_emb[s:s + 1])) for s in range(6)])     # [6, 2 (shift, scale), width]
    print(f"  t {t.tolist()}\n  blocks {list(blocks.shape)} rms {float(blocks.double().pow(2).mean().sqrt()):.4f}"
          f"\n  final {list(finals.shape)} rms {float(finals.double().pow(2).mean().sqrt()):.4f}")
    write("goldens-h3-image-tables", {"t": t, "t_emb": t_emb, "blocks": blocks, "final": finals},
          {"sigmas": sigmas, "layout": {"blocks": "[step, block, modality (0 image, 1 text), part (shift_msa, scale_msa, "
                                                  "gate_msa, shift_mlp, scale_mlp, gate_mlp), width]",
                                        "final": "[step, (shift, scale), width]"},
           "comfyui": {**COMFY_H3, "sha256": digest},
           "weights": {k: source[k] for k in ("repo", "revision", "file", "sha256")}})


# ------------------------------------------------------------------ the DiT

SEED = 42
BLOCKS = (0, 1, 25, 49)          # the blocks whose output is recorded
GAINS = [f"{g}_{m}" for g in ("s1", "t1", "g1", "s2", "t2", "g2") for m in ("image", "text")]


class StreamedBlock(Streamed):
    """`Streamed` for a block whose `adaln_proj` is the curve form's (`CurveModulation`, resident, no tensor of the
    Variant): the rest of the block brought in before its forward pass and dropped after."""

    def __init__(self, module, prefix, checkpoint, dtype):
        super().__init__(module, prefix, checkpoint, dtype)
        self.empty = {k: v for k, v in self.empty.items() if not k.startswith("adaln_proj.")}

    def load(self, _module, _inputs):
        r = self.module.load_state_dict(self.checkpoint.under(self.prefix, self.dtype), strict=False, assign=True)
        assert not r.unexpected_keys and all(k.startswith("adaln_proj.") for k in r.missing_keys), r

    def drop(self, _module, _inputs, _output):
        self.module.load_state_dict(self.empty, strict=False, assign=True)


class CurveTime(torch.nn.Module):
    """`time_proj` and `time_embedder` of the curve form: the distinct timesteps to their points on `adaln_t_table`, by
    ComfyUI's own `_time_embedding` (the pruned file has no time embedder)."""

    def __init__(self, embedding, table):
        super().__init__()
        self.embedding, self.curve = embedding, types.SimpleNamespace(use_adaln_curves=True, adaln_t_table=table)

    def forward(self, t):
        return self.embedding(self.curve, [float(x) for x in t], "cpu", torch.float32)


class CurveIdentity(torch.nn.Module):
    """`time_embedder` of the curve form: nothing, its float32 told by a buffer (`get_parameter_dtype` reads it)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("dtype_of", torch.zeros(1, dtype=torch.float32), persistent=False)

    def forward(self, t):
        return t


class CurveModulation(torch.nn.Module):
    """A block's `adaln_proj` on the curve form: ComfyUI's `AdalnProj` (rank 8, no SiLU, float32), its six parts in
    diffusers' row layout; rounded to the stream's dtype as ComfyUI's `_mod_row` rounds them (`.to(h.dtype)`)."""

    def __init__(self, projection, dtype):
        super().__init__()
        self.projection, self.dtype = projection, dtype

    def forward(self, temb):
        return tuple(p.to(self.dtype) for p in self.projection(temb))


def curve_norm_out(projection):
    """`norm_out.forward` on the curve form: shift and scale from the final layer's `AdalnProj` (float32, kept so: ComfyUI's
    `_modulate` reads them at their own dtype), then `norm(x) · (1 + scale) + shift`."""
    def forward(self, hidden_states, temb, timestep_indices):
        shift, scale = projection(temb)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)
    return forward


class LoraMerged:
    """A `quantized.Int8File` with a LoRA merged on read, `W' = W + B @ A` in float32 on the dequantized weight (the algebra
    of what PEFT adds beside, `(x · Aᵀ) · Bᵀ`, up to float32 rounding); `pairs` by the map's module names, any `alpha`
    already folded by diffusers' converter. Every module must name a weight of the map."""

    def __init__(self, base, pairs: dict):
        self.base, self.keys = base, base.keys
        self.factors = {module + ".weight": pair for module, pair in pairs.items()}
        missing = sorted(set(self.factors) - set(base.keys))
        if missing:
            raise SystemExit(f"{len(missing)} LoRA modules without a DiT weight, e.g. {missing[:3]}")
        self.merged: set[str] = set()

    def tensor(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        if key not in self.factors:
            return self.base.tensor(key, dtype)
        a, b = self.factors[key]
        self.merged.add(key)
        return (self.base.tensor(key, torch.float32) + b.float() @ a.float()).to(dtype)

    def under(self, prefix: str, dtype: torch.dtype) -> dict:
        n = len(prefix)
        return {k[n:]: self.tensor(k, dtype) for k in self.keys if k.startswith(prefix)}

    def describe(self) -> dict:
        return self.base.describe()


def read_lora(path: Path) -> dict:
    """A user's LoRA as diffusers 0.43 loads it into H3: its file through `_convert_non_diffusers_minimax_h3_lora_to_diffusers`
    (the names, `qkv` split in thirds, `fc1`'s halves swapped, `.alpha` folded), PEFT's α = r for a file without one
    (scale 1, `get_peft_kwargs`). -> {map module: (A, B)}."""
    from safetensors.torch import load_file
    from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_minimax_h3_lora_to_diffusers as convert
    state = convert(load_file(str(path)))
    pairs = {}
    for key, value in state.items():
        module, side = key.removeprefix("transformer.").rsplit(".lora_", 1)
        pairs.setdefault(module, [None, None])[{"A.weight": 0, "B.weight": 1}[side]] = value
    assert all(a is not None and b is not None for a, b in pairs.values()), "a LoRA module without both factors"
    return {m: (a, b) for m, (a, b) in pairs.items()}


def load_dit(dtype: torch.dtype, lora: dict | None = None):
    """`MiniMaxH3ImageTransformer2DModel` on `meta`, from the int8 stack's published file (`quantized.Int8File`: the int8 codes
    dequantized by comfy_kitchen in float32, rounded once to `dtype`; the blocks streamed), the curve form's recipe set in
    by ComfyUI's code: the time as `_time_embedding`, each `adaln_proj` and the final layer's as `AdalnProj` in float32,
    the step heads from the fused bank as `_pdd_head` takes them (head i = rows 0 + rows i, i ≥ 1). `proj_in` and the
    heads stay float32 (`_keep_in_fp32_modules`)."""
    from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageRotaryPosEmbed, MiniMaxH3ImageTransformer2DModel as Model
    AdalnProj, time_embedding, digest = comfy_curves()
    with torch.device("meta"):
        model = Model()
    model.eval()
    # `inv_freq` is no tensor of the file (diffusers recomputes it from the config): made here, off `meta`.
    model.rope = MiniMaxH3ImageRotaryPosEmbed(model.config.rope_freq_dim, model.config.rope_theta)
    f, source = dit_file()
    published = quantized.Int8File("h3-image", "int8")
    if lora:
        published = LoraMerged(published, lora)
    curve_keys = {"time_proj.", "time_embedder.", "pdd_proj_out.", "norm_out.linear."}
    wanted = {k for k in model.state_dict() if not k.startswith(tuple(curve_keys)) and ".adaln_proj." not in k}
    if set(published.keys) != wanted:
        missing, extra = sorted(wanted - set(published.keys)), sorted(set(published.keys) - wanted)
        raise SystemExit(f"keys: {len(missing)} missing {missing[:4]}, {len(extra)} extra {extra[:4]}")
    f32 = ("proj_in.",)
    model.load_state_dict({k: published.tensor(k, torch.float32 if k.startswith(f32) else dtype)
                           for k in published.keys if not k.startswith("transformer_blocks.")}, strict=False, assign=True)
    table = f.get_tensor("adaln_t_table")
    rank, width = table.shape[1], model.config.hidden_size

    def projection(prefix, expand, modalities):
        p = AdalnProj(rank, width, expand, modalities, apply_silu=False, dtype=torch.float32, device="cpu", operations=torch.nn)
        p.linear.load_state_dict({"weight": f.get_tensor(prefix + "weight").float(), "bias": f.get_tensor(prefix + "bias").float()})
        return p.eval()
    model.time_proj, model.time_embedder = CurveTime(time_embedding, table), CurveIdentity()
    for i, block in enumerate(model.transformer_blocks):
        block.adaln_proj = CurveModulation(projection(f"blocks.{i}.adaln_proj.linear.", 6, 3), dtype)
        StreamedBlock(block, f"transformer_blocks.{i}.", published, dtype)
    final = projection("final_layer.adaln_proj.linear.", 2, 1)
    model.norm_out.forward = types.MethodType(curve_norm_out(final), model.norm_out)
    bank, bias = f.get_tensor("final_layer.video_out.weight"), f.get_tensor("final_layer.video_out.bias")
    steps = len(model.pdd_proj_out)
    rows, brows = bank.reshape(steps, -1, width), bias.reshape(steps, -1)
    heads = torch.nn.ModuleList()
    for i in range(steps):
        head = torch.nn.Linear(width, rows.shape[1], bias=True, dtype=torch.float32)
        weight, b = (rows[0], brows[0]) if i == 0 else (rows[0] + 1.0 * rows[i], brows[0] + 1.0 * brows[i])
        head.load_state_dict({"weight": weight.clone(), "bias": b.clone()})
        heads.append(head.eval())
    model.pdd_proj_out = heads
    model.published = published
    model.recipe = {"comfyui": {**COMFY_H3, "sha256": digest}, "weights": {k: source[k] for k in ("repo", "revision", "file", "sha256")}}
    return model, AdalnProj


def unpatchify(rows: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """`[(h w), (c p1 p2)]` -> `[c, h·2, w·2]`, the inverse of `patchify_video_latents` at one frame."""
    h, w = height // 2, width // 2
    return rows.reshape(h, w, 24, 2, 2).permute(2, 0, 3, 1, 4).reshape(24, height, width)


def dit_inputs(size: str, text: torch.Tensor | None = None) -> types.SimpleNamespace:
    """What every evaluation of a size reads, as the modular pipeline builds it: the text golden's hidden_states[50], the
    noise of `SEED` (`randn(1, 24, 1, H/16, W/16)`) patchified into rows (h, w) × (c, 2, 2), `[text | image]` packed by
    `build_image_packed_sequence` (image tag 0, no reference)."""
    from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence, patchify_video_latents
    from diffusers.utils.torch_utils import randn_tensor
    height, width, name = common.parse_size(size)
    lh, lw = height // 16, width // 16
    if text is None:
        text = common.read_golden(OUT, "goldens-h3-image-text-compact", "h3-image.py text --stack int8")["hidden"]
    noise = randn_tensor((1, 24, 1, lh, lw), generator=torch.Generator("cpu").manual_seed(SEED), dtype=torch.float32)
    positions, tags, image_indices, text_indices, _ = build_image_packed_sequence(
        torch.ones(text.shape[0], dtype=torch.long), [], lh, lw, (1, 2, 2), image_tag=0)
    return types.SimpleNamespace(text=text, noise=noise, rows=patchify_video_latents(noise, (1, 2, 2)), lh=lh, lw=lw, name=name,
                                 positions=positions, tags=tags, image_indices=image_indices, text_indices=text_indices)


def patchified(latent: torch.Tensor) -> torch.Tensor:
    """A planar latent `[24, h, w]` as the DiT's rows `[h/2 · w/2, 96]` (`patchify_video_latents`)."""
    from diffusers.modular_pipelines.minimax_h3_image.before_denoise import patchify_video_latents
    return patchify_video_latents(latent[None, :, None], (1, 2, 2))


def velocity_of(model, i: types.SimpleNamespace, rows: torch.Tensor, timestep: torch.Tensor, step: int, dtype: torch.dtype):
    """One evaluation as the denoise step calls it (`MiniMaxH3ImageLoopDenoiser`): every row at one timestep (no
    reference), the step's PDD head; the velocity `[24, h, w]` in float32."""
    out = model(hidden_states=rows[None].to(dtype), encoder_hidden_states=i.text[None].to(dtype), timestep=timestep,
                timestep_indices=torch.zeros(i.positions.shape[0], dtype=torch.long), token_tags=i.tags,
                position_ids=i.positions, image_indices=i.image_indices, text_indices=i.text_indices, pdd_step_index=step,
                return_dict=False)[0]
    return unpatchify(out[0].float(), i.lh, i.lw)


def scheduler(sigmas: list[float] | None = None):
    """The published scheduler (`scheduler/scheduler_config.json`: the Euler update along the velocity), set as the
    modular pipeline sets it: each σ of `pdd_sigmas` through its float32 timestep 1 − σ and back. `sigmas`: the
    int8 stack's file's (its metadata) unless given (the publisher's `pdd_config.json`, `PublisherWeights.sigmas`)."""
    import json
    from diffusers import MiniMaxH3Scheduler
    snap = common.snapshot(REPOSITORY, [], files=["scheduler/scheduler_config.json"])
    s = MiniMaxH3Scheduler.from_config(json.loads((snap / "scheduler" / "scheduler_config.json").read_text()))
    if sigmas is None:
        f, _ = dit_file()
        sigmas = json.loads(f.metadata()["config"])["transformer"]["pdd_sigmas"]
    timesteps = torch.tensor([1.0 - sigma for sigma in sigmas[:-1]], dtype=torch.float32)
    s.set_timesteps(sigmas=torch.cat([1.0 - timesteps, torch.zeros(1)]))
    s.set_begin_index(0)
    return s


def evaluate_dit(model, size: str, dtype: torch.dtype) -> tuple[dict, dict]:
    """**One evaluation at step 0 (σ = 1)**, as the modular pipeline's denoise step calls the transformer: the noise of
    `SEED` patchified, the text golden's hidden_states[50], `[text | image]` packed by `build_image_packed_sequence`,
    t = 1 − σ, the step's head. Returns the payload (inputs, `model_out` `[24, h, w]`, the boundaries) and its manifest."""
    i = dit_inputs(size)
    text, noise, rows, lh, lw, name, T = i.text, i.noise, i.rows, i.lh, i.lw, i.name, i.text.shape[0]
    positions, tags, image_indices, text_indices = i.positions, i.tags, i.image_indices, i.text_indices
    sigma = 1.0
    timestep = torch.tensor([1.0 - sigma], dtype=torch.float64).float()
    taps = {}

    def keep(name, pick=lambda o: o):
        def hook(_m, _i, o):
            taps[name] = pick(o)[0].float().clone()
        return hook
    model.proj_in.register_forward_hook(keep("img_in_out"))
    model.token_refiner.register_forward_hook(keep("text_in"))
    model.transformer_blocks[0].attn.register_forward_hook(keep("block0_attn_out"))
    model.transformer_blocks[0].ff.register_forward_hook(keep("block0_ff_out"))
    for b in BLOCKS:
        model.transformer_blocks[b].register_forward_hook(keep(f"block{b}_out"))
    velocity = velocity_of(model, i, rows, timestep, 0, dtype)
    # Block 49's modulation at this t, the image's and the text's rows in the engine's order.
    t_emb = model.time_proj(timestep)
    parts = model.transformer_blocks[49].adaln_proj.projection(t_emb)     # six [3, d]: modality 0, 1, 2
    order = {"s1": (1, True), "t1": (0, False), "g1": (2, False), "s2": (4, True), "t2": (3, False), "g2": (5, False)}
    modulation = torch.stack([parts[order[g][0]][m] + (1.0 if order[g][1] else 0.0) for g in order for m in (0, 1)])
    payload = {"latent_in": noise[0, :, 0].clone(), "timestep": timestep, "model_out": velocity,
               "block49_modulation": modulation.float(), **taps}
    for k, v in payload.items():
        print(f"  {k}: {list(v.shape)} rms {float(v.double().pow(2).mean().sqrt()):.4f}")
    return payload, {"size": name, "sigma": sigma, "seed": SEED, "text_rows": T, "pdd_step_index": 0, "gains": GAINS,
                     "input": "goldens-h3-image-text-compact hidden", **model.recipe, "dequantized": model.published.describe()}


def stage_dit(size: str):
    """The int8 stack's reference: diffusers in float32 on the dequantized int8 weights -> goldens-h3-image-dit-compact-<size>."""
    model, _ = load_dit(torch.float32)
    payload, manifest = evaluate_dit(model, size, torch.float32)
    write(f"goldens-h3-image-dit-compact-{common.parse_size(size)[2]}", payload, {**manifest, "dtype": "float32"})


def stage_dit_lora(size: str, lora: Path):
    """`dit` with a user's LoRA merged into the float32 dequantized weights, strength 1, on the `dit` golden's own inputs
    (`read_lora`, `LoraMerged`); then what the LoRA moves against the DiT alone (the `dit` golden), per latent plane: the
    golden discriminates only if that gap is far above the engine's error on the DiT alone."""
    import hashlib
    if not lora.is_file():
        raise SystemExit(f"{lora}: no such file")
    digest = hashlib.sha256(lora.read_bytes()).hexdigest()
    pairs = read_lora(lora)
    ranks = sorted({a.shape[0] for a, _ in pairs.values()})
    print(f"  {lora.name}: {len(pairs)} map modules, ranks {ranks}")
    model, _ = load_dit(torch.float32, lora=pairs)
    payload, manifest = evaluate_dit(model, size, torch.float32)
    merged = model.published.merged
    assert merged == set(model.published.factors), f"{len(set(model.published.factors) - merged)} LoRA modules never read"
    name = common.parse_size(size)[2]
    moved = {}
    base_path = OUT / f"goldens-h3-image-dit-compact-{name}.safetensors"
    if base_path.is_file():
        base = common.read_golden(OUT, f"goldens-h3-image-dit-compact-{name}", f"h3-image.py dit --size {size}")
        for key in ("text_in", "block0_out", "block49_out", "model_out"):
            x, y = payload[key].double(), base[key].double()
            moved[key] = float((x - y).norm() / y.norm())
            print(f"  the LoRA moves {key}: |d|/|alone| = {moved[key]:.3e}")
    write(f"goldens-h3-image-dit-lora-user-{name}", payload,
          {**manifest, "dtype": "float32", "user_lora": lora.name, "user_lora_sha256": digest, "user_lora_ranks": ranks,
           "user_lora_weight": 1.0, "user_lora_modules": len(pairs), "user_vs_alone": moved,
           "lora_converter": "diffusers 0.43 _convert_non_diffusers_minimax_h3_lora_to_diffusers"})


class LoraBeside:
    """One linear's forward, then PEFT's `lora_B(lora_A(x))` beside it in the module's dtype (bfloat16), the scale folded
    by the converter: what a LoRA adds to a layer whose weight it leaves as published (an int8 one's codes)."""

    def __init__(self, forward, a: torch.Tensor, b: torch.Tensor):
        self.forward, self.a, self.b = forward, a, b

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x) + (x @ self.a.to(x.dtype).T) @ self.b.to(x.dtype).T


def stage_dit_lora_w8a8(size: str, lora: Path):
    """The bar of `dit-lora`: `dit-w8a8` (ComfyUI's int8 products on the published codes, bfloat16 elsewhere) with the
    user's LoRA beside each product it adapts (`LoraBeside`), on the same inputs -> witness-w8a8-h3-image-dit-lora-user-<size>."""
    import hashlib
    if not lora.is_file():
        raise SystemExit(f"{lora}: no such file")
    pairs = read_lora(lora)
    model, _ = load_dit(torch.bfloat16)
    products = quantized.Int8Products(model, model.published)
    adapted = 0
    for name, m in model.named_modules():
        if name in pairs:
            assert isinstance(m, torch.nn.Linear), name
            a, b = pairs[name]
            m.forward = LoraBeside(m.forward, a, b)
            adapted += 1
    assert adapted == len(pairs), f"{len(pairs) - adapted} LoRA modules without a linear"
    payload, manifest = evaluate_dit(model, size, torch.bfloat16)
    assert products.calls == len(products.layers), (products.calls, len(products.layers))
    write(f"witness-w8a8-h3-image-dit-lora-user-{common.parse_size(size)[2]}",
          {k: v for k, v in payload.items() if k not in ("latent_in", "timestep")},
          {**manifest, "dtype": "bfloat16", "int8": products.describe(), "user_lora": lora.name,
           "user_lora_sha256": hashlib.sha256(lora.read_bytes()).hexdigest(), "user_lora_modules": adapted,
           "lora": "beside each product in bfloat16 (PEFT's), the codes untouched"})


def stage_dit_w8a8(size: str):
    """The int8 stack's bar: the same in bfloat16, every int8 layer computed by ComfyUI's default int8 product
    (`quantized.Int8Products`), the curve form's rows rounded to bf16 as ComfyUI rounds them -> witness-w8a8-…"""
    model, _ = load_dit(torch.bfloat16)
    products = quantized.Int8Products(model, model.published)
    payload, manifest = evaluate_dit(model, size, torch.bfloat16)
    assert products.calls == len(products.layers), (products.calls, len(products.layers))
    write(f"witness-w8a8-h3-image-dit-compact-{common.parse_size(size)[2]}",
          {k: v for k, v in payload.items() if k not in ("latent_in", "timestep")},
          {**manifest, "dtype": "bfloat16", "int8": products.describe()})


def stage_trajectory(size: str):
    """**The six steps in float32** on the dequantized int8 weights, as the modular pipeline runs them: the noise of
    `SEED`, each step's velocity (its PDD head, t = 1 − σ), the published scheduler's update. Writes
    `goldens-h3-image-trajectory-compact-<size>`: `latent_init`, `sigmas`, `velocity_<i>`, `latent_<i+1>`,
    `latent_final`, all planar `[24, h, w]`."""
    model, _ = load_dit(torch.float32)
    i = dit_inputs(size)
    payload = six_steps(model, i)
    write(f"goldens-h3-image-trajectory-compact-{i.name}", payload,
          {"size": i.name, "seed": SEED, "steps": len(payload["sigmas"]) - 1, "dtype": "float32", **model.recipe,
           "dequantized": model.published.describe(), "input": "goldens-h3-image-text-compact hidden"})


def six_steps(model, i: types.SimpleNamespace, sigmas: list[float] | None = None) -> dict:
    """The noise of `SEED` through the six steps, the published scheduler's update (`scheduler(sigmas)`)."""
    sched = scheduler(sigmas)
    latent = i.noise[0, :, 0].clone()
    payload = {"latent_init": latent.clone(), "sigmas": sched.sigmas.float().clone()}
    for step, t in enumerate(sched.timesteps):
        v = velocity_of(model, i, patchified(latent), t.reshape(1).float(), step, torch.float32)
        latent = sched.step(v, t, latent, return_dict=False)[0]
        payload[f"velocity_{step}"], payload[f"latent_{step + 1}"] = v.clone(), latent.clone()
        print(f"  step {step}: sigma {float(sched.sigmas[step]):.6f}, velocity rms {float(v.pow(2).mean().sqrt()):.4f}", flush=True)
    payload["latent_final"] = latent.clone()
    return payload


def stage_trajectory_w8a8(size: str):
    """**Each step in W8A8 from the reference's own latent at that step** (the int8 stack's bar, as `dit-w8a8`): bfloat16,
    every int8 layer by ComfyUI's default int8 product, the timestep in float32 as the pipeline passes it ->
    `witness-w8a8-h3-image-trajectory-compact-<size>`: `velocity_0` … `velocity_5`."""
    i = dit_inputs(size)
    reference = common.read_golden(OUT, f"goldens-h3-image-trajectory-compact-{i.name}", f"h3-image.py trajectory --size {size}")
    model, _ = load_dit(torch.bfloat16)
    products, sched = quantized.Int8Products(model, model.published), scheduler()
    out = {}
    for step, t in enumerate(sched.timesteps):
        latent = reference["latent_init" if step == 0 else f"latent_{step}"]
        out[f"velocity_{step}"] = velocity_of(model, i, patchified(latent), t.reshape(1).float(), step, torch.bfloat16)
        got, exact = out[f"velocity_{step}"].reshape(24, -1).double(), reference[f"velocity_{step}"].reshape(24, -1).double()
        errors = (got - exact).norm(dim=1) / exact.norm(dim=1)
        worst, median = float(errors.max()), float(errors.median())
        print(f"  step {step}: W8A8 vs float32 - worst plane {worst:.3e}, median {median:.3e}", flush=True)
    write(f"witness-w8a8-h3-image-trajectory-compact-{i.name}", out,
          {"size": i.name, "dtype": "bfloat16", "int8": products.describe(), "inputs": f"goldens-h3-image-trajectory-compact-{i.name}"})


# ------------------------------------------------------------------ the VAE's decoder

#: diffusers' converter of the original MiniMax-H3 checkpoints, in its repository's `scripts/`, not in the wheel: the
#: publisher's `vae/` keeps the original keys, and this is how diffusers maps them onto `AutoencoderKLMiniMaxH3Image`.
#: Read, not run: `vae_key` transcribes its `convert_video_vae_key` (with `reorder_interleaved_qkv`), `VAE_CONFIG` its
#: `MINIMAX_H3_IMAGE_VAE_CONFIG`; the file's sha256 goes into the golden's manifest.
DIFFUSERS_CONVERTER = dict(repo="huggingface/diffusers", ref="v0.43.0", file="scripts/convert_minimax_h3_to_diffusers.py",
                           sha256="60df79bb8e8fe08a8f87032872dae74e71bd267bbe502bf4674ca9971cee1fdf")
VAE_CONFIG = dict(in_channels=3, out_channels=3, latent_channels=24, block_out_channels=[128, 256, 256, 512, 512, 1024],
                  layers_per_block=2, spatial_downsample_factors=[2, 2, 2, 2, 1, 1], temporal_downsample_factors=[1, 2, 2, 1, 1, 1],
                  norm_num_groups=32, norm_eps=1e-06, spatial_padding_mode="reflect", decoder_num_layers=24,
                  decoder_num_attention_heads=16, decoder_attention_head_dim=64, decoder_num_register_tokens=4,
                  decoder_ffn_mult=4, decoder_rope_theta=100.0, decoder_rope_dim_ratio=0.5, decoder_norm_eps=1e-05)
#: The pipeline's `pixel_mean` and `pixel_std` (`MiniMaxH3ImageModularPipeline`): ImageNet's.
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def vae_key(key: str, tensor: torch.Tensor, heads: int = VAE_CONFIG["decoder_num_attention_heads"]) -> list[tuple[str, torch.Tensor]]:
    """One original key to the diffusers key(s) it maps to (`convert_video_vae_key`): `decoder.mask_token` dropped (the
    masked-autoencoding objective's, never read); `attn.to_qkv`, laid head by head `[q k v]`, split into `to_q`, `to_k`,
    `to_v`; `x_embedder` -> `proj_in`, `attn.to_out` -> `attn.to_out.0`, `ff.w1` -> `ff.net.0.proj` with its halves
    `[gate; up]` swapped (diffusers' SwiGLU reads `[up; gate]`), `ff.w2` -> `ff.net.2`; the encoder's CompVis names onto
    diffusers'. `heads`: the decoder's (16 here, 32 in the video's VAE, whose keys the same converter maps)."""
    if key == "decoder.mask_token":
        return []
    dim = VAE_CONFIG["decoder_attention_head_dim"]
    if ".attn.to_qkv." in key:
        q, k, v = tensor.reshape(heads, 3 * dim, *tensor.shape[1:]).split(dim, dim=1)
        prefix, suffix = key.split(".attn.to_qkv.")
        return [(f"{prefix}.attn.{name}.{suffix}", t.reshape(heads * dim, *tensor.shape[1:]).contiguous())
                for name, t in (("to_q", q), ("to_k", k), ("to_v", v))]
    target = key
    if target.startswith("encoder.down."):
        level, rest = target.removeprefix("encoder.down.").split(".", 1)
        rest = rest.replace("block.", "resnets.", 1).replace("nin_shortcut.", "conv_shortcut.", 1).replace("downsample.", "downsamplers.0.", 1)
        target = f"encoder.down_blocks.{level}.{rest}"
    for old, new in (("decoder.x_embedder.", "decoder.proj_in."), (".attn.to_out.", ".attn.to_out.0."),
                     (".ff.w1.", ".ff.net.0.proj."), (".ff.w2.", ".ff.net.2.")):
        target = target.replace(old, new)
    if ".ff.w1." in key:
        gate, up = tensor.chunk(2, dim=0)
        return [(target, torch.cat([up, gate], dim=0).contiguous())]
    return [(target, tensor)]


def load_vae(dtype: torch.dtype):
    """**The publisher's VAE** (`vae/`, the original keys), each key mapped as diffusers' converter maps it (`vae_key`),
    into `AutoencoderKLMiniMaxH3Image` configured as its `convert_image_vae` configures it, every key loaded (strict). Tiling on,
    as published (256 px, overlap at least 64, linear blend). In bfloat16, the modules `_keep_in_fp32_modules` names stay
    float32, as `from_pretrained(torch_dtype=torch.bfloat16)` keeps them (`model_loading_utils`: a name among a
    parameter's dotted parts)."""
    import json
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import AutoencoderKLMiniMaxH3Image
    from safetensors import safe_open
    root = common.snapshot(REPOSITORY, ["vae"])
    source = json.loads((root / "vae" / "config.json").read_text())
    config = dict(VAE_CONFIG, latents_mean=source["latents_mean"], latents_std=source["latents_std"])
    state = {}
    with safe_open(str(root / "vae" / "diffusion_pytorch_model.safetensors"), framework="pt") as f:
        for key in f.keys():
            state.update(vae_key(key, f.get_tensor(key)))
    model = AutoencoderKLMiniMaxH3Image(**config)
    model.load_state_dict(state, strict=True)
    if dtype == torch.bfloat16:
        keep = model._keep_in_fp32_modules
        for name, parameter in model.named_parameters():
            parameter.data = parameter.data.to(torch.float32 if any(m in name.split(".") for m in keep) else dtype)
    else:
        model.to(dtype)
    assert model.use_tiling and model.tile_sample_min_height == 256 and model.tile_sample_min_overlap_height == 64
    return model.eval(), {"vae": {"repo": REPOSITORY, "revision": common.REVISIONS[REPOSITORY], "folder": "vae"},
                          "converter": {k: DIFFUSERS_CONVERTER[k] for k in ("repo", "ref", "file", "sha256")}}


def vae_latent(size: str) -> tuple[torch.Tensor, str]:
    """The 512² trajectory's final latent `[24, 32, 32]`, repeated over the latent grid of `size` (`H/16 × W/16`): a
    latent the DiT made, at any size the tiles reach. Returns it and the size's name."""
    height, width, name = common.parse_size(size)
    lh, lw = height // 16, width // 16
    final = common.read_golden(OUT, "goldens-h3-image-trajectory-compact-512", "h3-image.py trajectory --size 512")["latent_final"]
    side = final.shape[1]
    latent = final.repeat(1, -(-lh // side), -(-lw // side))[:, :lh, :lw].contiguous()
    return latent, name


def decoded(model, latent: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """**The pipeline's decoder step** (`MiniMaxH3ImageDecodeStep`): `latent · std + mean` in float32 (float64 for the
    witness), `vae.decode` (its tiles), then `· pixel_std + pixel_mean`, clamped to [0, 1]: the picture `[3, H, W]` before
    the pipeline's 8-bit truncation."""
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    mean = torch.tensor(model.config.latents_mean, dtype=wide).view(1, -1, 1, 1)
    std = torch.tensor(model.config.latents_std, dtype=wide).view(1, -1, 1, 1)
    image = model.decode(latent[None].to(wide) * std + mean, return_dict=False)[0]
    pixel_mean = torch.tensor(PIXEL_MEAN, dtype=wide).view(1, -1, 1, 1)
    pixel_std = torch.tensor(PIXEL_STD, dtype=wide).view(1, -1, 1, 1)
    return (image.to(wide) * pixel_std + pixel_mean).clamp(0, 1)[0]


def stage_vae(size: str, dtype: torch.dtype):
    """The decoder on `vae_latent(size)`: float32 -> goldens-h3-image-vae-<size> (`latent`, `image`); float64 ->
    witness-h3-image-vae-f64-<size>; bfloat16 -> witness-bf16-h3-image-vae-<size> (`image`)."""
    latent, name = vae_latent(size)
    model, recipe = load_vae(dtype)
    image = decoded(model, latent, dtype)
    print(f"  {name}: latent {list(latent.shape)}, image {list(image.shape)} mean {float(image.double().mean()):.4f}", flush=True)
    stem = {torch.float32: "goldens-h3-image-vae", torch.float64: "witness-h3-image-vae-f64",
            torch.bfloat16: "witness-bf16-h3-image-vae"}[dtype] + f"-{name}"
    payload = {"latent": latent, "image": image.float()} if dtype == torch.float32 else {"image": image.float()}
    write(stem, payload, {"size": name, "dtype": str(dtype).removeprefix("torch."), **recipe,
                          "input": "goldens-h3-image-trajectory-compact-512 latent_final, repeated over the grid"})


#: An edit's references, cut from the 2048² render (any picture would do; the golden keeps its bytes), as (left, top,
#: right, bottom): one whose short edge is within the VAE's bounds, kept at its size, neither side a multiple of 16
#: (the encoder step's crops at the top left, then to whole patches); one under them, resized up to them.
EDIT_KEPT_BOX, EDIT_SMALL_BOX = (300, 200, 1400, 1700), (500, 300, 1100, 1100)


def edit_source():
    """The 2048² render (`goldens-h3-image-render-2048` `image`, in [0, 1]) truncated to 8 bits, a PIL RGB image."""
    from PIL import Image
    image = common.read_golden(OUT, "goldens-h3-image-render-2048", "h3-image.py render --size 2048")["image"]
    pixels = (image.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).contiguous()
    return Image.fromarray(pixels.numpy(), "RGB")


def edit_resized(image):
    """**`MiniMaxH3ImageEditResizeStep`'s two copies of a reference**, by the step's own `bound_short_edge` and the
    pipeline's `VaeImageProcessor(vae_scale_factor=16).resize` (PIL's Lanczos): the VAE's (short edge kept within
    [1024, 2048], else to the nearer bound, both sides to multiples of 32) and the vision's (short edge to 1024)."""
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.modular_pipelines.minimax_h3_image.before_encoder import bound_short_edge
    processor = VaeImageProcessor(vae_scale_factor=16, do_normalize=False)

    def resize(low, high):
        size = bound_short_edge(*image.size, low, high, 32)
        return image if image.size == size else processor.resize(image, height=size[1], width=size[0])
    return resize(1024, 2048), resize(1024, 1024)


def stage_edit_vae(dtype: torch.dtype):
    """**An edit's reference to its condition latent**, `MiniMaxH3ImageEditVaeEncoderStep` step by step on the VAE's own
    `_encode` (the video's encoder on one frame, tiled): the reference cut from the 2048² render (`EDIT_KEPT_BOX`,
    1100 × 1500: kept at its size by the resize step), cropped at the top left to whole VAE cells (1088 × 1488), `/255`
    and ImageNet's scale in float32; the moments `[48, 93, 68]`; the posterior sampled off **the request's generator**
    (`torch.Generator().manual_seed(SEED)`, its first draws), rounded to fp16, cropped to whole patches (`[24, 92, 68]`),
    normalized; checked equal to the published path (`vae.encode(...).latent_dist.sample(generator)`). The small
    reference (`EDIT_SMALL_BOX`, 600 × 800) through the resize step: 1024 × 1376 for the VAE, the same for the vision ->
    `goldens-h3-image-edit-vae` (`source`, `reference`, `small`, `small_vae`, `small_vision` uint8 `[H, W, 3]`,
    `pixels`, `moments`, `latent`). In float64 -> `witness-h3-image-edit-vae-f64`: the moments, and the sample of them on
    the same float32 draws."""
    import numpy as np
    source = edit_source()
    reference, vision = edit_resized(source.crop(EDIT_KEPT_BOX))
    assert reference.size == (1100, 1500) and vision.size == (1024, 1408), f"{reference.size} {vision.size}"
    small = source.crop(EDIT_SMALL_BOX)
    small_vae, small_vision = edit_resized(small)
    assert small_vae.size == (1024, 1376) and small_vision.size == (1024, 1376), f"{small_vae.size} {small_vision.size}"
    model, recipe = load_vae(dtype)
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    raw = torch.from_numpy(np.array(reference)).permute(2, 0, 1)[None]
    raw = raw[..., : raw.shape[-2] // 16 * 16, : raw.shape[-1] // 16 * 16]
    pixel_mean = torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1).to(wide)
    pixel_std = torch.tensor(PIXEL_STD).view(1, -1, 1, 1).to(wide)
    pixels = (raw.to(wide).div(255.0) - pixel_mean) / pixel_std
    moments = model._encode(pixels.to(dtype))
    mean, logvar = moments.chunk(2, dim=1)
    draws = torch.randn(mean.shape, generator=torch.Generator().manual_seed(SEED), dtype=torch.float32)
    sample = (mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * draws.to(dtype)).to(torch.float16).to(wide)
    sample = sample[..., : sample.shape[-2] // 2 * 2, : sample.shape[-1] // 2 * 2]
    latents_mean = torch.tensor(model.config.latents_mean).view(1, -1, 1, 1).to(wide)
    latents_std = torch.tensor(model.config.latents_std).view(1, -1, 1, 1).to(wide)
    latent = ((sample - latents_mean) / latents_std)[0]
    if dtype == torch.float32:
        # The step's own lines (`encoders.py`), on the published `encode`.
        posterior = model.encode(pixels, return_dict=False)[0]
        published = posterior.sample(generator=torch.Generator().manual_seed(SEED)).to(torch.float16).float()
        published = published[..., : published.shape[-2] // 2 * 2, : published.shape[-1] // 2 * 2]
        published = ((published - latents_mean) / latents_std)[0]
        assert torch.equal(published, latent), f"the encoder step differs: {float((published - latent).abs().max())}"
    assert moments.shape == (1, 48, 93, 68) and latent.shape == (24, 92, 68), f"{list(moments.shape)} {list(latent.shape)}"
    print(f"  edit-vae: moments {list(moments.shape)} rms {float(moments.double().pow(2).mean().sqrt()):.4f}, latent "
          f"{list(latent.shape)} rms {float(latent.double().pow(2).mean().sqrt()):.4f}", flush=True)
    payload = {"moments": moments[0].float(), "latent": latent.float()}
    if dtype == torch.float32:
        def b(image):
            return torch.from_numpy(np.array(image))
        payload = {"source": b(source.crop(EDIT_KEPT_BOX)), "reference": b(reference), "small": b(small),
                   "small_vae": b(small_vae), "small_vision": b(small_vision), "pixels": pixels[0].float(), **payload}
    stem = "goldens-h3-image-edit-vae" if dtype == torch.float32 else "witness-h3-image-edit-vae-f64"
    write(stem, payload, {"dtype": str(dtype).removeprefix("torch."), "seed": SEED, **recipe,
                          "source": f"goldens-h3-image-render-2048 image, truncated to 8 bits, crops {EDIT_KEPT_BOX} and {EDIT_SMALL_BOX}",
                          "resize": "bound_short_edge, VaeImageProcessor(vae_scale_factor=16).resize: PIL LANCZOS"})


#: An edit's prompt naming its two references (the publisher's guide: the pictures by `<Picture i>`, the change asked).
EDIT_PROMPT = ("Put the woman of <Picture 1> into the library of <Picture 2>, sitting at a reading table by the window, "
               "the same blazer and earrings, warm afternoon light, a candid editorial photograph.")
#: The language model's layers the edit-text case runs: the deepstack additions end after layer 2.
EDIT_TEXT_LAYERS = 4


def edit_presentation() -> types.SimpleNamespace:
    """**An edit's presentation, by the pipeline's own step** (`MiniMaxH3ImageEditTextEncoderStep.__call__`, its encoder
    replaced by a recorder of what it is handed): the vision copies of the two references (`edit_resized` of the
    `EDIT_KEPT_BOX` and `EDIT_SMALL_BOX` cuts: 1024 × 1408 and 1024 × 1376) through H3-Image's own `Qwen3VLProcessor`
    (`processor/`); for each in order `Picture i: ` (no angle brackets), `<|vision_start|>`, its `<|image_pad|>`,
    `<|vision_end|>`; then `EDIT_PROMPT`; the vision blocks tagged image (0), the rest text (1)."""
    from diffusers.modular_pipelines import PipelineState
    from diffusers.modular_pipelines.minimax_h3_image import encoders
    from diffusers.modular_pipelines.minimax_h3_image.modular_pipeline import MiniMaxH3ImageModularPipeline as Pipeline
    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
    root = common.snapshot(REPOSITORY, ["tokenizer", "processor"])
    tokenizer, processor = Qwen2TokenizerFast.from_pretrained(root / "tokenizer"), Qwen3VLProcessor.from_pretrained(root / "processor")
    source = edit_source()
    visions = [edit_resized(source.crop(box))[1] for box in (EDIT_KEPT_BOX, EDIT_SMALL_BOX)]
    seen = {}

    def recorder(text_encoder, processor, token_ids, vision_inputs, **_):
        seen.update(ids=list(token_ids), vision=vision_inputs)
        return torch.zeros(len(token_ids), 1)
    encoders.get_qwen3vl_prompt_embeds = recorder
    components = types.SimpleNamespace(
        tokenizer=tokenizer, processor=processor, max_sequence_length=Pipeline.max_sequence_length.fget(None),
        text_encoder_layer=Pipeline.text_encoder_layer.fget(None), text_tag=Pipeline.text_tag.fget(None),
        image_tag=Pipeline.image_tag.fget(None), _execution_device=torch.device("cpu"),
        text_encoder=types.SimpleNamespace(dtype=torch.float32))
    state = PipelineState()
    state.set("prompt", EDIT_PROMPT)
    state.set("vision_images", visions)
    encoders.MiniMaxH3ImageEditTextEncoderStep()(components, state)
    ids, grid = seen["ids"], seen["vision"]["image_grid_thw"]
    tags = state.get("text_token_tags").tolist()
    print(f"  {len(ids)} tokens: grids {grid.tolist()}, prompt {len(tokenizer(EDIT_PROMPT, add_special_tokens=False)['input_ids'])}", flush=True)
    return types.SimpleNamespace(ids=ids, tags=tags, grid=grid, pixel_values=seen["vision"]["pixel_values"], visions=visions,
                                 mm=torch.tensor(processor.create_mm_token_type_ids([ids]), dtype=torch.long))


def stage_edit_text(dtype: torch.dtype):
    """**An edit's presentation to the encoder** (`edit_presentation`), the tower alone (its outputs `merged` and
    `deepstack<j>`), then the language model to layer `EDIT_TEXT_LAYERS − 1`. float32: the tower's bf16 weights widened,
    the int8 layers dequantized -> goldens-h3-image-edit-text (`ids`, `tags`, `vision0`, `vision1` uint8 `[H, W, 3]`,
    `pixel_values`, `image_grid_thw`, the outputs); bfloat16 with ComfyUI's int8 products -> witness-w8a8-h3-image-edit-text."""
    import numpy as np
    p = edit_presentation()
    model, published = vision_encoder(dtype)
    products = quantized.Int8Products(model, published) if dtype == torch.bfloat16 else None
    payload = vision_encode(model, p, dtype, tuple(range(EDIT_TEXT_LAYERS)))
    for k, v in payload.items():
        print(f"  {k}: {list(v.shape)} rms {float(v.double().pow(2).mean().sqrt()):.4f}", flush=True)
    manifest = {"prompt": EDIT_PROMPT, "layers": EDIT_TEXT_LAYERS, "weights": published.describe(),
                "vision": "the file's `visual.` tensors, bfloat16 as published", "processor": f"{REPOSITORY} processor/"}
    if dtype == torch.float32:
        payload = {"ids": torch.tensor(p.ids, dtype=torch.int32), "tags": torch.tensor(p.tags, dtype=torch.int32),
                   **{f"vision{i}": torch.from_numpy(np.array(v)) for i, v in enumerate(p.visions)},
                   "pixel_values": p.pixel_values.float(), "image_grid_thw": p.grid.to(torch.int32), **payload}
        write("goldens-h3-image-edit-text", payload, {**manifest, "dtype": "float32"})
    else:
        write("witness-w8a8-h3-image-edit-text", payload, {**manifest, "dtype": "bfloat16", **products.describe()})


#: Cuts whose short edge is 1024 and long one off the multiple of 32 (left, top, right, bottom): the resize step keeps the
#: vision copy as it is, and the processor's `smart_resize` resamples it: 1024 × 1500 up to 1504, 1300 × 1024 up to 1312,
#: 1024 × 1037 down to 1024.
EDIT_VISION_BOXES = [(200, 100, 1224, 1600), (100, 900, 1400, 1924), (500, 200, 1524, 1237)]


def stage_edit_vision():
    """**The processor's own resize** on an edit's vision copies (`edit_resized`, then H3-Image's `Qwen3VLProcessor`
    `image_processor`, one picture per call) -> goldens-h3-image-edit-vision: `cut<i>` uint8 `[H, W, 3]`,
    `pixel_values<i>`, `grid<i>`."""
    import numpy as np
    from transformers import Qwen3VLProcessor
    processor = Qwen3VLProcessor.from_pretrained(common.snapshot(REPOSITORY, ["processor"]) / "processor").image_processor
    source, payload = edit_source(), {}
    for i, box in enumerate(EDIT_VISION_BOXES):
        cut = source.crop(box)
        vision = edit_resized(cut)[1]
        assert vision.size == cut.size, f"cut {i}: the resize step changed {cut.size} to {vision.size}"
        out = processor(images=[vision], return_tensors="pt")
        payload.update({f"cut{i}": torch.from_numpy(np.array(cut)), f"pixel_values{i}": out["pixel_values"].float(),
                        f"grid{i}": out["image_grid_thw"].to(torch.int32)})
        print(f"  cut {i} {cut.size}: grid {out['image_grid_thw'][0].tolist()}", flush=True)
    write("goldens-h3-image-edit-vision", payload, {"boxes": EDIT_VISION_BOXES, "processor": f"{REPOSITORY} processor/",
                                                     "resample": "torch.nn.functional.interpolate bicubic antialias, uint8"})


#: The edit cases' seed: not the keyframe's 42, so that a reference sampled off a generator of its own would show.
EDIT_SEED = 3001
#: The modulation rows of an edit, the references' as the engine's condition stream.
EDIT_GAINS = [f"{g}_{m}" for g in ("s1", "t1", "g1", "s2", "t2", "g2") for m in ("image", "text", "condition")]


def stage_edit_dit(size: str):
    """**An edit's evaluation at step 0 (σ = 1)**, as the modular pipeline prepares it (`MiniMaxH3ImageEditCoreDenoiseStep`),
    in float32 on the dequantized int8 weights. The two references' VAE copies (`EDIT_KEPT_BOX`, kept at 1100 × 1500;
    `EDIT_SMALL_BOX`, resized to 1024 × 1376) encoded as `MiniMaxH3ImageEditVaeEncoderStep` does, their posteriors sampled
    in turn off the request's generator (`EDIT_SEED`); the presentation (`edit_presentation`) to hidden_states[50]; the
    layout `[text | references | image]` (`build_image_packed_sequence`: a clock slot each, its own grid); the image's
    noise off the same generator, then a noise per reference (`MiniMaxH3ImagePrepareLatentsStep`, `…EditPrepareLatentsStep`);
    the references noised to 0.999 (`scale_noise`), held there (`MiniMaxH3ImageSetTimestepsStep`'s row plan); the
    transformer as the loop calls it; the generated rows' `model_out` -> goldens-h3-image-dit-edit-compact-<size>:
    `moments<i>`, `reference<i>` (sampled, cut to patches, normalized), `latent_in`, `reference_noise<i>`,
    `condition_in<i>`, `positions` (float64), `hidden`, `tags` (the text's), the boundaries in the reference's rows."""
    import gc
    import numpy as np
    from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence, patchify_video_latents
    from diffusers.utils.torch_utils import randn_tensor
    height, width, name = common.parse_size(size)
    lh, lw = height // 16, width // 16
    source = edit_source()
    copies = [edit_resized(source.crop(box))[0] for box in (EDIT_KEPT_BOX, EDIT_SMALL_BOX)]
    vae, recipe_vae = load_vae(torch.float32)
    generator = torch.Generator().manual_seed(EDIT_SEED)
    latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1)
    pixel_mean, pixel_std = torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1), torch.tensor(PIXEL_STD).view(1, -1, 1, 1)
    payload, references = {}, []
    for k, image in enumerate(copies):
        # `MiniMaxH3ImageEditVaeEncoderStep`'s lines, the request's generator.
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]
        pixels = pixels[..., : pixels.shape[-2] // 16 * 16, : pixels.shape[-1] // 16 * 16]
        pixels = (pixels.to(torch.float32).div(255.0) - pixel_mean) / pixel_std
        posterior = vae.encode(pixels, return_dict=False)[0]
        latent = posterior.sample(generator=generator).to(torch.float16).float()
        latent = latent[..., : latent.shape[-2] // 2 * 2, : latent.shape[-1] // 2 * 2]
        latent = (latent - latents_mean) / latents_std
        payload[f"moments{k}"] = posterior.parameters[0].float().clone()
        payload[f"reference{k}"] = latent[0].clone()
        references.append(latent)
    del vae
    gc.collect()
    p = edit_presentation()
    encoder, published = vision_encoder(torch.float32)
    hidden = vision_encode(encoder, p, torch.float32, (TEXT_LAYER - 1,))[f"layer{TEXT_LAYER - 1}_out"]
    del encoder
    gc.collect()
    tags = torch.tensor(p.tags, dtype=torch.long)
    grids = [tuple(r.shape[-2:]) for r in references]
    positions, row_tags, image_indices, text_indices, num_reference_rows = build_image_packed_sequence(tags, grids, lh, lw, (1, 2, 2), image_tag=0)
    noise = randn_tensor((1, 24, 1, lh, lw), generator=generator, dtype=torch.float32)
    sched = scheduler()
    conditions = []
    for k, latent in enumerate(references):
        reference_noise = randn_tensor(latent.shape, generator=generator, dtype=torch.float32)
        noised = sched.scale_noise(latent, torch.tensor(0.999), reference_noise)
        payload[f"reference_noise{k}"] = reference_noise[0].clone()
        payload[f"condition_in{k}"] = noised[0].clone()
        conditions.append(patchify_video_latents(noised[:, :, None], (1, 2, 2)))
    rows = torch.cat(conditions + [patchify_video_latents(noise, (1, 2, 2))])
    assert sum(c.shape[0] for c in conditions) == num_reference_rows
    # `MiniMaxH3ImageSetTimestepsStep` at step 0: t = 1 − σ₀ through float32, the references at 0.999.
    timestep = torch.tensor([1.0 - 1.0], dtype=torch.float32)
    row_timesteps = torch.full((positions.shape[0],), float(timestep[0]), dtype=torch.float32)
    row_timesteps[image_indices[:num_reference_rows]] = 0.999
    unique, indices = torch.unique(row_timesteps, sorted=True, return_inverse=True)
    model, _ = load_dit(torch.float32)
    taps = {}

    def keep(tap, pick=lambda o: o):
        def hook(_m, _i, o):
            taps[tap] = pick(o)[0].float().clone()
        return hook
    model.proj_in.register_forward_hook(keep("img_in_out"))
    model.token_refiner.register_forward_hook(keep("text_in"))
    model.transformer_blocks[0].attn.register_forward_hook(keep("block0_attn_out"))
    model.transformer_blocks[0].ff.register_forward_hook(keep("block0_ff_out"))
    for b in BLOCKS:
        model.transformer_blocks[b].register_forward_hook(keep(f"block{b}_out"))
    out = model(hidden_states=rows[None], encoder_hidden_states=hidden[None], timestep=unique, timestep_indices=indices,
                token_tags=row_tags, position_ids=positions, image_indices=image_indices, text_indices=text_indices,
                pdd_step_index=0, return_dict=False)[0]
    velocity = unpatchify(out[0, num_reference_rows:].float(), lh, lw)
    # Block 49's modulation: the image's and the text's rows at t, the references' (image) at 0.999, the engine's order.
    order = {"s1": (1, True), "t1": (0, False), "g1": (2, False), "s2": (4, True), "t2": (3, False), "g2": (5, False)}
    at = {t: model.transformer_blocks[49].adaln_proj.projection(model.time_proj(torch.tensor([t], dtype=torch.float32)))
          for t in (float(timestep[0]), 0.999)}
    modulation = torch.stack([at[t][order[g][0]][m] + (1.0 if order[g][1] else 0.0) for g in order
                              for t, m in ((float(timestep[0]), 0), (float(timestep[0]), 1), (0.999, 0))])
    payload.update({"latent_in": noise[0, :, 0].clone(), "positions": positions.clone(), "hidden": hidden.clone(),
                    "tags": tags.to(torch.int32), "model_out": velocity, "block49_modulation": modulation.float(), **taps})
    for k, v in payload.items():
        print(f"  {k}: {list(v.shape)} rms {float(v.double().pow(2).mean().sqrt()):.4f}", flush=True)
    write(f"goldens-h3-image-dit-edit-compact-{name}", payload,
          {"size": name, "sigma": 1.0, "seed": EDIT_SEED, "text_rows": hidden.shape[0], "reference_rows": num_reference_rows,
           "reference_grids": [list(g) for g in grids], "pdd_step_index": 0, "gains": EDIT_GAINS, "prompt": EDIT_PROMPT,
           "dtype": "float32", **model.recipe, "dequantized": model.published.describe(), "text_weights": published.describe(), **recipe_vae})


def stage_edit_dit_w8a8(size: str):
    """The int8 stack's bar for `dit-edit`: the f32 golden's text, tags, noise and noised references, the same evaluation in
    bfloat16, every int8 layer by ComfyUI's default int8 product -> witness-w8a8-h3-image-dit-edit-compact-<size>."""
    from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence, patchify_video_latents
    height, width, name = common.parse_size(size)
    lh, lw = height // 16, width // 16
    g = common.read_golden(OUT, f"goldens-h3-image-dit-edit-compact-{name}", f"h3-image.py dit-edit --size {size}")
    conditions = [g[f"condition_in{k}"] for k in range(2)]
    grids = [tuple(c.shape[-2:]) for c in conditions]
    positions, row_tags, image_indices, text_indices, num_reference_rows = build_image_packed_sequence(
        g["tags"].long(), grids, lh, lw, (1, 2, 2), image_tag=0)
    rows = torch.cat([patchify_video_latents(c[None, :, None], (1, 2, 2)) for c in conditions]
                     + [patchify_video_latents(g["latent_in"][None, :, None], (1, 2, 2))])
    row_timesteps = torch.zeros(positions.shape[0], dtype=torch.float32)
    row_timesteps[image_indices[:num_reference_rows]] = 0.999
    unique, indices = torch.unique(row_timesteps, sorted=True, return_inverse=True)
    model, _ = load_dit(torch.bfloat16)
    products = quantized.Int8Products(model, model.published)
    taps = {}

    def keep(tap, pick=lambda o: o):
        def hook(_m, _i, o):
            taps[tap] = pick(o)[0].float().clone()
        return hook
    model.proj_in.register_forward_hook(keep("img_in_out"))
    model.token_refiner.register_forward_hook(keep("text_in"))
    model.transformer_blocks[0].attn.register_forward_hook(keep("block0_attn_out"))
    model.transformer_blocks[0].ff.register_forward_hook(keep("block0_ff_out"))
    for b in BLOCKS:
        model.transformer_blocks[b].register_forward_hook(keep(f"block{b}_out"))
    out = model(hidden_states=rows[None].to(torch.bfloat16), encoder_hidden_states=g["hidden"][None].to(torch.bfloat16),
                timestep=unique, timestep_indices=indices, token_tags=row_tags, position_ids=positions,
                image_indices=image_indices, text_indices=text_indices, pdd_step_index=0, return_dict=False)[0]
    assert products.calls == len(products.layers), (products.calls, len(products.layers))
    payload = {"model_out": unpatchify(out[0, num_reference_rows:].float(), lh, lw), **taps}
    write(f"witness-w8a8-h3-image-dit-edit-compact-{name}", payload,
          {"size": name, "dtype": "bfloat16", "int8": products.describe(), "input": f"goldens-h3-image-dit-edit-compact-{name}"})


def stage_render(size: str, publisher: bool = False):
    """**The render, end to end in float32 on the dequantized int8 weights**: `RENDER_PROMPT` through the pipeline's
    tokenizer step, Qwen3-VL-32B to hidden_states[50], the six steps at that size, the decoder tiled as published ->
    goldens-h3-image-render-<size> (`ids`, `latent_final`, `image` `[3, H, W]` in [0, 1] before the 8-bit truncation).

    `publisher`: the same render, the same text (the int8 stack's encoder), the same noise and decoder, the DiT alone the
    publisher's own (`load_publisher_dit`) -> witness-publisher-h3-image-render-<size>, and its picture beside it in
    8 bits (`.png`): what the int8 stack's two departures from the published DiT, the pruned modulation and the int8
    codes, change in the picture, against goldens-h3-image-render-<size>."""
    import gc
    ids_of, _ = pipeline_ids()
    ids, _ = ids_of(RENDER_PROMPT)
    print(f"  prompt: {len(ids)} tokens", flush=True)
    encoder, published = load_text_encoder(torch.float32)
    text = encode(encoder, ids)["hidden"]
    del encoder
    gc.collect()
    model = load_publisher_dit(torch.float32) if publisher else load_dit(torch.float32)[0]
    i = dit_inputs(size, text)
    latent = six_steps(model, i, model.published.sigmas if publisher else None)["latent_final"]
    recipe_dit, dequantized = model.recipe, model.published.describe()
    del model
    gc.collect()
    vae, recipe = load_vae(torch.float32)
    image = decoded(vae, latent, torch.float32)
    print(f"  {i.name}: latent {list(latent.shape)}, image {list(image.shape)} mean {float(image.double().mean()):.4f}", flush=True)
    stem = f"{'witness-publisher' if publisher else 'goldens'}-h3-image-render-{i.name}"
    write(stem, {"ids": torch.tensor(ids, dtype=torch.int32), "latent_final": latent, "image": image.float()},
          {"size": i.name, "seed": SEED, "prompt": RENDER_PROMPT, "tokens": len(ids), "dtype": "float32", **recipe, "dit": recipe_dit,
           "text_weights": published.describe(), ("weights" if publisher else "dequantized"): dequantized})
    if publisher:
        # Both pictures in 8 bits, to be judged side by side: this one and the int8 stack's reference of the same render.
        from PIL import Image
        reference = f"goldens-h3-image-render-{i.name}"
        pictures = {stem: image, reference: common.read_golden(OUT, reference, f"h3-image.py render --size {size}")["image"]}
        for name, picture in pictures.items():
            pixels = (picture.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).contiguous()
            Image.fromarray(pixels.numpy(), "RGB").save(OUT / f"{name}.png")
            print(f"-> {OUT / name}.png", flush=True)


# ------------------------------------------------------------------ the publisher's own DiT

#: Where the pinned converter is kept, beside the frozen ComfyUI files (`quantized.COMFY_DIR`'s parent, out of git).
CONVERTER_DIR = Path(quantized.COMFY_DIR).parent / f"diffusers-{DIFFUSERS_CONVERTER['ref']}"


def diffusers_converter():
    """**diffusers' own converter of the original checkpoints** (`DIFFUSERS_CONVERTER`, its sha256 checked), imported as
    a module: the reference code maps the publisher's keys, as the VAE's `vae_key` transcribes it for the decoder.
    Fetched once from its pinned tag; it imports diffusers' audio VAE, which this environment carries."""
    import hashlib
    import importlib.util
    import os
    import urllib.request
    path = CONVERTER_DIR / DIFFUSERS_CONVERTER["file"]
    if not path.exists():
        url = f"https://raw.githubusercontent.com/{DIFFUSERS_CONVERTER['repo']}/{DIFFUSERS_CONVERTER['ref']}/{DIFFUSERS_CONVERTER['file']}"
        with urllib.request.urlopen(urllib.request.Request(url), timeout=120) as r:
            data = r.read()
        os.makedirs(path.parent, exist_ok=True)
        path.write_bytes(data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DIFFUSERS_CONVERTER["sha256"]:
        raise SystemExit(f"{path}: sha256 {digest}, pinned {DIFFUSERS_CONVERTER['sha256']}")
    spec = importlib.util.spec_from_file_location("convert_minimax_h3_to_diffusers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PublisherWeights:
    """**The publisher's DiT** (`transformer/`: bfloat16, its time embedder, patch projection and heads float32; the
    per-step heads of `pdd_fused_heads.safetensors`), never installed by the app: each block's full modulation
    projection (`adaln_proj`, 2688 → 96768) where the int8 stack's pruned file has a rank-8 curve of the time embedding
    (`adaln_t_table`, 1025 rows interpolated) and its 8 → 96768 projection. Read key by key and mapped onto diffusers'
    names by the converter's own functions, as its shard streamer applies them (`convert_transformer`: the raw
    per-head-interleaved QKV reordered by `reorder_interleaved_qkv`, then `convert_transformer_key`; the heads by
    `convert_pdd_heads`), each source's dtype checked as it checks it. Widened on read, as `common.Checkpoint`."""

    def __init__(self):
        import json
        self.converter = diffusers_converter()
        self.config = self.converter.MINIMAX_H3_IMAGE_TRANSFORMER_CONFIG
        root = common.snapshot(REPOSITORY, ["transformer"], files=["model_index.json", "pdd_config.json", "pdd_fused_heads.safetensors"])
        self.source = common.Checkpoint(root / "transformer", "model.safetensors.index.json")
        plan = self.converter.get_transformer_key_plan(self.config)
        if set(plan) != set(self.source.keys):
            missing, extra = sorted(set(plan) - set(self.source.keys)), sorted(set(self.source.keys) - set(plan))
            raise SystemExit(f"publisher's keys: {len(missing)} planned but absent {missing[:4]}, {len(extra)} unplanned {extra[:4]}")
        self.origin = {target: source for source, targets in plan.items() for target, _ in targets}
        self.heads = self.converter.convert_pdd_heads(str(root), self.config)
        self.sigmas = json.loads((root / "pdd_config.json").read_text())["sigmas"]
        self.keys = [*self.origin, *self.heads]

    def converted(self, source: str) -> dict:
        """The diffusers tensors one source key gives, in their published dtype."""
        c = self.converter
        t = self.source.raw(source)
        expected = torch.float32 if source.startswith(c.MINIMAX_H3_FP32_SOURCE_PREFIXES) else torch.bfloat16
        if t.dtype != expected:
            raise SystemExit(f"{source}: {t.dtype}, the converter expects {expected}")
        if source.endswith(".attn.qkv_proj.weight"):
            t = c.reorder_interleaved_qkv(t, self.config["num_attention_heads"], self.config["attention_head_dim"])
        return dict(c.convert_transformer_key(source, t, self.config))

    def tensor(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        t = self.heads[key] if key in self.heads else self.converted(self.origin[key])[key]
        return t.to(dtype)

    def under(self, prefix: str, dtype: torch.dtype) -> dict:
        """Every tensor below `prefix`, keyed relative to it, each freshly allocated (`common.Streamed`)."""
        n, out = len(prefix), {}
        for source in sorted({self.origin[k] for k in self.origin if k.startswith(prefix)}):
            out.update({k[n:]: v.to(dtype) for k, v in self.converted(source).items() if k.startswith(prefix)})
        return out

    def describe(self) -> dict:
        return {"repository": REPOSITORY, "revision": common.REVISIONS[REPOSITORY], "folder": "transformer",
                "heads": "pdd_fused_heads.safetensors", "converter": {k: DIFFUSERS_CONVERTER[k] for k in ("repo", "ref", "file", "sha256")}}


def load_publisher_dit(dtype: torch.dtype):
    """`MiniMaxH3ImageTransformer2DModel` on `meta` with the publisher's weights (`PublisherWeights`): diffusers' own time
    embedding and modulation, the full form the pruned file replaces; every key of the model loaded, the blocks
    streamed; `_keep_in_fp32_modules` float32 as `from_pretrained` keeps them."""
    from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageRotaryPosEmbed, MiniMaxH3ImageTransformer2DModel as Model
    with torch.device("meta"):
        model = Model()
    model.eval()
    model.rope = MiniMaxH3ImageRotaryPosEmbed(model.config.rope_freq_dim, model.config.rope_theta)
    weights = PublisherWeights()
    wanted = set(model.state_dict())
    if set(weights.keys) != wanted:
        missing, extra = sorted(wanted - set(weights.keys)), sorted(set(weights.keys) - wanted)
        raise SystemExit(f"keys: {len(missing)} missing {missing[:4]}, {len(extra)} extra {extra[:4]}")
    fp32 = tuple(f"{m}." for m in Model._keep_in_fp32_modules)
    model.load_state_dict({k: weights.tensor(k, torch.float32 if k.startswith(fp32) else dtype)
                           for k in weights.keys if not k.startswith("transformer_blocks.")}, strict=False, assign=True)
    for i, block in enumerate(model.transformer_blocks):
        Streamed(block, f"transformer_blocks.{i}.", weights, dtype)
    model.published, model.recipe = weights, {"weights": weights.describe()}
    return model


def stage_tables_publisher():
    """**The modulation rows the publisher's DiT computes** at the six steps, against the pruned curve's
    (`goldens-h3-image-tables`, the int8 stack's): diffusers' `time_proj` and `time_embedder` on t = 1 − σ, then each
    block's `adaln_proj` and the final layer's `norm_out.linear` (SiLU, then the projection), float32 on the published
    weights, laid as the golden lays them. Prints, per step, the relative error of the curve's rows (all blocks, the
    worst block) -> witness-publisher-h3-image-tables."""
    from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageAdaLayerNormModulation
    from diffusers.models.embeddings import TimestepEmbedding, Timesteps
    curve = common.read_golden(OUT, "goldens-h3-image-tables", "h3-image.py tables")
    weights = PublisherWeights()
    width, freq, hidden, embed = 5376, 256, 5376, 2688      # the model's defaults: hidden size, `freq_dim`, `time_embed_hidden_dim`, `time_embed_dim`
    t = curve["t"].float()
    proj = Timesteps(num_channels=freq, flip_sin_to_cos=True, downscale_freq_shift=0)
    embedder = TimestepEmbedding(in_channels=freq, time_embed_dim=hidden, out_dim=embed)
    embedder.load_state_dict(weights.under("time_embedder.", torch.float32), strict=True)
    temb = embedder(proj(t))                                                       # [6, 2688]
    blocks = torch.empty(6, 50, 2, 6, width)
    for b in range(50):
        m = MiniMaxH3ImageAdaLayerNormModulation(time_embed_dim=embed, hidden_size=width)
        m.load_state_dict(weights.under(f"transformer_blocks.{b}.adaln_proj.", torch.float32), strict=True)
        parts = m(temb)                                                            # six [6 · 3, width], rows t0m0 t0m1 t0m2 t1m0 …
        blocks[:, b] = torch.stack(parts, dim=1).reshape(6, 3, 6, width)[:, :2]
    final = torch.nn.Linear(embed, 2 * width)
    final.load_state_dict(weights.under("norm_out.linear.", torch.float32), strict=True)
    finals = final(torch.nn.functional.silu(temb)).reshape(6, 2, width)
    for s in range(6):
        gap = (curve["blocks"][s] - blocks[s]).double()
        per_block = gap.reshape(50, -1).norm(dim=1) / blocks[s].double().reshape(50, -1).norm(dim=1)
        overall = float(gap.norm() / blocks[s].double().norm())
        f = float((curve["final"][s] - finals[s]).double().norm() / finals[s].double().norm())
        print(f"  step {s} (t {float(t[s]):.6f}): blocks {overall:.3e}, worst block {int(per_block.argmax())} "
              f"{float(per_block.max()):.3e}, final layer {f:.3e}", flush=True)
    write("witness-publisher-h3-image-tables", {"t": t, "t_emb": temb, "blocks": blocks, "final": finals},
          {"weights": weights.describe(), "layout": "as goldens-h3-image-tables", "against": "goldens-h3-image-tables"})


def main() -> None:
    global OUT
    common.unbuffered()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["tokenizer", "text", "text-w8a8", "refiner", "refiner-bf16", "tables", "dit", "dit-w8a8", "dit-lora", "dit-lora-w8a8", "trajectory", "trajectory-w8a8", "vae", "vae-witness", "vae-bf16", "edit-vae", "edit-vae-witness", "edit-text", "edit-text-w8a8", "edit-vision", "dit-edit", "dit-edit-w8a8", "render", "tables-publisher", "render-publisher"])
    p.add_argument("--stack", choices=["int8"], help="text, text-w8a8: the int8 stack's published encoder (required)")
    p.add_argument("--size", default="512", help="dit, dit-w8a8, trajectory, trajectory-w8a8, vae, vae-witness, vae-bf16, render, render-publisher: 512, or WIDTHxHEIGHT (1792x2368: the orientation counter-test)")
    p.add_argument("--long", action="store_true", help="text, text-w8a8, refiner, refiner-bf16: the long prompt (844 tokens)")
    p.add_argument("--lora", type=Path, help="dit-lora: the user's LoRA file")
    p.add_argument("--goldens", help="output folder (default: $SILICONED_GOLDENS, else ./goldens)")
    args = p.parse_args()
    if args.stage.startswith("text") and args.stack != "int8":
        p.error(f"{args.stage} takes --stack int8: the family's only stack")
    if args.long and not args.stage.startswith(("text", "refiner")):
        p.error("--long goes with text, text-w8a8, refiner or refiner-bf16")
    OUT = common.goldens_directory(args.goldens) / "h3-image"
    OUT.mkdir(parents=True, exist_ok=True)
    {"tokenizer": stage_tokenizer, "text": lambda: stage_text(args.long),
     "text-w8a8": lambda: stage_text_w8a8(args.long), "refiner": lambda: stage_refiner(args.long, torch.float32),
     "refiner-bf16": lambda: stage_refiner(args.long, torch.bfloat16), "tables": stage_tables,
     "dit": lambda: stage_dit(args.size), "dit-w8a8": lambda: stage_dit_w8a8(args.size),
     "dit-lora": lambda: stage_dit_lora(args.size, args.lora or p.error("dit-lora takes --lora FILE")),
     "dit-lora-w8a8": lambda: stage_dit_lora_w8a8(args.size, args.lora or p.error("dit-lora-w8a8 takes --lora FILE")),
     "trajectory": lambda: stage_trajectory(args.size), "trajectory-w8a8": lambda: stage_trajectory_w8a8(args.size),
     "vae": lambda: stage_vae(args.size, torch.float32), "vae-witness": lambda: stage_vae(args.size, torch.float64),
     "vae-bf16": lambda: stage_vae(args.size, torch.bfloat16), "edit-vae": lambda: stage_edit_vae(torch.float32),
     "edit-vae-witness": lambda: stage_edit_vae(torch.float64), "edit-text": lambda: stage_edit_text(torch.float32),
     "edit-text-w8a8": lambda: stage_edit_text(torch.bfloat16), "edit-vision": stage_edit_vision, "dit-edit": lambda: stage_edit_dit(args.size),
     "dit-edit-w8a8": lambda: stage_edit_dit_w8a8(args.size), "render": lambda: stage_render(args.size),
     "tables-publisher": stage_tables_publisher, "render-publisher": lambda: stage_render(args.size, publisher=True)}[args.stage]()


if __name__ == "__main__":
    main()
