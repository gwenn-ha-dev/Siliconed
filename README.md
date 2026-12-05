English · [Français](README.fr.md)

<p align="center">
  <img src="site/images/icon.svg" width="128" height="128" alt="Siliconed's icon">
</p>

<h1 align="center">Siliconed</h1>

<p align="center">
  <b>Big image models, small Mac, and Apple's Core AI doing the heavy lifting.</b><br>
  Seven recent open-weight models, generating and editing images, and now short films with their sound, on your Mac, with no Python, no server and no cloud.
</p>

<p align="center">
  <a href="https://github.com/gwenn-ha-dev/Siliconed/releases/latest"><img src="https://img.shields.io/github/v/release/gwenn-ha-dev/Siliconed?sort=semver&label=release&color=FF5E7A" alt="Latest release"></a>
  <a href="https://github.com/gwenn-ha-dev/Siliconed/releases"><img src="https://img.shields.io/github/downloads/gwenn-ha-dev/Siliconed/total?label=downloads&color=FFB38A" alt="Downloads"></a>
  <a href="https://huggingface.co/gwenn-ha-dev/Siliconed"><img src="https://img.shields.io/badge/mirror-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black" alt="Mirrored on Hugging Face"></a>
  <a href="https://github.com/gwenn-ha-dev/Siliconed/actions/workflows/test.yml"><img src="https://img.shields.io/github/actions/workflow/status/gwenn-ha-dev/Siliconed/test.yml?branch=main&label=unit%20tests" alt="Unit tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <a href="docs/ENGINE.md#core-ai"><img src="https://img.shields.io/badge/engine-Core%20AI-6FF0E0?logo=apple&logoColor=black" alt="Engine: Core AI"></a>
  <a href="docs/ENGINE.md#memory-and-the-budget"><img src="https://img.shields.io/badge/Neural%20Engine-pitching%20in-6FF0E0" alt="Neural Engine: pitching in"></a>
  <img src="https://img.shields.io/badge/macOS-27%2B-black?logo=apple" alt="macOS 27+">
  <img src="https://img.shields.io/badge/Swift-6-F05138?logo=swift&logoColor=white" alt="Swift 6">
</p>

<p align="center">
  <a href="docs/APP.md#models"><img src="https://img.shields.io/badge/models-7-FF5E7A" alt="7 models"></a>
  <img src="https://img.shields.io/badge/largest%20DiT-33%20billion%20parameters-FFB38A" alt="Largest DiT: 33 billion parameters">
  <img src="https://img.shields.io/badge/languages-7-lightgrey" alt="7 languages">
</p>

![A Krea 2 Turbo photo — a laughing young Welsh woman in a black winter wetsuit wading out of the sea at Rhossili, a yellow surfboard under her arm — and its cut-paper collage edit by Qwen-Image-2.1 in bright flat colours, the board turned coral red, RHOSSILI set in the sky, under a sliding curtain](docs/images/curtain.gif)

*A photo from Krea 2 Turbo, repainted as a cut-paper collage by Qwen-Image-2.1 with one prompt, compared under the curtain: nothing moved but the style. The name is ours, set on top. Edition 0.30 · Rhossili.*

## Core AI does the heavy lifting

Siliconed used to carry its own Metal kernels, tuned chip by chip. Since 0.30 it computes on **Core AI**, the runtime Apple ships with macOS 27: Apple writes and tunes the kernels for every chip, the GPU and the Neural Engine alike, and Siliconed keeps what is its own — the models, their memory, their proof.

- **Apple writes the kernels; Siliconed writes the models.** Each model is a few Core AI functions written in Swift and the loop that calls them. No kernel of ours to maintain, no table of chips, nothing to measure before the first render: a new Mac or a new macOS, and Core AI brings what suits it. [The engine](docs/ENGINE.md#core-ai).
- **The Neural Engine pitches in.** On every model, its share of each block is found while the image renders, step after step, and moves to whichever unit finishes first. The GPU keeps the format this Mac runs fastest, the file's or f16, and the Neural Engine computes its rows beside it in f16; with the Neural Engine off, the GPU alone.
- **The publishers' files, read as they are.** The publisher's bf16 for the Standard, published int8 for the Compact, at half the disk. An installation is a download; there is nothing to convert, ever.
- **Compiled ahead, then off it goes.** Core AI compiles a function for its shapes: Siliconed has it done in the background while you write the prompt, so that the first render no longer waits on it, and Core AI's light says when it compiles. Z-Image on a 16 GB M1 Pro (0.33): 83 s for the very first render on the Mac, 72 s after that.
- **LoRAs beside the weights, never melted into them**, so their small touches survive the int8 codes.

## Big models, small Mac

A 12.8-billion-parameter model on a 16 GB Mac sounds like a bad idea. Siliconed never grants itself more than ¾ of the Mac's memory minus 2 GB (adjustable): every render is planned under that limit before a byte is allocated. A model too large for it keeps the weights that fit and reads the others from disk while it computes; what Core AI holds for its functions is read in flight, every millisecond; a large image is decoded in bands; and what truly does not fit is politely refused up front. Since 0.34, 33 billion parameters at 2048² hold under a 24 GB Mac's limit: MiniMax-H3-Image keeps the groups of its DiT the limit holds and reads the others at every step, never past the limit, nothing swapped (rendered on the Mac mini under a 16 GB limit; not yet timed on a real 24 GB Mac). [How](docs/ENGINE.md#memory-and-the-budget).

<p align="center"><img src="docs/images/budget.svg" width="900" alt="A stage under the memory limit: the floor, the arena, the ring fed from the published files, the weights kept, Core AI's share read in flight; a block's rows shared between the Neural Engine and the GPU."></p>

| 1024², 8 steps | Mac mini M5 Pro, 64 GB · 0.35 | M1 Pro, 16 GB · Compact · 0.33 |
|---|---:|---:|
| Z-Image Turbo | 22.8 s | 72.0 s |
| Anima Turbo | 7.9 s | 35.0 s |
| Krea 2 Turbo | 46.5 s | 118.1 s |
| MOSS-Image | 23.4 s | 74.0 s |
| Qwen-Image-2.1 Turbo | 29.3 s | 87.8 s |

*The Mac mini in Standard, the M1 Pro in Compact under its 10 GB limit; the model loaded, compilation done. Both versions, the first renders and how to take your own: [Numbers](docs/ENGINE.md#numbers).*

The MiniMax pair (beta, Compact only), on the same Mac mini: MiniMax-H3-Image at 2048² in its 6 steps, 35.8 s with the model loaded, and 4096² in about 4 minutes; MiniMax H3, 5 seconds at 1024 × 512 with their sound in its 8 steps, 7 min 39 s (0.34).

## What it does

![The Siliconed window: the image from edge to edge, the chain from the idea to the button on the left, the history on the right](docs/images/window.jpg)

- **Draws from text, and edits by instruction.** Qwen-Image-2.1 Turbo takes 1 to 3 images and a sentence (“replace the cloudy sky with a blue sky”) and changes only what you named. MiniMax-H3-Image (beta) draws from 2048² up to 4K, and edits from one to three pictures too. Which model for what, with licenses and sizes: [Models](docs/APP.md#models).
- **Makes films, with their sound** (beta). MiniMax H3 makes 5 seconds at 24 frames a second and their stereo soundtrack from one description, or starts from a first frame, ends on a last one, or travels between the two. An MP4, or ProRes for editing; the sound alone as a .wav if you like.
- **Names your subjects.** Point at a coat, a dog or a face in an image, give it a name, and write “she wears @raincoat” (Qwen-Image-2.1).
- **Starts from an image.** Z-Image, Anima, Krea 2 and MOSS-Image take a starting image and a strength.
- **Brackets, like a camera.** Vary a word, the seed, a LoRA's strength, LoRAs or the starting image: one finished image per cell, side by side on the canvas.
- **Writes your prompts, if you ask** (beta). The Prompt Lab rewrites a short idea in the style each model likes, or describes an image you drop on it, with a model you already have.
- **Takes your own models.** Drop a LoRA or a fine-tune from Civitai or Hugging Face onto the window: recognized by what it holds, read as it is.
- **Shows its work.** The Chain panel draws the render's memory in time, against the limit, stage by stage, with the GPU's and the Neural Engine's shares.
- **Local and private.** Rendering happens on your Mac, with no content filter added by the app and no history sent anywhere. It speaks English, French, German, Spanish, Italian, Japanese and Simplified Chinese.
- **Renders on another Mac.** A MacBook computes on the Mac mini of the next room, paired once with a code, encrypted ([how](docs/APP.md#render-on-another-mac)).
- **Scriptable.** `silicontrol` drives the running app from a terminal, for scripts and coding agents ([details](docs/REMOTE-CONTROL.md)).

The tour of the app: [docs/APP.md](docs/APP.md).

## Checked against the original models, a bit obsessively

One developer and a stubborn rule: if a result cannot be checked against the original code, it does not ship. Every stage is compared, channel by channel, with the reference implementation (diffusers / transformers) in the arithmetic of the weights, and the Compact with ComfyUI's int8 products. Bars are set before the measurement and do not move. Run the checks yourself: [VERIFY.md](docs/VERIFY.md).

## Download (it is a .dmg, nothing exotic)

The app ships as a `.dmg` on the [Releases](https://github.com/gwenn-ha-dev/Siliconed/releases) page; the same image, byte for byte, is mirrored on [Hugging Face](https://huggingface.co/gwenn-ha-dev/Siliconed). Requirements: macOS 27 or later, Apple silicon. Nothing comes preinstalled: you pick the models from inside the app, read each license, and only then does a byte download. To build it yourself: [Building from source](docs/ENGINE.md#building-from-source); Xcode 27 or later is required.

## Documentation

- [docs/APP.md](docs/APP.md): the app in detail: creating, editing, writing prompts, series, managing models, settings, privacy.
- [docs/ENGINE.md](docs/ENGINE.md): the engine: Core AI, memory and its limit, the numbers, verification, building from source.
- [docs/VERIFY.md](docs/VERIFY.md): checking the results against the reference on your Mac.
- [docs/REMOTE-CONTROL.md](docs/REMOTE-CONTROL.md): `silicontrol`, protocol and internals.
- [docs/RELEASE-NOTES.md](docs/RELEASE-NOTES.md): what changed in each version.
- Issues: [bug, idea](https://github.com/gwenn-ha-dev/Siliconed/issues/new/choose). Times from your Mac are welcome, the 8 GB ones first: [one command, one form](https://github.com/gwenn-ha-dev/Siliconed/issues/new?template=times.yml).

## Credits

The models belong to their publishers (listed under [Models](docs/APP.md#models)), each under its own license. The reference implementations are [diffusers](https://github.com/huggingface/diffusers) and [transformers](https://github.com/huggingface/transformers) by Hugging Face, and [ComfyUI](https://github.com/comfyanonymous/ComfyUI) for the int8 products; the Compacts' int8 weights are those of [Comfy-Org](https://huggingface.co/Comfy-Org), [Bedovyy](https://huggingface.co/Bedovyy/Anima-INT8) and [Disty0](https://huggingface.co/Disty0/Z-Image-Turbo-SDNQ-int8); the image resampling reproduces [Pillow](https://github.com/python-pillow/Pillow)'s Lanczos to the bit. LoRAs and fine-tunes come from the community, on [Civitai](https://civitai.com) and [Hugging Face](https://huggingface.co); MOSS-Image's 8-step recipe is lodestones' [DMD LoRA](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd), and MiniMax H3's 8 steps are [Wuli's distillation](https://huggingface.co/Wuli-art/MiniMax-H3-Turbo), in [sandpies' int8](https://huggingface.co/sandpies/Wuli-MiniMax-H3-Turbo-ComfyUI).

## License

The code is under the [Apache License 2.0](LICENSE). The model weights are not part of this repository: each is downloaded by you, under its own license, which the app shows before installing it.
