English · [Français](ENGINE.fr.md)

# The Siliconed engine

Siliconed runs published image and video models on your Mac, from the prompt to the file, with nothing sent anywhere. This page says how: what computes, how a model larger than the memory still renders, and how each result is checked. For what the app does, see [The Siliconed app](APP.md); for why it computes on Core AI, and what that cost and paid, [Why we bet on Core AI](CORE-AI.md).

**The idea in five lines.**

- One runtime, Apple's Core AI. The engine writes the functions itself, operation by operation, and hands them the weights.
- The published files are read as they are. Nothing is converted on the disk.
- Memory is counted before it is taken. What does not fit is refused at once, or its weights are read from the disk in turn while the GPU computes.
- The GPU and the Neural Engine share the work of a same block. The split is measured on your Mac, while it renders.
- Each stage is compared with the publisher's reference, and you can redo the comparison at home.

**On this page**: [a render](#a-render-from-the-prompt-to-the-png) · [the models](#the-models) · [Core AI](#core-ai) · [the formats](#the-formats-of-the-weights) · [memory](#memory-and-the-budget) · [the Neural Engine](#the-gpu-and-the-neural-engine) · [the decoder](#the-decoder-by-bands) · [the app and its worker](#the-app-and-its-worker) · [the interface](#the-interface) · [numbers](#numbers) · [verification](#verification) · [building](#building-from-source)

Some words come back throughout. A model is three networks: a **text encoder**, which reads the prompt; a **DiT**, the transformer that turns noise into a picture step after step; a **VAE**, which turns the DiT's compressed picture, the **latent**, into pixels. A **stage** is one of these at work: its memory, its weights, its functions. **Rows** are the pieces of the picture and of the text, one per token, that a transformer computes.

## A render, from the prompt to the PNG

<p align="center"><img src="images/engine-render.svg" width="900" alt="The path of a render: checks, tokenizer, text encoder; then the seed's noise, the DiT's steps and the VAE decoder, up to the PNG. Below, the three stages over time: each may open during the last calls of the one before, where the memory limit holds both."></p>

1. **Checks.** The model is installed, its licence accepted, the size allowed. A picture's sides are multiples of 16 (32 for Qwen-Image-2.1 and the two MiniMax), from 512 pixels up; some models have bounds of their own.
2. **Tokens.** The prompt becomes token identifiers. Their number gives the DiT its shapes, so the DiT and the decoder are judged now against the memory limit: a render that cannot fit is refused before any minute of computation. No model cuts a prompt; one too long is refused.
3. **Text.** The text encoder turns the tokens into what the DiT reads. A series on one prompt encodes it once.
4. **Noise.** The seed's noise is that of `torch.randn` on the CPU, bit for bit.
5. **Steps.** The DiT is called at each step; the sampler (Euler, Euler a, DPM++ 2M, UniPC) moves the latent on the CPU between two calls. The preview is a simple projection of the latent: it costs no decoding.
6. **Pixels.** The VAE decodes the latent, and the PNG is written in sRGB with its recipe inside: prompt, seed, settings, and no date.

A stage is let go once it has answered. Where the memory limit holds two of them, the next one opens during the last calls of the one before: its weights are read and its functions loaded while the GPU still works.

## The models

| Model | Steps | Text encoder | VAE | Of its own |
|---|---:|---|---|---|
| Z-Image Turbo | 8 | Qwen3-4B | Flux's, 16 channels | |
| Anima Turbo | 8 | Qwen3-0.6B, with T5's tokenizer | Qwen-Image's | the lightest |
| Krea 2 Turbo | 8 | Qwen3-VL-4B | Qwen-Image's | |
| MOSS-Image, MOSS-Image Base, Kromoss | 50 | Qwen3.5-9B | FLUX.2's | guided: two evaluations a step; 8 steps without guidance under a DMD LoRA |
| Qwen-Image-2.1 Turbo | 8 | Qwen3-VL-8B | its own, 64 channels | edits from reference pictures; its encoder is also [the writer](#the-writer) |
| Ideogram 4.6 | 12 | Qwen3-VL-8B | FLUX.2's | you bring the DiT's file, from your Hugging Face account |
| FLUX.2 klein 4B | 4 | Qwen3-4B | FLUX.2's | |
| FLUX.2 klein 9B | 4 | Qwen3-8B | FLUX.2's | |
| MiniMax-H3-Image | 6 | Qwen3-VL-32B | its own, 96 channels | int8 only; from 2048² up to 4096²; edits from reference pictures |
| MiniMax H3 | 49, or 4 under a turbo LoRA | Qwen3-VL-32B | its own, video and sound | int8 only; video with stereo sound |
| Kandinsky ImageSR 2.0 | 1 | none | Z-Image's | enlarges a picture |

A model is mostly data. Its networks are graphs taken from the publisher's own code, in `App/Sources/SiliconedKit/Model/Graphs`; its manifest, in `Model/Manifests`, says how they follow one another, which files they read and how they are checked. The engine draws its functions from those graphs.

### Editing from references

Qwen-Image-2.1 and MiniMax-H3-Image read reference pictures twice: the text encoder's vision tower sees them with the prompt, and the VAE's encoder turns them into latents the DiT reads beside the picture it makes. In Qwen-Image-2.1, the references' part does not depend on the step: it is computed once a render, then reread.

### Video and sound

MiniMax H3 makes 5, 10 or 14 seconds at 24 frames a second, with a first and a last picture if you give them. The DiT carries two streams, the picture's and the sound's, on one clock, each with its own schedule.

The sound is decoded first, whole, and its decoder let go. Then the picture is decoded clip by clip, each cross-faded into the next, and every frame goes to the encoder as it comes: the film is never whole in memory. The file is an MP4 in HEVC or H.264 with AAC sound, or a ProRes 422 HQ `.mov` with uncompressed sound.

### Enlarging with Kandinsky

Kandinsky ImageSR 2.0 redraws a picture at ×1, ×2 or ×4, in one step, without prompt nor seed. The picture is cut into tiles of 1024 pixels that overlap by a quarter and blend into one another. All the tiles are encoded, then all restored, then all decoded: one network in memory at a time, each judged against the limit before the first starts.

### The writer

Qwen-Image-2.1's text encoder is a language model that can also write. Installed alone, it is enough to rewrite a prompt, describe a picture, or plan what the assistant asks. It runs as two programs: one reads the request, the other writes a token at a time over the keys and values the engine keeps. At each token it takes the likeliest, with a penalty on those already written, but in the assistant's plans: nothing is drawn at random. It writes before a render, never while one computes, and what it keeps between two requests is the first memory let go.

### LoRAs

A LoRA is read in its author's file and computed beside the product it changes, inside the same function. It is never merged into the weights; only a difference of bias, when it carries one, is added to the bias.

## Core AI

**One runtime: Core AI, Apple's, which came with macOS 27.** The engine is the Swift module `SiliCore`, in `Engine/`. It writes Core AI functions of fixed shapes, one operation after another (products, attentions, norms, convolutions), and calls them in a loop. There is no compute kernel of our own: [why](CORE-AI.md).

**A function holds no weight.** Weights are arguments: views on memory the engine has filled. So one function serves every block of a transformer, and weights can come and go without anything being compiled again.

**The boundary.** The engine knows tensors, groups of weights, functions, bytes and seconds. It knows no word of pictures, and a test fails if it learns one. The app declares its models in the engine's terms.

**Compilation.** Core AI compiles a function for its shapes, and keeps it. The app has this done ahead, in the background: for the model and size on the form, and for every installed model, at the first of its sizes, once installed or imported and after an update of the app or of macOS. The Core AI light says so. A render that comes before its compilations, at a new size or with a LoRA of a new rank, does what is left first, once.

**The bits belong to the system.** A macOS update can move a rounding. The same seed gives the same picture to the eye, not always the same file byte for byte. What Siliconed holds to is the distance to the reference, stage by stage ([VERIFY.md](VERIFY.md)).

## The formats of the weights

A text encoder, a DiT and a VAE are three files, each in its own format. The format is read in the file's header, never in its name. Several formats of a same component can sit side by side; you choose which one renders, and any mix renders.

<p align="center"><img src="images/engine-formats.svg" width="900" alt="From the file to the computation. Text encoder and DiT: bf16, fp16 and fp32 are computed as floats, larger GGUF unfolded to bf16; int8 and ComfyUI's smaller codes as int8; GGUF of 4 bits or less, NVFP4 and fp8 are quantized to int8 as they are read. VAE: bf16 or f16 on the GPU, f32 for an fp32 file."></p>

| In the file | In a text encoder or a DiT | In a VAE |
|---|---|---|
| bf16, fp16 | as they are | as they are |
| fp32 | rounded to 16 bits | computed in f32 |
| int8, one scale a row | as it is: int8 × int8 on ConvRot's codes; a text encoder's codes without ConvRot (SDNQ) are multiplied in floats | unfolded; refused if rotated by ConvRot |
| int4 at one scale a row | widened to int8, exactly | unfolded |
| ComfyUI's 3 to 6-bit codes, at one scale a group | rounded to int8 codes | unfolded |
| fp8, one scale a matrix | quantized to int8; unfolded to bf16 beside layers in floats | unfolded to bf16 |
| NVFP4 | quantized to int8 | unfolded |
| GGUF, Q2 to Q8 | mostly 4 bits or less: quantized to int8; above: unfolded to bf16 | unfolded |

**Quantized to int8** means: each matrix takes one scale a row, after the rotation ConvRot uses, as it is read. It happens in memory; the file stays as it is. It is a rounding of our own, on top of the file's, and the app says so. Where a layer list keeps full floats beside its fp8 or NVFP4, the whole list is unfolded to bf16 instead.

**What is refused** is refused by name, before anything computes: a DiT whose int8 codes are not rotated by 256, a VAE whose codes are rotated, an fp8 at several scales a matrix, a quantization the engine does not know.

**We offer two coherent stacks**: the publisher's floats, and int8 (the encoder and the DiT, with the publisher's VAE; Anima's small encoder stays in bf16). Only these are judged against references.

### What computes each format

The GPU computes a block in the file's format or in f16, whichever is faster **on this Mac for this block**. The two are timed once, before the first render, and the answer is kept.

- **In the file's format**: bf16 or fp16 floats as they are, or int8 weights times int8 activations, summed in 32 bits.
- **In f16 under a guard**: f16 reaches only 65,504, and some models go past it. The engine scales the rows by powers of two so that they stay in range, which costs no precision.

On floats with the Neural Engine beside, a tie within 3 % goes to f16: both units then speak the same format. The VAE's format is chosen in the same way, except for an fp32 file, computed in f32, and an fp16 one, computed in f16.

The Neural Engine computes in f16 only. On int8 files it reads int8 weights and f16 activations.

## Memory and the budget

A Mac's memory is shared: the CPU, the GPU and the Neural Engine read the same bytes, and so do your other apps. Siliconed gives itself a limit, the **budget**: ¾ of the Mac's memory minus 2 GB by default.

| Mac | 8 GB | 16 GB | 24 GB | 64 GB |
|---|---:|---:|---:|---:|
| Default budget | 4 GB | 10 GB | 16 GB | 46 GB |

You can set it in the app, from 4 GB up to the Mac's memory minus 4 GB, and never above what Metal lets the GPU hold on that Mac, which can be a little less. It bounds what macOS counts as the engine's process. macOS leaves the Neural Engine's working memory out of that count, so the budget does not cover it; `silicontrol trace` gives it apart (`neural_engine_bytes`).

<p align="center"><img src="images/budget.svg" width="900" alt="A stage under the memory limit: the floor, the arena with the two slots of its ring fed from the published files, the weights kept, Core AI's share read in flight and a margin; below, a block's rows shared between the Neural Engine and the GPU, the GPU alone for the attention."></p>

### Counted before it is taken

A stage's plan is a sum, to the byte: the **floor**, what the process already holds, plus the **arena**, one block of memory for the stage's tensors, its fixed weights and the ring's slots. What no plan can fit is refused at once, with the number it is short by.

A stage may have several forms: taller calls, or taller bands, hold more and go faster. The engine takes the first that fits.

### Read while it runs

Two things are not on paper. **Core AI's share**, the working memory of its functions, is read every millisecond as the stage runs, and its highest value is kept on the Mac for the next time. **The weights kept** are decided from it: a group stays in memory only if the footprint at its peak, the group, and a margin (512 MB, or 5 % of Core AI's share if that is more) all hold under the budget.

A form never read on this Mac is estimated from its relatives, the same functions at another size or height. With no relative, the stage takes its most sober form. A decoder is read ahead instead, in the background, before the first render needs it: on the Mac mini M5 Pro under a 10 GB limit, Z-Image's first int8 render at 1024² went from 24.2 to 21.0 s, Anima's from 14.6 to 13.3.

### The ring

<p align="center"><img src="images/engine-ring.svg" width="900" alt="Eight groups of weights, four kept in memory and four read in turn into two slots. While the GPU computes one group, the reader fills the other slot with the next."></p>

The weights that cannot stay pass through a **ring** of two slots. The GPU computes on one while a reader fills the other from the published file. Reading a slot is mostly conversion, spread over the CPU's cores; the disk is seldom what takes the time.

MiniMax-H3-Image at 2048² under a 24 GB Mac's budget is the example: 32 of its DiT's 50 groups were kept, the 18 others read again at every step (0.34).

Weights kept are locked in memory as far as macOS allows. Otherwise macOS compresses them between two steps and each call pays to unfold them: Z-Image in int8 at 1024² on a 16 GB M1 Pro, a browser open, took 83 to 86 s unlocked, 79 s locked.

### The fuse

A watch reads the footprint every millisecond and stops the engine's process if it passes the budget. A plan written right never sets it off: a render it stops is a fault, whose cause we trace. The form that set it off is marked, and that version of the engine does not take it again under the same budget.

### What Core AI taught us

- A tensor that does not start on a memory page is copied at every call. So every tensor starts on a page.
- A function holds the buffers of its last call until it is called again or let go. So what a stage's last call writes lies apart from its arena. And a second call in flight costs a second set of working memory: a transformer has one call in flight per function.
- What a closed stage leaves takes a second or two to go. The next one is planned with it still there, and waits only if that changes its form.
- Core AI's queue does not bear two waits at once. So its calls go through one thread at a time.

Each is a test that runs on the Mac's GPU (`RunTests`).

## The GPU and the Neural Engine

The Neural Engine is a separate unit, good at products, on the same memory. In a transformer's block, some steps compute each row alone (norms, products, activations): these can be split by rows. The attention reads across all the rows: it stays on the GPU.

<p align="center"><img src="images/engine-block.svg" width="900" alt="A block over time. The GPU computes the attention for the first rows, then for the others; the Neural Engine starts its products as soon as the first rows are ready, in units; both finish together, then the next block starts. The CPU rewrites the Neural Engine's weights while it rests."></p>

**The Neural Engine takes the first rows, the GPU the rest.** To start it early, the GPU first computes what the Neural Engine's first unit needs, then everything else. On Qwen-Image-2.1 in int8 on the 16 GB M1 Pro at 1024², that is worth 5.2 % of a step.

**A unit** is the rows of one Neural Engine call: 512 on int8 codes or where a block has fewer than 2048 rows to share, 1024 in f16. Measured on the 16 GB M1 Pro at 1024²: MOSS-Image in int8 takes 8.55 s a step by 512 against 9.15 by 1024; Anima in bf16, 3.60 s by 1024 against 3.78 by 512.

**Its weights are a copy**, one block's worth, in the layout it reads. The CPU rewrites it for the next block while the Neural Engine rests. That copy is counted in the plan.

**Two formats can meet.** When the GPU stays in the file's format, each unit keeps its rows in its own, in the same tensor; the GPU converts the Neural Engine's rows where it reads across.

### The share, step after step

<p align="center"><img src="images/engine-share.svg" width="900" alt="Left, a drawing: the more rows go to the Neural Engine, the less time the GPU takes and the more the Neural Engine does; the best split is where both finish together. Right, a render whose split moves at steps 3 and 5, then stays."></p>

Every step is timed. The engine predicts the time of each possible share, among those that fit under the budget, and moves only if the gain is larger than the noise between two steps and pays for the move over the steps left.

**No Neural Engine at all is one share among the others.** The GPU alone can compute a row faster than beside the Neural Engine: that gain is kept too, and says whether the zero share is worth a try. It wins ties. When it is held, the best other share is tried again 8 steps later, then after twice as long at each loss: a Neural Engine slowed by heat or by another app is taken back once it recovers.

A block never seen starts where both units should finish together, at the rates known on this Mac. A block already seen starts from its last renders. `silicontrol set neural-engine off` keeps the whole on the GPU, for a diagnosis.

**A Neural Engine can refuse a function.** Its block is then computed on the GPU alone, and the engine says so. Known case: the M1 Pro's refuses MiniMax-H3-Image's feed-forward, on a model its 16 GB do not render anyway.

### Two streams, one block

Some transformers compute the picture's rows and the text's with the same operations and different weights, joined only in the attention. The engine rewrites them as one stream with a border: the same functions, bound to other weights past it. The Neural Engine takes its share in the first part.

### What a Mac remembers

Everything measured is kept for this Mac model and this macOS build: Core AI's shares, the split of each block, the GPU's faster format, the rates of each unit. All but the memory readings are kept apart for mains and for battery. A macOS update starts it afresh. The file, `engine/this-mac.sqlite` in the app's own space, is bounded: 32 lines a measure, 64 MB in all. Losing it costs caution or a new measure, never a wrong result.

## The decoder, by bands

<p align="center"><img src="images/engine-bands.svg" width="900" alt="The latent goes through a chain of layers up to the picture. Each layer is computed band after band down its rows, each band reading a few rows beyond its edges. Below, the CPU writes the next call while the GPU computes the current band."></p>

At the end of the decoder, a picture's tensors are the largest of the whole render. So each layer is one function called down the picture, band after band. A band reads the few rows it needs beyond its edges, and statistics over the whole picture are carried from band to band: there is no seam, and nothing to blend.

Four heights of band are planned, and the tallest that fits is taken. A taller picture is more calls of the same functions. The layers that read every row, an attention, are computed whole.

Two calls are in flight: the CPU writes the next while the GPU computes the current one, so the GPU does not wait.

MiniMax's two VAEs are the exception: they decode in overlapping tiles, blended as their publisher does.

## The app and its worker

<p align="center"><img src="images/engine-worker.svg" width="900" alt="Two processes. The app holds the window, the queue, the library and silicontrol; the worker holds the engine, the weights, Core AI and the memory limit. Calls go to the worker, progress and pictures come back. Below, what happens when the worker stops."></p>

The engine does not run in the app but in `silicore-worker`, a process beside it. The budget bounds that process alone, and if it stops, your window, your queue and your library are still there.

- **One piece of work at a time**: a render, a rewrite, an enlargement, in their order.
- **Between two calls, it prepares**: it times the format of a block never seen and compiles what the form will need. A render asked meanwhile waits for the piece under way at most.
- **If it stops**, the render fails and says why; the next call starts another worker. Two cases are taken up again on their own, once. If the fuse stops a decoding, the latent was kept, and a new worker decodes it without running the DiT again. If Core AI refuses to load a function it had compiled, a new worker erases the compilations and takes the render again.
- **If it says nothing for ten minutes** with work in hand, it is ended.
- **A new budget** starts a new worker, once the work in hand is done.

## The interface

For those who read the code, the engine's main types, all public:

| | |
|---|---|
| `Aicode`, `Flow` | writing a function, operation by operation; or by meaning, without a format, which the engine then gives |
| `NeutralGraph`, `GraphBlock`, `GraphBands`, `GraphTraced` | a published network as a neutral graph, and the blocks, bands and plain functions drawn from it |
| `GraphState` | a language model's keys and values, held from one token to the next |
| `Functions` | a function's asset, written when its bytes change, loaded for the GPU or the Neural Engine |
| `SharedWeights`, `LowRank` | what a product reads: int8 codes or floats; a LoRA's product beside it |
| `SafeTensors`, `GGUF`, `NVFP4`, `Weights`, `Recipe` | the published files read as they are, each tensor converted once as it enters memory |
| `Arena` | one Metal heap a stage, every tensor on a page; surfaces for the Neural Engine |
| `Stage` | a stage declared, planned under the budget, then run |
| `Block` | a transformer's loop: its calls, its rows shared, its share followed |
| `Bands`, `BandStage` | a network of layers over planes, computed band after band |
| `Memory`, `FootprintWatch` | the process's footprint, as macOS counts it; the fuse |
| `ThisMac` | what this Mac measured |
| `Preparation` | what a render will need, compiled or measured ahead |
| `Stages`, `Ceiling` | what the stages tell as they run; each operation timed alone, the least it can take on this Mac |

`silicontrol trace` shows what the stages of the last render told, `silicontrol ceilings` what each of its operations takes alone.

## Numbers

The five models that came before MiniMax H3, at 1024², 8 steps, seed 42, the app's default settings, under the default budget. All in 0.40. The time is the render's, the model loaded, the slower of two renders in a row; in brackets, the first render, its load included.

| | Mac mini M5 Pro, 64 GB · bf16 | Mac mini M5 Pro, 64 GB · int8 | M1 Pro, 16 GB · int8 |
|---|---:|---:|---:|
| Z-Image Turbo | 22.0 s | 15.7 s | 73.4 s (79.3) |
| Anima Turbo | 7.4 s | 7.1 s | 36.1 s (41.6) |
| Krea 2 Turbo | 42.6 s | 26.4 s | 115.9 s (131.3) |
| MOSS-Image, under the 8-step DMD LoRA | 21.6 s | 15.5 s | 71.4 s (78.1) |
| Qwen-Image-2.1 Turbo | 29.0 s | 17.9 s | 83.5 s (89.9) |

The two Macs do not compute alike: each measures the format its GPU runs fastest, block by block, the Neural Engine beside it in f16. The M1 Pro's GPU computes f16 nearly twice as fast as bf16, and so works in f16 under the guard ([what computes each format](#what-computes-each-format)).

MOSS-Image's times are those of its 8 steps without guidance under lodestones' DMD LoRA, which the app offers to download. Its publisher's 50 guided steps, the default, are below, with the models that came in 0.40, each in its own steps:

| 1024², Mac mini M5 Pro, 64 GB | bf16 | int8 |
|---|---:|---:|
| MOSS-Image, 50 guided steps | 206.8 s | 148.5 s |
| Kromoss, 50 guided steps | | 148.2 s |
| FLUX.2 klein 4B, 4 steps | 9.2 s | 6.5 s |
| FLUX.2 klein 9B, 4 steps | 19.9 s | 10.9 s |
| Ideogram 4.6, 12 steps | 50.1 s | 31.1 s |
| Qwen-Image-2.1 Turbo, an edit from one reference, 8 steps | | 23.2 s |

**MiniMax-H3-Image and MiniMax H3** are offered in int8 only, at their own sizes and steps. On the Mac mini M5 Pro, 64 GB, seed 42, the app's default settings (the Neural Engine on), under the default budget (46 GB):

| Mac mini M5 Pro, 64 GB · int8 | the model loaded | with the load |
|---|---:|---:|
| MiniMax-H3-Image, 2048², 6 steps | 35.9 s | 36.4 s |
| MiniMax-H3-Image, 4096², 6 steps | 224.3 s | 226.8 s |
| MiniMax H3, 5 seconds at 768 × 1344 with their sound, 4 steps under the turbo LoRA | 745.7 s | 747.8 s |
| MiniMax-H3-Image, an edit at 2048², one reference (0.34) | 75.7 s | |
| MiniMax-H3-Image, an edit at 2048², three references, the first of its kind (0.34) | 138.6 s | |

MiniMax H3 in its publisher's 49 steps is not timed yet; 0.34's figure was another DiT's.

**Under a 24 GB Mac's budget**, 16 GB, MiniMax-H3-Image at 2048² keeps the groups of its DiT the budget holds and reads the others through the ring at every step (32 of its 50 kept in 0.34), under the budget and with nothing swapped (`silicheck h3-image memory`): in 0.35, 36.5 s the model loaded, 40.2 s with the load. On the Mac mini that ring reads from the file cache, which its 64 GB hold: 36.5 s loaded under 16 GB, 35.8 s under 46. A real 24 GB Mac reads those groups from its SSD: not timed yet.

**The int8 stack reads about half the bytes of the float one**, from disk and in memory, and where the GPU multiplies int8 into int32 it computes faster as well: on the Mac mini, the five renders above take 4 to 38 % less time in int8 than in bf16. Where the budget cannot hold the float weights, it is the stack that reads the least.

Kandinsky ImageSR 2.0 enlarges a 1024² image ×4 in about 1 min 12 on the same Mac mini. MOSS-Image Base has no published time yet.

Other Macs, the 8 GB ones first, await reports from the machines themselves; `silicontrol measure` takes your own ([REMOTE-CONTROL.md](REMOTE-CONTROL.md#what-gets-measured)), and [this form](https://github.com/gwenn-ha-dev/Siliconed/issues/new?template=times.yml) brings them here.

## Next to other tools

- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI) or [diffusers](https://github.com/huggingface/diffusers) in Python**: the same models, the same files, with no Python environment and no node graph to wire. Siliconed implements them natively and checks itself against diffusers and [transformers](https://github.com/huggingface/transformers); `silicontrol` covers scripts and automation.

## Verification

Every stage (tokenizer, text encoder, denoiser, VAE) is compared with the reference implementation, diffusers and transformers, on the same input. The deviation is measured channel by channel, each channel relative to its own norm, so a fault confined to one channel cannot hide in a global figure.

**Two stacks are judged, the ones we offer**: a text encoder, a DiT and a VAE installed together, their formats read in their headers. A mix of your own, or a file in a format of neither stack, renders without being judged.

- **The float stack is judged against the reference run in bf16**, the arithmetic of its weights. Where an fp64 computation of the same stage exists, it is the witness: the engine must be no further from it than the bf16 reference, plus 25 %.
- **The int8 stack is judged at the text encoder and the denoiser, against the int8 recipe of its publisher** (ComfyUI's int8 products for ConvRot's codes) on the same weights. Its render is checked as a finite image, its deviation from the fp32 image shown and not judged: free steps in 8 bits fork, and judging the fork would say nothing about the computation.
- **MiniMax-H3-Image and MiniMax H3 are offered in int8 only**: every stage that reads their int8 weights, the text encoder as the DiT, is judged against diffusers in float32 on the same integers dequantized, with ComfyUI's int8 products on them as the bar, plus 25 %. MiniMax H3's render, taken in 4 steps under a turbo LoRA, is said and not judged, as every int8 stack's: a finite movie, its sound in its file, its PSNR against that float32 render.
- **What is exact stays exact**: the tokenizer, the seed's noise, the σ schedule, bit for bit.

**These models live at the edge of bf16, and the checks show it.** Two faithful bf16 computations deviate from each other as much as each does from the fp32 reference, and a step's worst channel varies from 0.7 to 2 times from one draw to the next. So a few measurements pass their bar by a few percent, and we do not move the bar to let them through: they are listed, with their numbers, in [VERIFY.md](VERIFY.md). What would stop a release: a global error clearly above the bf16 reference's, an exact stage that no longer is, a wrong image.

The comparison ships: the oracle scripts in `App/tools/oracle/` and the `silicheck` command redo it on your Mac, step by step, with the fingerprints of our references to compare yours with; [VERIFY.md](VERIFY.md) says how, and what it costs. Memory is held to the same discipline: each check also says whether the session stayed within what its plan announced. The writer (Qwen-Image-2.1's text encoder made to write, by its graphs) is checked likewise: its logits against transformers' on the same tokens, then its decoding (`silicheck qwen-image-2.1 writer`).

## Building from source

macOS 27 or later, Apple silicon, Xcode 27 or later. The Command Line Tools alone are not enough: their SDK lacks SwiftUI's macros, and the app's phrases are compiled by `xcstringstool`, which only Xcode ships (`tools/app.sh` says so and stops).

The repository holds two packages: `Engine/`, the engine (module `SiliCore`), and `App/`, the app, which depends on it. In `App/Sources`: `SiliconedKit` holds the models, the render and the library, `SiliconedApp` the window, `Silicontrol` and `SilicontrolHelp` the command line, `Verification` and `Silicheck` the checks against the reference. A model is its manifest, under `SiliconedKit/Model/Manifests/`.

```
git clone https://github.com/gwenn-ha-dev/Siliconed && cd Siliconed
```

Each line below starts from the repository's root.

```
cd Engine && swift build && swift test     the engine and its pure tests
cd App && swift build -c release           the app, silicontrol and silicheck
cd App && swift test                       the app's pure tests, with no weights at all
cd App && tools/app.sh                     builds .build/Siliconed.app and opens it
cd App && tools/app.sh --no-open           builds only
cd App && tools/dmg.sh                     packages the built app as .build/Siliconed-<version>.dmg
```

`swift test` needs nothing else: no weights, no Python. The engine's tests that go through this Mac's GPU are apart: `cd Engine && SILICORE_METAL=1 swift test -c release --filter RunTests`.

By default the app is signed ad hoc: it runs on the Mac that built it. To distribute it, sign it with your Developer ID:

```
cd App && tools/app.sh --sign "Developer ID Application: <name> (<team>)"
```

If `SILICONED_NOTARY_PROFILE` names a `notarytool` keychain profile, the app is also notarized and stapled; `tools/dmg.sh` then signs and notarizes the disk image with the same identity.
