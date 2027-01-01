English · [Français](CORE-AI.fr.md)

# Why we bet on Core AI

Siliconed used to have its own GPU kernels. Good ones. On 21 November 2026, with 0.30, we threw them all away and moved the whole engine to **Core AI**, the runtime Apple ships with macOS 27. On the day of the switch, our int8 renders got *slower*. We shipped anyway.

This page says why, what it took to win that time back, and what the bet still costs. It is about choices; for how the engine works inside, see [The engine](ENGINE.md).

**The short version.**

- A kernel is only good for the chip it was tuned on. There are a lot of chips, and Apple tunes for all of them.
- So we describe *what* to compute, and let Core AI pick *how*, on each Mac.
- We keep what Core AI cannot know: the models, the memory, who works when, and the proof that the picture is right.
- It paid: in int8, the five models we can compare render in 16 to 30 % less time than on our own kernels, on the same Mac.

**On this page**: [Core AI](#core-ai-in-a-minute) · [the switch](#the-switch-with-the-receipts) · [the bet](#why-it-looks-like-a-good-bet) · [our way of using it](#our-way-of-using-it) · [the price](#what-it-costs) · [advice](#if-you-are-building-on-core-ai) · [try it](#see-it-on-your-mac)

## Core AI in a minute

Core AI is Apple's framework for [running AI models on Apple silicon](https://developer.apple.com/documentation/coreai), across the CPU, the GPU and the Neural Engine. It arrived with macOS 27, and Apple says it is [what runs Apple Intelligence on the device](https://developer.apple.com/videos/play/wwdc2026/324/).

You give it a **function**: a graph of operations, with inputs and outputs. Core AI **specializes** it for the Mac it is on, which means compiling it for that chip and that macOS, and keeps the result. Then you call it, as often as you like.

The paved road goes through Python: take a PyTorch model, convert it with Apple's tools, ship the resulting file, weights included, in your app. It is a good road, and Apple's [Core AI models](https://github.com/apple/coreai-models) are where to start on it. We left it fairly early, for reasons that come [below](#our-way-of-using-it).

## The switch, with the receipts

Up to 0.21, Siliconed carried its own kernels for the GPU, drove the Neural Engine and the CPU's matrix unit itself, and spent about a minute measuring each Mac before its first render to learn which to use where. It was fast. It was also a second project inside the first, and every new chip could reopen it.

Here is what the switch did to a 1024² picture in int8, on one and the same Mac mini M5 Pro, 64 GB, 8 steps, seed 42, the model loaded:

<p align="center"><img src="images/core-ai-switch.svg" width="900" alt="Bars for five models, int8, seconds, in 0.21 on our kernels, 0.30 first on Core AI, and 0.40: Krea 2 Turbo 32.0, 46.9, 26.4; Qwen-Image-2.1 21.3, 32.2, 17.9; Z-Image Turbo 18.8, 23.8, 15.7; MOSS-Image in 8 steps 22.3, 24.7, 15.5; Anima Turbo 8.9, 10.2, 7.1."></p>

| int8 | 0.21, our kernels | 0.30, first on Core AI | 0.40 |
|---|---:|---:|---:|
| Z-Image Turbo | 18.8 s | 23.8 s | **15.7 s** |
| Anima Turbo | 8.9 s | 10.2 s | **7.1 s** |
| Krea 2 Turbo | 32.0 s | 46.9 s | **26.4 s** |
| MOSS-Image, in 8 steps | 22.3 s | 24.7 s | **15.5 s** |
| Qwen-Image-2.1 Turbo | 21.3 s | 32.2 s | **17.9 s** |

And in the publishers' own bf16:

| bf16 | 0.21, our kernels | 0.30, first on Core AI | 0.40 |
|---|---:|---:|---:|
| Z-Image Turbo | 24.8 s | 23.8 s | **22.0 s** |
| Anima Turbo | 10.9 s | 7.9 s | **7.4 s** |
| Krea 2 Turbo | 45.4 s | 43.2 s | **42.6 s** |
| MOSS-Image, in 8 steps | 27.9 s | 25.7 s | **21.6 s** |
| Qwen-Image-2.1 Turbo | 29.2 s | 29.7 s | **29.0 s** |

Two things to read there.

**In bf16, Apple's kernels matched or beat ours on day one**, but for half a second on Qwen-Image. For kernels we no longer had to write, that is a very good day one.

**In int8 we lost, up to half as much time again, and it was our fault more than Core AI's.** We were handing it int8 weights and float activations. Once the engine learned to describe the product as int8 × int8, the form this GPU is built to run fast, the gap closed, then turned around. The speed was there for the taking; we had not asked for it properly.

> **The fine print.** These are the figures published with each version, not a lab experiment: between them the engine, its files and its protocol changed too. 0.21 gives the median of three renders, 0.40 the slower of two. So the gain is not Core AI's alone. What the table does show is that giving up our kernels has not cost us our speed.

On a 16 GB M1 Pro, in int8, 0.40 takes 36.1 s on Anima, 71.4 on MOSS-Image in 8 steps, 73.4 on Z-Image, 83.5 on Qwen-Image-2.1 and 115.9 on Krea 2. [All the numbers](ENGINE.md#numbers).

## Why it looks like a good bet

### One description, every chip

An M1 Pro and an M5 Pro are both “Apple silicon”, and they do not like the same arithmetic at all. The M1 Pro's GPU computes f16 nearly twice as fast as bf16. The M5 Pro's is at its best multiplying int8 by int8.

With our own kernels, that was two sets of code, and a third one waiting for the next chip. On Core AI, the engine describes one computation; Core AI builds what suits the chip it finds. There is **no chip name in our engine**, no table saying “on an M3, do this”. A Mac that does not exist yet runs the same code.

What is left to decide, we time. Where two ways of describing a block are both correct, the engine tries both once on your Mac and keeps the faster ([how](ENGINE.md#what-computes-each-format)).

### Good algorithms, written by the people who make the chip

A matrix product looks like three nested loops. A *fast* one depends on how the chip moves memory, how many numbers it takes at a time, and what it can do while it waits. Attention is worse. That is years of work, by people who can walk down the corridor and ask how the hardware behaves.

Core AI has [operations built for the common patterns](https://developer.apple.com/core-ai/), attention and normalization among them. So the engine says “attention”, not “a product, a division, a softmax, another product”. The more meaning you leave in the description, the more room the compiler has to be clever. We write less, and it runs better: we will take that trade any day.

We could still plug a kernel of our own into Core AI, which allows it. So far we have none: search `Engine/` and `App/` for a Metal shader, you will come back empty-handed.

### The Neural Engine, at last

Every Apple silicon Mac has one, and it is easy to leave it asleep through a whole render. Core AI opens it from the same Swift as the GPU, on the same memory.

So we put both to work **on the same block at the same time**: the Neural Engine takes some rows, the GPU takes the others, and the share moves from step to step until they finish together ([how](ENGINE.md#the-gpu-and-the-neural-engine)). When the GPU alone is faster, the Neural Engine is sent back to bed. We are not here to light up a chip for the screenshot.

### Improvements we did not write

When Apple improves a kernel, it comes with macOS, and every model gets it. That is the promise, at least, and the part of the bet we cannot prove yet: macOS 27 is young. What we can do is notice. A macOS update makes the engine measure your Mac afresh, so a faster way would be picked up without a new version of Siliconed.

## Our way of using it

<p align="center"><img src="images/engine-coreai.svg" width="900" alt="Who does what. Siliconed holds the models as data, writes the functions, counts the memory, shares the work and checks the result. Core AI compiles each function for this Mac, chooses the kernels, fuses the operations and runs them. The GPU and the Neural Engine compute, on the same memory. Weights go from the published file to that memory without entering the functions."></p>

Core AI runs functions very well. What it does not do is fit an image model larger than your Mac's memory into it while you browse the web. That part is ours, and it rests on four choices.

### The weights stay out of the function

By the usual road, a model is one file: the graph and its weights together. We split them. **Our functions contain no weights**; they receive them as arguments, like the picture itself.

It looks like a detail. Nearly everything else follows from it:

- **One function serves the whole network.** A transformer is dozens of blocks with the same shape and different numbers. We compile the shape once and change the numbers at each call.
- **A model may be larger than the memory.** Weights come in from the disk, serve, and make room for the next ones. The function does not notice ([the ring](ENGINE.md#the-ring)).
- **Your files work as they are.** A fine-tune from Civitai is other numbers in the same shape: nothing to convert, and nothing to compile again as long as its format is computed the same way.
- **A LoRA is one more argument**, computed beside the weights and never melted into them.

### Small functions, and a loop of our own

We could hand over the whole model as one big graph. We hand over a block, or a band of the picture, and write the loop around it in Swift. Between two calls the engine is back in charge: it can bring in weights, move rows from one unit to the other, show you a preview, or stop because you pressed Stop.

Core AI is excellent *inside* a call. The time between calls is where a program that knows the whole render can still help.

### Written in Swift, on your Mac

The engine writes its functions itself, for the exact size you asked for, on the Mac that will run them. No Python, no conversion, no download for each size.

A model comes in as data: a graph traced from its publisher's own code, and a short description of how its parts follow one another. From there the engine draws the functions. That is how one engine runs twelve models without knowing a single one by name; it does not even know what a picture is, and [a test](../Engine/Tests/SiliCoreTests/EngineTests.swift) fails if it learns.

This is also where we step furthest off the paved road. Apple's tools write Core AI's files from Python; we write the same kind of file from Swift. To be sure we speak the language properly, [the tests](../Engine/Tests/SiliCoreTests/CoreAIAssetTests.swift) compare what we write with what Apple's converter writes.

### Trust, then check

Core AI chooses the arithmetic's path; we answer for the picture. So every stage of every model is compared with its publisher's code, channel by channel, against bars set in advance. You can [run the checks yourself](VERIFY.md).

It is the other half of the deal. Letting someone else write your kernels is comfortable only if you would know the day one of them is wrong.

## What it costs

No bet is free. Here is the bill.

- **macOS 27, or nothing.** Anyone on macOS 26 stays on Siliconed 0.21.
- **The first time is longer.** A new function must be compiled, and that shows. The app does it ahead, while you write your prompt, and a light says so. On the 16 GB M1 Pro, Z-Image takes 79.3 s the first time, loading included, and 73.4 s after that.
- **The bits are not ours.** A macOS update may round differently. The same seed gives the same picture to the eye, not always the same file to the byte.
- **We cannot open the hood.** When something is slow, we cannot read the kernel. We time it, describe the computation another way, and time it again.
- **Its memory cannot be worked out on paper.** Core AI needs room of its own to work in. We read it while it runs, and plan the next render with it ([how](ENGINE.md#read-while-it-runs)).
- **The Neural Engine sometimes says no.** Some functions do not fit it, on some chips. The GPU then does the work alone, and the engine says so.
- **We depend on Apple.** If Core AI takes a wrong turn, we take it too. We think that risk is smaller than one developer keeping up with every chip Apple makes. You may disagree; the 0.21 kernels are still in the git history.

## If you are building on Core AI

What we would tell a friend, over a coffee.

1. **Start on the paved road.** Convert a model with Apple's tools and see how far it takes you. It may be all you need.
2. **Say what you mean.** Hand over an attention as an attention. If a computation is slow, suspect your description before the kernel. Ours was the culprit.
3. **Take the weights out if you repeat a block**, swap models or run short of memory. If you have one small model, leave them in: it is simpler.
4. **Make compilation part of the design**, not an accident of the first launch. Decide when it happens, and tell the user.
5. **Measure on an old Mac too.** The fastest form on an M5 is not the fastest on an M1, and most people do not have the M5.
6. **Do not assume the Neural Engine helps.** Time the work with it and without it. Beside the GPU, the two share the same memory, and one can slow the other.
7. **Keep a reference and compare with it.** Fast and wrong is very easy to reach.

Four lower-level lessons, each with its test, are in [What Core AI taught us](ENGINE.md#what-core-ai-taught-us).

## See it on your Mac

With the app open and a picture rendered:

```
silicontrol trace                     what each stage of the last render did, and what it held
silicontrol ceilings                  each of its operations alone: the least it can take on this Mac
silicontrol set neural-engine off     the GPU alone, to compare, until the app quits
```

In the code, in the order we would read it, all under [`Engine/Sources/SiliCore`](../Engine/Sources/SiliCore):

| | |
|---|---|
| `Program/Flow.swift` | a computation written by its meaning, no format named |
| `Program/Aicode.swift` | the same, turned into a Core AI function |
| `Program/Functions.swift` | functions written, compiled, kept, loaded |
| `Block/` | the GPU and the Neural Engine on one block |
| `Stage/` | the memory: planned, then held to |

The engine is a Swift package of its own, under Apache 2.0, and it does not know that it makes pictures. If you try it on something else, [tell us](https://github.com/gwenn-ha-dev/Siliconed/issues). And if you own a Mac we have never held, the 8 GB ones above all, [your times](https://github.com/gwenn-ha-dev/Siliconed/issues/new?template=times.yml) would test this bet better than anything we can write here.
