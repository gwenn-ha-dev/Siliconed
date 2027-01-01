English · [Français](RELEASE-NOTES.fr.md)

# Siliconed — release notes

## 0.40 · Dossen

The columns are gone. The window is now your image, edge to edge, with one line laid over its foot saying how it was made. Five more models, files taken in whatever format they come in, a second way to enlarge, longer videos and, if you ask for it, an assistant.

Rhossili had its turn. Dossen is a beach at Santec, in Brittany, where the sand runs out far when the sea is low.

### Coming from 0.35

- **Your library is read as it is.** Two files of 0.35 are no longer read, and are offered for removal: MiniMax H3's old DiT, and MOSS-Image's DMD LoRA. That LoRA is an ordinary one now, which the app downloads again (1.2 GB) if you want your 8 steps back.
- **MOSS-Image takes 50 steps** until you add that LoRA: about ten times longer (207 s against 22 s, in bf16 on the M5 Pro).
- **A LoRA an earlier version took may be refused**, when it cannot be applied whole: the Models window lists it, with the reason.
- The first render of each model compiles and measures again.
- **Still on 0.30?** On some Macs it quits at launch once a newer version is out: download this one and put it in its place.

### The image in the middle

- **One line asks for a render.** The prompt, **+** for images, then the settings as words (model, LoRAs, steps, size, seed), what the render will cost, how many images, and **Generate**. A click on a word opens that setting alone; **All Settings…** (⌥⌘R) lays them all out in a panel you can put beside the image or on another screen.
- **The line holds the recipe of what you are looking at.** Open an image and its prompt, model, settings and seed are there. Change anything and it is a new image: the line says so, and ⌘Z or **Back to Its Recipe** gives it up.
- **The gallery, as in Photos.** Zoom out of the image and the whole session is there, oldest first, the renders waiting included. A **star** (the **.** key) keeps images aside: show them alone, and clearing the gallery spares them. Two to four images compare, with what changed from one to the other written under them. ([#24](https://github.com/gwenn-ha-dev/Siliconed/issues/24), thanks to caleb-reyes-op)
- **Presets.** The line as it is set, under a name: model, files, LoRAs, steps, guidance, solver, size, never the prompt, the seed or an image. Export one as a file, drop it back.
- **Bracketing goes further.** Beside seeds, prompt words, LoRAs and the starting image, the yellow ± now varies the guidance and the DiT file, so the same image can come out in int8 and in bf16, side by side.
- **Information** (⌘I) lays over the image what it cost: a row per stage with its time, its memory, its file, and whether the GPU, the Neural Engine or both computed it.

### Five new models

- **Ideogram 4.6**, for lettering, posters and layouts, from a plain prompt or a JSON caption that places each element; 12 steps. Its publisher hands the image model only to an account that accepted its license: you download that one file yourself and import it, the app fetches the rest. Ideogram Non-Commercial license (commercial use under $1M annual revenue). ([#26](https://github.com/gwenn-ha-dev/Siliconed/issues/26), thanks to switchpants)
- **FLUX.2 klein 4B and 9B**, 4 steps. The 4B is Apache 2.0; the 9B is under the FLUX Non-Commercial license.
- **MOSS-Image Base** and **Kromoss** (lodestones' fine-tune of it), both Apache 2.0, 50 steps with guidance.
- Ideogram 4.6 and FLUX.2 klein render from text or from a starting image; their editing is not offered yet.

### Not only turbo

- **MOSS-Image renders as its publisher does**: 50 steps at a guidance of 3, two evaluations a step. As a bonus, 8 steps under lodestones' DMD LoRA, which the app now offers to download in one click. MiniMax H3 does the same with its publisher's 49 steps, or 4 under a turbo LoRA.
- **Guidance** is in the line for the models that guide (the MOSS-Image models and Kromoss), from 1 to 10. There is no negative prompt box.
- **A distilled LoRA brings its steps** when its file name states them, with its strength and, on a model that guides, a guidance of 1. Steps and solvers (Euler a, DPM++ 2M, UniPC, on the models that take them) are no longer Beta options.

### Your files, component by component

- **A text encoder, a DiT and a VAE are three files, each in its own format**, read from its header and never from its name. Pick them one by one and any mix renders. Our two stacks, `float` and `int8`, are the ones we check against the reference; your mixes are yours to judge.
- **More formats read**: GGUF (q5 and above computed in bf16; mostly q4 and below requantized to int8 as it is read, and the menu says so), NVFP4, ComfyUI's int4 and grouped 3 to 6 bits, DiTs that keep q, k and v apart. Text encoders and VAEs import too, not only DiTs and LoRAs; an encoder published without its vision part borrows that of the one installed.
- **fp8 is computed in int8.** A DiT or a text encoder in fp8 at one scale a matrix is quantized to int8 as it is read, in memory, the file unchanged, as NVFP4 is; beside layers in floats it unfolds to bf16. A VAE in fp8 is still computed in bf16.
- **Fine-tunes** import for Ideogram 4.6, FLUX.2 klein and MiniMax H3 as well.

### Enlarge, redrawn

- **Enlarge › Detailed ×1, ×2, ×4** with Kandinsky ImageSR 2.0 (MIT), a model of its own, installed from the Models window. It redraws the detail tile by tile, with a **Creativity** from 0 to 8, waits in the queue and stops like a render. It takes your own photos too. Apple's Fast ×4 stays. A 1024 × 1024 image ×4 takes about 1 min 12 on an M5 Pro.

### MiniMax H3 and H3-Image

- **Videos of 5, 10 or 14 seconds**, with their sound. Export one in HEVC, H.264 or ProRes whatever it was rendered in, and its sound alone as a WAV or an M4A. The player no longer covers the picture: a click plays or pauses.
- **The publisher's own DiT** replaces the 8-step distillation of 0.34: 49 steps by default, which is long, or 4 with the turbo LoRA the app offers. That is a new file to download (21 GB); the old one is offered for removal.
- **No more three-image limit.** An edit, with MiniMax-H3-Image as with Qwen-Image-2.1, takes as many images as its text encoder reads; past that it is refused before it is queued, with its figures. ([#29](https://github.com/gwenn-ha-dev/Siliconed/issues/29), thanks to phrozen)
- **A short instruction** given to H3-Image is now written out by the writer, with the pictures in view.
- Both licenses still exclude territories: they are granted outside the European Union, the United Kingdom, the Republic of Korea and the United States. Read them before installing.
- Neither is in beta anymore.

### The writer, and an assistant if you want one

- **Rewrite** sits beside the prompt, its text appearing as it is written, and it now sees the line's starting image. About 24 tokens a second on an M5 Pro, once it has read the request.
- **The assistant**, in beta and off until you turn it on in Settings (it needs the writer): ⌘K, say what you want in your own words. It picks the model, LoRAs and size among what is installed, writes the prompt and sets the line. It works from the image on the screen (“the same at night”), acts on images (crop, enlarge, star, save, undo) and chains several steps after you press Return; for the rest, it says where to do it. Its instructions are yours to rewrite, up to making it a plain conversation. It runs on your Mac, like the rest.
- **Settings › Writer** shows what the writer and the assistant are told, to change or restore.

### silicontrol

- `ask`, `line`, `preset`, `star`, `information` and `compare` are new, and so are `lora note` (what a LoRA does, told to the assistant), `gesture` (clicks and keys, for scripts that try the window), `ceilings` (the least each operation of the last render can take on this Mac) and `witness` (whether the Mac has slowed since); `add` takes `--guidance` and `--seconds`. `set` now sets the whole line (model, steps, size, seed, LoRAs, each component's file), and `enlarge --detailed` redraws from a terminal. `silicontrol help all` lists every command.

### Under the hood

- **A model is now data**: a manifest and its publisher's pipeline traced to a graph, from which the engine draws every computation. The hand-written code of each model is gone.
- **The VAE in 16 bits** is computed in bf16 or in f16, whichever this Mac does faster.
- **Times** on the Mac mini M5 Pro, 1024², 8 steps, the model loaded, 0.35 → 0.40: in bf16, Z-Image 22.8 → 22.0 s, Anima 7.9 → 7.4, Krea 2 46.5 → 42.6, MOSS-Image under its 8-step LoRA 23.4 → 21.6, Qwen-Image-2.1 29.3 → 29.0; in int8, 16.9 → 15.7 s, 7.4 → 7.1, 26.5 → 26.4, 19.4 → 15.5, 19.4 → 17.9. The 16 GB M1 Pro and the newcomers: [Numbers](ENGINE.md#numbers).
- **The Machine window** reads at a glance: one color per role, three figures at the top. Increase Contrast is honored throughout.

### Render on another Mac

- **What the window does here, it does there**: Rewrite and Describe by that Mac's writer, your presets, rendering next or right now, changing a render that waits, Enlarge › Detailed, installing the writer and the enlarger. Two things stay out: the assistant (and `silicontrol ask`), and what that Mac alone does with its own disk (opening, moving or showing its library, freeing the files it no longer reads, erasing what Core AI compiled). Your renders never jump ahead of another Mac's.
- **`silicontrol` follows**: `install`, `import`, `uninstall`, `trace`, `ceilings` and `witness` act on the Mac you follow. A removal still waits for a click there.
- Both Macs on 0.40.

### Removed

- **The rack, its cables, the history column, the Prompt Lab and the Chain inspector.** The line, the gallery and Information take their place; `silicontrol rack` goes with them, and ⌥⌘R now opens All Settings.
- **The Neural Engine and Glass switches.** The engine alone decides what the Neural Engine takes (`silicontrol set neural-engine off` still forbids it, for a diagnosis, until the app quits).
- **The Write Out Short Prompts switch**: short prompts are still written out; turning it off is now `silicontrol set short-prompts off`.
- **Standard and Compact** as names, and as whole versions: files now, `float` and `int8`. In your scripts, `--standard`, `--compact` and `--variant` become `--float`, `--int8` and `--stack`, `variant` becomes `stack` in `silicontrol`'s answers, and `set glass` is gone.
- The `siliconed` command of a source build: `silicheck` for the checks, `silicontrol measure` for times.

### Fixed

- **A long text with no space** no longer freezes the window.
- **A broken computation is reported**, not saved as an image: a text encoding or a decoder that comes out non-finite fails the render.
- **A compiled function Core AI refuses to load** is erased and compiled again, and the render starts over, once.
- **A render waits** for another program's render instead of failing.
- **Imports** read each file whole or refuse it, two files of the same name are both kept, and a Finder-locked file imports.
- **Your files are safer**: moving the library removes only what was copied, and uninstalling a model whose folder is a link never deletes what is behind it.
- **Between two Macs**, restarting the lending Mac no longer loses the images your window holds.
- **Undoing a removal** puts each image back in its place, even when a render finished meanwhile.
- A busy download server (429) is asked again after the delay it gives; an image dragged to the Finder counts as saved.

## 0.35.1 · Rhossili

Two fixes.

- **A long LoRA stack no longer keeps an image from being saved.** A file name now stays under 200 bytes: the LoRAs are written whole while they fit, the rest become `lora+N-<hash>`, so two different stacks still get two different names; the size, the seed and the variations stay at the end, and the PNG keeps the whole stack. Every save follows it: Save…, Export…, Save Every Image To…, `silicontrol save` and `add --out`. ([#27](https://github.com/gwenn-ha-dev/Siliconed/issues/27), thanks to caleb-reyes-op)
- **A long prompt pasted no longer spills over the boxes below it**, nor freezes the window. The field measures its height on a copy of its text, never on the field shown: the column's scroller coming in no longer leaves it at its least height. ([#28](https://github.com/gwenn-ha-dev/Siliconed/issues/28), thanks to phrozen for the analysis)

## 0.35 · Rhossili

Almost nothing new on screen this time: 0.35 happens under the hood. The engine is rewritten on simpler paths: each model gives its recipe and nothing else, and the engine chooses how to compute it, stage by stage, on your Mac. Around it: the writer on the Mac you follow, the machine's compute drawn live, and the debts that had piled up, paid.

Still on Rhossili's sand, the tide out, the beach swept clean.

### The engine, simpler

- **A model gives its recipe, the engine chooses the arithmetic.** Each model is written once, its steps with no number format in them. On each Mac and for each block, the engine measures whether the GPU computes it faster in the file's own format (bf16 for the Standard, int8 codes for the Compact) or in f16 under its guard, once, at the preparation, and keeps to it: a Mac mini M5 Pro and a 16 GB M1 Pro no longer compute the same model the same way, each the way it runs fastest, never below the precision of the reference.
- **The Standard beside the Neural Engine.** 0.34 left it out; 0.35 brings it in. The Neural Engine takes its share of a block's rows in f16 while the GPU keeps its own format, and the share moves step by step during the render, toward the split predicted to finish first. The GPU alone is one share among the others, kept where it wins.
- **The engine groups a model's steps** into Core AI functions itself, cutting only where a step reads whole what came before or where the unit changes: a model writes its steps as fine as their meaning wants, at no cost.
- **Inside the memory limit, at its smallest.** Under a 4 GB limit, the renders that stopped there now finish inside it, on the Mac mini and on the 16 GB M1 Pro; those that cannot fit (Krea 2 and MOSS-Image in Standard) are refused before anything runs, with the figure.
- **A fine-tune with a deeper DiT imports in every family**: the depth is read from its file.
- **Krea 2's LoRAs that adapt its edges** (`img_in`, the text fusion's projector, `txt_in`) are computed beside their products instead of refused.

### The writer, wherever it is

- **Rewrite and Describe on the Mac you follow**: while following another Mac, the prompt is written by that Mac's writer, token by token in the field, and the image is described there; they wait while that Mac renders, and a render that starts there stops them.
- **The writer installs alone**: Qwen3-VL-8B, Standard or Compact, its license read first, without Qwen-Image-2.1. Rewrite, Describe and MiniMax-H3-Image's short prompts work with it alone; Qwen-Image-2.1 installed later does not download it again.
- **A prompt that comes out of Rewrite is rendered as it is**, not written out a second time before MiniMax-H3-Image reads it.

### MiniMax-H3-Image at 2048² (issue 20)

- **At 2048², skin and fabric can come out crusty**, on every seed tried. The model is at its best around 16 megapixels, by its publisher's own word, and 2048² is the bottom of its range: its card now advises 4096². Generate also offers, as a second zone, the community's workaround, said on screen as one: the same prompt rendered as an edit of a black picture, which draws a visibly cleaner face at 2048². Still in beta.

### The Machine window

- **The compute rate, live**: the engine spreads each call's work over 20 ms buckets, and the Machine window draws TFLOP/s beside the memory as the render runs, each unit as its own area, through another Mac and in `silicontrol trace` alike. A render's time is unchanged, measured before and after.
- **The Neural Engine's weight copies** appear in the trace as the CPU's steps, with what the Neural Engine waited for them.

### Series, LoRAs, subjects

- **A series that varies the solver or the starting image's strength renders in one pass**, as seeds did: one DiT, one decoder, each cell walked by its own solver.
- **No more limit on LoRAs**: as many as the memory limit holds; past it, the render is refused before it starts, saying why.
- **A typed LoRA strength goes past the slider's range** (0 to 1.5, −1.5 to 1.5 with the Beta option), as `silicontrol add --lora name:strength` always allowed: one rule for both.
- **Named subjects show under every model**, dotted when the model reads no image, and each carries the ✕ of the other images on hover.

### Removed

- **Detail** (Normal · More · Most). Judged again at the sizes the models render, 1024², it changed some images more than it refined them: gone from the rack, from `silicontrol` (`--detail`), from grids and series. An image that carries it reads as before.

### Fixed

- **A model is said prepared only when its whole preparation ran**: a piece that failed or was erased leaves it to be prepared again, another version installed is prepared again, and erasing the compilations takes the mark away.
- **MiniMax-H3-Image's decoder is prepared on the latent it decodes**, not on the DiT's grid, and its references' vision tower is prepared too.
- **On a cut link to another Mac**, Stop, Remove, a deletion and a license answer that were lost say so, and ⌘Z does not record them. Cancelling stops a DiT that is still opening.
- **Model Prompt** opens in the inspector at the first click.
- The loops that checked every 100 to 500 ms (the compute, a library move, the Prompt Lab, the writer) now observe instead.

### Render on another Mac

- Both Macs on 0.35.

## 0.34 · Rhossili

MiniMax H3 is on your Mac. Both of them: **MiniMax-H3-Image**, the 33-billion-parameter image model that wants 4 megapixels and up and reads a full page of description, and **MiniMax H3**, the video model that writes its own soundtrack. Same DiT trunk, same 32-billion-parameter text encoder, written once into the engine for the two. A 2048² image in under 40 seconds on a Mac mini, a 5-second clip with its sound in under 8 minutes, both inside Siliconed's memory limit, nothing sent anywhere. Both are in beta: they are new here, and they will move.

Still on Rhossili's sand. The tide brought something big in this time.

### MiniMax-H3-Image (beta)

- **2048² is where it starts.** The model draws nothing under 4 megapixels, by its publisher's design: Siliconed offers its own sizes only, two per proportion, from 2048² up to its 16-megapixel 4K (with Size in Two Scales on, the 4K row appears, for this model alone). On the Mac mini M5 Pro, Compact, 6 steps: **2048² in 38.5 s** with the model loaded, 42.8 s with the load; **4096² in about 4 minutes** (228.6 s, the first one).
- **It holds under a 24 GB Mac's limit.** Rendered under a 16 GB memory limit, a 24 GB Mac's: the engine keeps 32 of the DiT's 50 groups and reads the 18 others through its ring at every step, 37.7 s on the Mac mini, never past the limit, nothing swapped. On a real 24 GB Mac those groups come from the SSD rather than from the file cache: not timed there yet. Your reports are welcome.
- **The publisher's own 6 steps**, its per-step heads and its schedule, on Comfy-Org's int8 weights (the DiT, and Qwen3-VL-32B cut after its 50th layer, as the model reads it). Each stage checked against diffusers before a pixel was trusted ([Verification](VERIFY.md)).
- **Editing, with up to three images.** Drop one to three pictures in the Images box and say what to change: « <Picture 1> » and its siblings, as MiniMax writes them. One reference at 2048², 75.7 s; three, 138.6 s. An edit too long for the model (beyond its 4,096 text tokens, a wide panorama does it) is refused before the render, with its reason.
- **A short prompt is written out first.** MiniMax's own service rewrites every prompt into a detailed description before the model reads it, and the model shows why: at 2048², the same subject in 11 to 92 tokens came out with faulty hands, at 168 tokens and more it came out clean. So, as MiniMax does, a prompt under 200 tokens goes through the Prompt Lab's writer before the render, in the style the model was trained on (`silicontrol` gives what the model read as `model_prompt`). On by default: Settings › Prompt Lab › Write Out Short Prompts, or `silicontrol set short-prompts`; off, a prompt under 150 tokens is refused rather than rendered badly.
- **Your LoRAs**: ai-toolkit's, on the blocks and the refiner. **Step previews**, as every model has.
- Compact only (about 50 GB on disk). **MiniMax-H3-Image Community license** (commercial under $1M annual revenue, territorial exclusions), shown in full before it installs: read it, it says where the model may be used. No image of it in these notes or on the site, on purpose.

### MiniMax H3: video, with its sound (beta)

- **A short film and its soundtrack from one description**: 5 seconds, 124 frames at 24 per second, stereo sound at 32 kHz, generated together by the same DiT, in 896 × 512 and 1024 × 512, their portraits, and 672² and 704² squares. On the Mac mini M5 Pro, 1024 × 512 with its sound: **7 min 39 s** (459 s; 8 steps of about 49 s, then 54 s to decode and write the film, in ProRes 422 HQ).
- **From one image, or between two.** Give a first frame, a last frame, or both: the video starts there, ends there, or travels from one to the other. A Qwen-Image-2.1 edit makes a fine last frame for its own original.
- **Written as you like it**: an MP4 in HEVC and AAC by default, in H.264 to play everywhere, or ProRes 422 HQ in a .mov for editing, chosen before the render; the sound can be saved alone as a .wav. The video lives in memory like an image, nothing written to disk without your gesture.
- **The 8 steps are Wuli's** distillation of the publisher's DiT (int8 by sandpies): a community recipe, hence the beta, until MiniMax ships its own. Your LoRAs too (musubi-tuner's).
- Compact only. **MiniMax H3 Community license** (commercial under $20M, territorial exclusions), shown in full before it installs. No video of it published by us either.

### Your settings, kept (issue 21)

- **Each model keeps its own settings**: its LoRAs and their strengths, its steps, its solver, its size, found again when you come back to it and at the next launch; the last model reopens. Never the prompt, the seed or the images: those are what you made, and they stay incognito. A LoRA moved away, a model uninstalled, a solver or a size no longer offered: quietly dropped, the rest kept.
- **A size by proportion and megapixels**: the size field takes `21:9@1.5` and works out the sides, at the model's multiple (1920 × 832 for Qwen-Image-2.1). `silicontrol add` and `grid` take it too.
- **« Custom » once**: a size outside the table shows one menu, not two.

### Compare (issue 22)

- **An edit against its original gets the three ways two images get**: side by side, the curtain, the switch, the same remembered choice, the selector beside the Compare with Original button. It used to inherit the switch from a pair, with no way out of it.

### Fixed

- **A render that cannot run is refused before the queue**, not in the middle of it: each model's rule is applied to the job's sides and images before it is queued, from the window, `silicontrol add`, `grid`, `again`, `vary` and another Mac alike. Gone: an H3-Image edit failing at the encoder, a 20-pixel reference, an 8,400-token prompt, `again` on an edit whose reference file has moved (it now says to put the file back).
- **Quitting during a render asks first**, and says what would be lost (the render, the queue, the images not saved, the named subjects). ⌘Q, the menu and a `quit` from outside take the same decision; an open sheet no longer refuses the quit in silence.
- **The welcome lays its cards in even rows** and scrolls when the window is short: with seven models, the last row no longer slipped under the edge.
- `silicontrol`: a bare number that can be a side is a square (`2048 11` is 2048², seed 11); `reuse` of a PNG without references drops the previous edit's images; `{a|a}` is refused instead of queuing the same job twice; `save x.gif` is refused instead of making a folder; the engine's errors are said in the app's language; `snapshot` captures the real window (with the screen recording permission) or refuses, never an empty image.
- The Machine window builds its timeline once per render, and says « Neural Engine » under the pointer.
- The French text gets its French spaces: non-breaking before a colon, narrow before ; ? ! and inside « ».

### Not yet: the Standard under the Neural Engine

0.33 said the rule that makes the Standard compute in f16 under the Neural Engine would go back on the table for 0.34. It did, for two nights: the rewrite is not ready, and nothing of it ships. The five models of 0.33 render exactly as in 0.33, at its times ([Numbers](ENGINE.md#numbers)); with the Neural Engine off, the Standard still renders in bf16 on the GPU.

### Render on another Mac

- Both Macs on 0.34.

## 0.33 · Rhossili

Wow, there are a lot of you running Siliconed, and nobody is more surprised than I am. Sorry for putting you through so many changes deep in the engine, one release after another: I am exploring Core AI like a kid let loose in a workshop. Then again, this is open source at 0.x, so we own it!

Still on Rhossili's sand, where the tide rewrites the beach twice a day: 0.33 no longer stops at the second render on 16 GB Macs, compiles Core AI's functions before you render instead of during the render, gets a Mac's first render done sooner, and shows the machine at work in a window of its own.

### Fixed

- **The second render no longer stops the engine on 16 GB Macs.** 0.32 could die at the second render of Krea 2 and Qwen-Image-2.1 Compact on a 16 GB M1 Pro, and once on the Mac mini: two threads waited on Core AI's stream at once. The stream is now touched by one thread at a time.

### Faster

- **Core AI compiles before you render.** Once the form rests on a model and a size for a second and a half, the engine compiles in the background what that render will need; after an update of the app or of macOS, every installed model is compiled at launch for 1024², on battery too. A first render no longer waits on Core AI: Anima Standard's first render at 1024² on the Mac mini, 19.1 → 12.5 s (8.8 s warm). Core AI's light at the foot of the column says when it compiles.
- **A Mac's first render no longer times the GPU alone where it cannot win.** Each Mac measures once how much faster its GPU runs alone than beside the Neural Engine, and the GPU alone is tried only where that could pay: on the 16 GB M1 Pro, Z-Image never tries it. There it took two of a render's eight steps, each 90 % slower: Z-Image Compact at 1024² on the M1 Pro, the eight steps of a first render at a new size 84.0 → 68.1 s, of the very first render on the Mac 89.6 → 73.6 s.
- **The decoder renders at its widest bands from a Mac's first image**: the preparation reads once what its bands hold on this Mac, where the first render fell back to the narrowest. Z-Image Compact's first render on the Mac mini under a 10 GB memory limit, 24.2 → 21.0 s.
- **The Neural Engine's share is followed at every step**, on a curve of what each share costs, and moves where the gain pays over the steps left.
- **The Neural Engine starts sooner in each step**: the GPU's work that leads to it runs in two calls, and the first one's rows go to the Neural Engine as soon as they are done. Qwen-Image-2.1 Compact at 1024² on the M1 Pro, 5.2 % faster a step.
- **Anima Compact shares every block with the Neural Engine**: 3.6 % faster a step on the M1 Pro, and 4.9 → 4.5 GB of memory at most.
- **Less time between the stages**: the DiT opens while the text encoder runs and the decoder beside the last step, where the memory limit holds both; a stage's close waits for nothing. Outside the computation, about 2.6 s less for Qwen-Image-2.1 Compact on the M1 Pro and 1.8 s less for Anima Compact; Qwen-Image-2.1 Compact on the Mac mini, 1.63 → 0.63 s.
- **Times** on the Mac mini M5 Pro, 1024², 8 steps, the model loaded, in Compact: Z-Image 16.2 → 16.3 s, Anima 8.2 → 8.5, Krea 2 27.8 → 27.8, MOSS-Image 18.1 → 18.0, Qwen-Image-2.1 21.0 → 21.6. On the 16 GB M1 Pro, in Compact, measured again at last: Z-Image 74.3 → 72.0 s, Anima 37.2 → 35.0, MOSS-Image 84.4 → 74.0, and Krea 2 118.1 s and Qwen-Image-2.1 87.8 s where 0.32 stopped at the second render ([Numbers](ENGINE.md#numbers)).

### Slower, and we say so: the Standard under the Neural Engine

- **With the Neural Engine on, the Standard now computes in f16 from end to end**, its functions shared by the GPU and the Neural Engine, where 0.32 could still keep bf16 on the GPU alone when that was faster. On the Mac mini, the Standard: Z-Image 21.7 → 23.8 s, Anima 7.7 → 8.6, Qwen-Image-2.1 29.4 → 31.2, Krea 2 41.1 → 41.9, MOSS-Image 21.7 → 22.1. For Anima Standard, the Neural Engine off (Settings › General) renders it in bf16 on the GPU: 0.84 s a step against 0.95. The rule goes back on the table for 0.34.

### The app

- **The Machine window** (⌥⌘U, Window › Machine, or a click on Core AI's light): the Mac (its model, chip, memory and macOS) and how much of it Siliconed may hold; Core AI, what compiles now and next, what is compiled for this Mac, its weight and Erase…; and the render on one time axis, its memory (the base, the model's weights, the intermediates, under Siliconed's limit) and its compute in TFLOP/s: the text encoder's, each DiT step's with the Neural Engine's and the GPU's apart, and the VAE's.
- **Core AI's light** at the foot of the column, facing Generate: lit while Core AI compiles, the word « compiling » filling as a preparation goes. The preparation's lines in the rack and on the welcome are gone.
- **Debug Live** (in the Machine window, or `silicontrol set debug-live on`): the engine's trace of a render, each unit's busy time and where it waited, read with `silicontrol trace`. Off at every launch; no measurable cost (+0.05 % a step).
- **The Chain inspector** keeps the stages, the queue, the last image and the session, and the Neural Engine's share bar.
- **`silicontrol status`** says `preparing` (what Core AI compiles, n of N, the models after it) and the last step (`cycle`: the Neural Engine's rows, the seconds, the TFLOP/s); `calibrating` is gone.
- **Render on another Mac**: both Macs on 0.33.

## 0.32 · Rhossili

Still on Rhossili's sand: 0.32 gives the Prompt Lab's writer back to 16 GB Macs, renders the fine-tunes Civitai publishes in fp8 and fp16, and gets a model's first render on a Mac done sooner.

### Fixed

- **Rewrite and Describe wrote « !!!! » in the Compact** (issue 19), so on the Macs that run the writer in its Compact, 16 GB ones first: its last layer lost its scales when it fit in one piece, and every word came out as the first of the vocabulary. Fixed, and a word is a little faster to write (94.4 → 90.4 ms on the Mac mini M5 Pro).
- **On a Mac that had measured nothing yet, Anima's and Krea 2's decoder stayed at its narrowest bands**, render after render: 2.6 s a decode at 1024² where its widest bands take a fraction of it. Anima Standard at 1024² on a fresh Mac mini: 9.5 → 7.7 s from the second render.
- **The image no longer moves on the canvas during a render**: the bar under it (the progress, then the image's actions) lies over its foot, and changes height without pushing it.
- **An interrupted download says what it will really fetch again**: the pieces already whole are kept, and the Models window (and `siliconed library install`) gives apart what is left to download and the room the disk still has to give.

### Your models

- **Fine-tunes in fp16 and in ComfyUI's « scaled » fp8 render**, read as the bf16 they hold (an fp8 weight is its codes times its one scale); an int8 fine-tune whose small tensors are in fp16 renders too. An fp8 with one scale per row is still refused, by name.
- **The first render of an imported fp8 or fp16 is as fast as a bf16's**: a Krea 2 in fp8, 1024², 8 steps on the Mac mini, 212 → 45 s, the same velocities to the bit.
- **A model deeper than its family is refused by name** at its import, instead of rendering a wrong image on its first layers: « Fn-Moment-Anima-29B-V5.safetensors has 40 layers where Anima Turbo has 28: not supported yet, coming soon. » (`import_deeper_model`).

### Faster

- **A model never rendered on this Mac starts at the Neural Engine share this Mac kept for the others**, where it started at half: Krea 2 Standard's first render at 1024² on the Mac mini, 45.3 → 39.7 s.
- **The Compact times the GPU alone within its first render**, so the second render no longer tries it: it renders at the faster way from the start. A choice between two ways changes only for 3 % or more, no longer by turns on noise.
- **Times** on the Mac mini M5 Pro, 1024², 8 steps, the model loaded. The Compact: Z-Image 18.3 → 16.2 s, Anima 9.1 → 8.2, Krea 2 30.5 → 27.8, MOSS-Image 19.7 → 18.1, Qwen-Image-2.1 24.0 → 21.0. The Standard: Z-Image 23.1 → 21.7 s, Anima 7.9 → 7.7, MOSS-Image 23.0 → 21.7, Qwen-Image-2.1 32.4 → 29.4, and Krea 2 39.6 → 41.1, slower, not yet traced. The 16 GB M1 Pro's are still 0.30's ([Numbers](ENGINE.md#numbers)).

### The app

- **« Core AI compilation… »** replaces « Preparing for this Mac, once… » while Core AI compiles a model's functions, and the Chain inspector gives its time. Under the DiT, the inspector shows each step of a first render: the Neural Engine's share, its seconds, the Neural Engine's and the GPU's, the trial's steps marked, then the share kept. `silicontrol status` says `calibrating` meanwhile.
- **A starting image renders on another Mac**: the window offers the start image, Render Again and the variations on a followed Mac as it does on its own.
- **View › Zoom In, Zoom Out, Zoom to Fit from the command line**: `silicontrol zoom in|out|fit`, the menu's gesture, on the image or a series' cells.
- **Render on another Mac**: both Macs on 0.32.

## 0.31 · Rhossili

Still on Rhossili's sand: 0.31 is the engine of 0.30 made faster, the Compact first, and held closer to its memory limit.

**From 0.30, download 0.31 from the [site](https://gwenn-ha-dev.github.io/Siliconed/).** 0.30 does not tell you about it: on some Macs its « new version » panel closed the app at launch, so 0.30 no longer sees any new version. 0.31 fixes the panel, and from it on the app reads every published version again.

### Faster

- **The Compact computes int8 × int8 on the GPU.** Core AI's own integer product now multiplies the Compact's published codes with the activation brought to int8 row by row, the recipe of its int8 reference; the Neural Engine's rows keep their W8A16, on a copy of the codes laid out for it. A step of the DiT at 1024² on the Mac mini M5 Pro is 10 to 40 % faster than in 0.30, for the five models. The Compact now buys time as well as memory, where 0.30 said it bought only memory ([Numbers](ENGINE.md#numbers)).
- **The decoder keeps the GPU busy**: its bands run two calls in flight instead of one at a time, while the CPU prepares the next. The VAE at 1024² on the Mac mini: Z-Image 1.25 → 0.89 s, Qwen-Image-2.1 1.67 → 1.26 s, Anima and Krea 2 0.77 → 0.48 s, MOSS-Image 1.32 → 0.92 s, the same pixels to the bit.
- **A size never rendered decodes at full pace from the first image**: its bands are sized from what the other sizes held on this Mac, where 0.30 fell back to the narrowest bands (4.5 to 8 s for the VAE at a new size).
- **The Neural Engine is kept only where it helps**: the engine also times each model on the GPU alone and keeps the faster. On the Mac mini, Anima and Krea 2 now render on the GPU alone. The first renders of a model at a new size each try one way before the fastest is kept.
- **Times** on the Mac mini M5 Pro, 1024², 8 steps, the model loaded. The Compact: Z-Image 23.8 → 18.3 s, Anima 10.2 → 9.1, Krea 2 46.9 → 30.5, MOSS-Image 24.7 → 19.7, Qwen-Image-2.1 32.2 → 24.0. The Standard: Z-Image 23.8 → 23.1 s, Anima 7.9 → 7.9, Krea 2 43.2 → 39.6, MOSS-Image 25.7 → 23.0, and Qwen-Image-2.1 29.7 → 32.4, slower. The 16 GB M1 Pro's are still 0.30's ([Numbers](ENGINE.md#numbers)).

### The memory limit, held tighter

- **Never past the limit at a height never read.** In 0.30, a DiT's calls at a height the Mac had not measured yet were estimated by scaling another height by its rows, which could fall short (by up to 650 MB on the Mac mini); a decoder's narrower bands too. Both are now bounded from what the functions hold, never below a measure.
- **The limit holds from one render to the next.** Memory macOS still bills after it is freed is handed back before each stage is planned, so that the third render of a session plans like the first.
- **The decoder is judged before the DiT**: a decoding that cannot fit is refused before the minutes of the DiT, not after them. If a decoding is stopped anyway, the DiT's result is kept and decoded once more, without running the DiT again.
- **A larger image is judged from the smaller ones.** At a size larger than any this Mac rendered, what each stage will hold is predicted from the sizes it did, and a render that cannot fit is refused up front, with the number it is short by. At a size with nothing to go on, the render goes ahead under the limit's watch.
- **A form that once stopped at the limit is tried again under a larger one**: raising the memory limit in Settings lets it run again, where 0.30 never took it back.
- **An update keeps what this Mac learned** of a stage's memory, as long as the stage computes the same way.

### Fixed

- **Under the Neural Engine, the first step of a render was slightly off** (2.8 % from the GPU alone): a buffer was read before the GPU had written it. Fixed.
- **A MOSS-Image fine-tune whose file names its tensors under a prefix** imported, then would not render; it renders now, as the other four models' did.
- **A Qwen-Image-2.1 that renders only black or broken images after an update from 0.21** (issue 17): the files a model's versions share (tokenizers, VAE) are now checked once against their published bytes; a damaged one is removed and downloaded again on its own.
- **A render that goes wrong says where**: a non-finite result turns the DiT's box red, not the VAE's, and is never decoded; an image lost among several seeds is said, by its seed and its stage, the others kept, and the progress still reaches its end.
- **Krea 2 reads LoRAs under diffusers' names again** (issue 17), with the ones that adapt the timestep and the last layer: the 4-step distillation LoRA that 0.21 applied and 0.30 refused renders again.
- **A long prompt pasted no longer spills below its box** (issue 18), with scroll bars always shown.
- **Reuse These Settings and Render Again bring back the image's own edit images**, and none for an image made from noise, instead of keeping the Prompt Lab's.
- A series' grid follows the window as it shrinks as well as grows; Settings no longer leaves half its window empty under the Prompt Lab; the Prompt Lab's image tiles sit side by side; the edition's name stays readable over a pale sky; a grid keeps a LoRA's name after the rack changes model; the detached Chain panel keeps its minimum size.

### The app

- **The Neural Engine switch replaces Precision** (Settings › General), on by default: it never chose a precision, only whether the engine may use the Neural Engine. 0.30's Exact becomes the switch off. `silicontrol set neural-engine on|off`; `siliconed check --neural-engine off|on|ROWS`.
- **The seed: a Fixed box beside the field and the dice.** Off, the field shows greyed the seed the last render drew, selectable to copy, and « — » before the first; checking Fixed keeps it. The Seeds bubble says which seeds it renders (3 seeds: 9402 to 9404).
- **⌘0 gives a series' cells back to the window** after you sized them by hand.
- **Every greyed button says why** when the pointer rests on it.
- **The disk image** opens on a background of its own.
- **`silicontrol`**: a `--flag` a command does not take is refused by name, wherever it stands, and a prompt that begins with `--` goes after a lone `--`; `add` and `grid` fill the rack as a click does, without the series it held before, `grid` with the seed it drew; `measure` reports the Neural Engine switch and the memory limit (two more columns in its TSV); `set precision` is gone, for `set neural-engine`.
- **Times from your Mac**: an issue form takes what `silicontrol measure` prints, the 8 GB Macs first ([the form](https://github.com/gwenn-ha-dev/Siliconed/issues/new?template=times.yml)).
- **Render on another Mac**: both Macs need 0.31.

## 0.30 · Rhossili

The first edition named after a beach: Rhossili, three miles of sand at the end of the Gower peninsula, in Wales. Every edition gets its own, somewhere on the Atlantic coast between Ireland and Galicia; the name shows at the right of the window's bar and in “About”. From 0.21 to 0.30, the jump says the break: a new engine, and a new window.

### Core AI

Siliconed used to carry its own Metal kernels, tuned chip by chip and measured on each Mac before its first render. From 0.30 it computes on **Core AI**, the runtime Apple ships in macOS 27: Apple writes and tunes the kernels for every chip, the GPU and the Neural Engine alike, and Siliconed keeps what is its own — the models, their memory, their proof. **macOS 27 is required**; on macOS 26, 0.21 remains the last version.

- **Apple's kernels, on every chip.** Each model is a few Core AI functions written in Swift and the loop that calls them: no kernel of ours to maintain, no table of chips, nothing measured before the first render. A new Mac, a new macOS, and Core AI brings what suits them ([The engine](ENGINE.md#core-ai)).
- **The Neural Engine works on every model.** Its share of each block is found during the render, step after step, and moves to whichever unit finishes first; the next render starts where the last left off. The Standard can use it too, its bf16 weights rounded once to f16; the engine times both ways once on this Mac and keeps the faster. Precision › Exact keeps the GPU alone, in the model's own arithmetic.
- **The published files, as they are**: the publisher's bf16 for the Standard, published int8 for the Compact, dequantized inside Core AI's functions. An installation is a download, with no preparation after it, and a model's two versions live side by side.
- **Under the memory limit, from the first render.** Every stage is planned to the byte before anything is allocated; a model larger than the limit keeps the weights that fit and reads the others from disk while it computes; what Core AI holds for its functions is read in flight, every millisecond; a large image is decoded in bands; what cannot fit is refused up front. The limit (¾ of the Mac's memory minus 2 GB by default) is set from 4 GB to the memory minus 4 GB, in Settings › Macs ([Memory](ENGINE.md#memory-and-the-budget)).
- **LoRAs computed beside the product they adapt**, never merged into the weights, on both versions: merged, a LoRA's small change was lost in the int8 codes and partly in bf16.
- **Compiled once.** Core AI compiles a function for its shapes: the first render at a new size, in a version not yet run or with a LoRA of a new rank compiles first, and the Chain says so (“Preparing for this Mac, once…”). Every render after it starts at once. Settings › Macs weighs what was compiled and erases it (“Compiled for This Mac”); an update of the app erases it by itself.
- **Checked in the arithmetic of the weights**: the Standard against diffusers and transformers in bf16, the Compact against ComfyUI's int8 products, each session's memory against its plan ([VERIFY.md](VERIFY.md)).
- **The bits belong to the system**: the same seed gives the same picture to the eye, no longer necessarily the same file byte for byte from one macOS to the next.
- **Times**: [Numbers](ENGINE.md#numbers). On the Mac mini M5 Pro, the Standard is as fast as in 0.21 or faster; the Compact is slower (1.1 to 1.5 ×): 0.21's int8 kernels were our own, and on a GPU that computes bf16 as fast as f16 the Compact now buys memory, not time.

### The app

- **A new window, in three planes.** The image is the window's background, from edge to edge. On the left, one column, the chain from the idea to the button: the Text and Images boxes (the Prompt Lab), the encoders, the DiT with its settings, the VAE, and Generate pinned at its foot; it folds (⌥⌘R, or the toolbar's button) and its edge drags. On the right, time: the queue as ghost tiles above the render under way, then the history, which widens into a grid over the image (⌥⌘G) ([The window](APP.md#the-window)).
- **Glass**: the two columns are glass over the image. Fitted, the image holds whole in the room they leave; zoomed in, it slides under them to the window's edges, and so do the curtain and a series' grid. Settings › General › Window › Glass makes them opaque.
- **The chain detaches** into a floating window of its own (the toolbar's second button); closing it docks the chain back.
- **The Chain panel draws the render's memory in time**: one curve over the whole render, the memory limit across, a mark where each stage begins, its weights kept on hover; a render on another Mac comes with its curve too. The image's details (⌘I) are a popover of the ⓘ under the image, each stage with its time, memory and unit; the Chain inspector (⌥⌘I) gives one line per stage, with the GPU's and the Neural Engine's shares of its arithmetic.
- **Import a model or a LoRA**: from the menu, the Models window's “Import…” button, or by dropping a `.safetensors` on the window. The file is recognized by its tensors, copied as it is and read in its author's format; a non-distilled base model is refused, and the app says why. From a Mac computing on another, the file is sent to that one (`silicontrol import`).
- **LoRAs show their trigger words** when the file gives them: under the LoRA, a click puts them in the prompt.
- **The Prompt Lab has nothing left to download**: the writer is Qwen-Image-2.1's encoder as published. When the Standard does not fit the memory limit, the app offers the Compact to write on this Mac.
- **Detail on the five models**: Anima, Krea 2 and MOSS-Image now offer “Detail: Normal · More · Most”, each at a setting found for it.
- **MOSS-Image reads long prompts**, up to 1,024 tokens like the others, and starts from an image too.
- **Precision replaces the Accelerators switch** (Settings › General): Exact keeps the GPU alone, in the model's own arithmetic; ANE, the default, lets the Neural Engine take the work it does faster on this Mac.
- **The history grid selects with a lasso**, and its head exports, copies or removes the selection. Every series of the session is kept: its cells are ordinary images of the history, under a series tile that folds. The sheet is an export (Export Sheet…, Copy Sheet), and Seeds is a series too, its cells still rendered in one pass.
- **The zoom is bounded in the image's pixels**: up to 16 points per pixel, drawn as squares past one point a pixel.
- **Space moves the components aside** (Image › Move the Components Aside, ⌥⌘F): the columns and the bar under the image go; Space or Esc brings them back.
- **A new version is said at launch**: the app asks GitHub for the latest number, and a newer one shows in a small panel, with a button that downloads its disk image. Settings › General › Updates turns it off.
- **Downloads carry no token**: every repository the app reads is open. A gated one linked from Hugging Face offers no file; its sheet says to download it from its page and import it.
- The window is at least 1140 × 680.
- **`silicontrol`**: `set glass [on|off]`; `set updates [on|off]`; `set memory`; `compiled [erase]`; `sheet g2 <file|folder>`; `grid --wait --out D` writes the sheet there (`--no-sheet` skips it); `rack fold|unfold|top|dit|detach|dock`; `remove g2` and `reuse g2`; `uninstall legacy`; `set preview [on|off]`. `siliconed uninstall` acts only with `--yes`.

### What goes

- **The Light versions** (4 bits) and GGUF reading: the “Open in Siliconed” link from a Hugging Face page now offers `.safetensors` files only.
- **Faster Rendering** (Beta): every evaluation runs at full size, the recipe checked against the reference.
- **“Measure This Mac…”**, the capability map and the diagnostic report: Core AI chooses for the chip, and what the engine needs it reads during the render.
- **The Prompt Lab's own window**, and its fold (⌥⌘L): one column from the idea to the button now. `silicontrol lab open|close|detach|attach` go with it.
- **Full screen**, replaced by Space; **Statistics** and the details bubble, replaced by the Chain inspector and the image's details; **Add Sheet to History**, replaced by the export.
- **The old library is not carried over**: models are reinstalled from the app, and the Models window offers to free the room the 0.21 files held (**Free…**).

## 0.21

### Faster on large Macs

- **The denoiser runs as one stream of GPU work**, for the five models: a block's work is queued on the GPU without a wait between operations, the Neural Engine's rows beside it, and where the memory budget holds the model's weights they are read in place instead of streamed. The capacity map measures that pairing as a render runs it. Render times on the reference machine: [Numbers](ENGINE.md#numbers).
- **The Compacts compute in int8 × int8 (W8A8)** on the GPU's tensor units where this Mac's measure finds it faster, the way their publishers compute them: the activation rotated and quantized to int8 per row by the operation that makes it, the weights read in place. Checked against ComfyUI's own recipe on the published integers (`siliconed check <model> dit --variant compact --int8-activations`).
- **The decoders run in bf16** where the map finds it faster, and the end of each phase waits only for what Metal still holds.

### The app

- **A ✕ on the history's thumbnails**: hover one, click the ✕, and that image leaves the history; ⌘Z brings it back.
- **The Prompt Lab in a window of its own**: a button in its header detaches the unfolded plate into a window as large as you make it, its text growing with it; closing the window folds the lab back to its line under the image (`silicontrol lab detach`, `lab attach`).
- **Choose Steps**, a Beta option (Settings › Advanced › Beta), off by default: on, the denoiser's box offers the step count, for a LoRA distilled to fewer steps (Krea 2 at 4); off, every render takes the model's own count again.
- **The Prompt Lab opens folded while no model is installed**, so that the models to download are what is seen; it unfolds when the first one is ready.
- **After the update**, a model whose weights changed in 0.21 (the Compacts of Z-Image and Anima, every Light) no longer renders until it takes them: the welcome says which, with the version you had chosen, and offers **Update…**; so does the Models window when another model is ready.

### The Lights, in our own 4 bits

- **The Lights of Z-Image, Qwen-Image-2.1, Anima and Krea 2 are now our own 4-bit (SQ)**, in place of the third-party GGUF Q4_K_M: more faithful to the publisher's model than the Q4_K_M it replaces, at about the Compact's speed and with less memory. One file per family, published on Hugging Face (`gwenn-ha-dev/…-Siliconed-SQ4`). An installed Light takes the new weights at its next installation, which removes the old ones (the image model weighs 5.0 GB for Z-Image, 4.4 GB for Qwen-Image-2.1, 1.7 GB for Anima, 7.6 GB for Krea 2).

### The Compacts of Z-Image and Anima

- **Z-Image's and Anima's Compacts are now int8 convrot**, like Qwen-Image-2.1's: Z-Image's image model from Comfy-Org, Anima's from Bedovyy, in place of unsloth's and vanes430's GGUF Q8_0. Their text encoders do not change, and both are checked against diffusers (`siliconed check`). An installed Compact takes its new image model at its next installation (6.2 GB for Z-Image, 2.6 GB for Anima), which removes the old one.

## 0.20

### The Prompt Lab, under the image

- **The Prompt Lab is a bar under the image** instead of a window of its own. Folded, it is one line: the images that go, the text, ✦ Rewrite, the time the render will take and **Generate**. Unfolded (a click on the text, View › Show Prompt Lab or ⌥⌘L; Esc folds it), it is a glass plate over the image, its edges fading, the image keeping its size; a click on the image folds it. The window opens with it unfolded. Folded, its line starts nothing: a click there only unfolds it.
- **One text, one set of images**: the Prompt Lab's text is the rack's prompt and its images are the rack's inputs, each with its role. Nothing to carry any more: Carry to the Rack and Use the Rack's Prompt are gone. The subjects the text cites (`@alice`) are translated when the render is queued; the PNG keeps the typed text and what the model read.
- **Generate where the idea is written**: at the end of the folded line, and at the foot of the unfolded plate with what the render costs (size, memory, renders, time). What stops it is said there, with the largest size this Mac renders when the memory is short, and so are the images the render will not read.
- **Roles**: under Qwen-Image-2.1 an image takes the next place (the image to edit, then the references); under Z-Image, Anima, Krea 2 and MOSS-Image it comes in without a role, with Describe and Start From This Image. A change of model never gives a role nor turns one into another: a role the model lacks stays, without effect, and works again back on the model that has it. A starting image's strength is set on its tile only.
- **What is greyed does not go**: under a model that reads no image, a subject's `@name` is greyed in the text and left out of what the model reads (any other `@` stays text: Anima's artists); under any model, so is a mention of an image the render does not carry (`image 3` with two images). The typed text keeps them, and the pointer on them says why.
- **Describe and Rewrite** scroll as they write and keep the end of what they add in sight; the hand can scroll back at any time.

### The rack and the history

- **The rack reads the Prompt Lab**: two small read-only ports on top, Text and Images (or Starting Image), each above the encoder it feeds, its wire dropping straight; a click on either unfolds the Prompt Lab. Its foot keeps the queue, this Mac's measure and what went wrong.
- **The chain in small**: scrolled down to the denoiser's settings, a band at the top of the rack shows the chain, the stage at work lit, each stage's time under it; a click brings the boxes back.
- **Steps** show in the denoiser's box only off the model's recipe (a PNG's settings reused, `silicontrol add --steps`), with a ✕ back to the 8 it is distilled for.
- **LoRA cards**: one Add (this model's LoRAs, then Import…), and a card per LoRA: a box to turn it off without losing it, its strength as a slider or a typed figure, its trigger words as a button that puts them at the head of the prompt; right-click to replace it, reset it to 0.8 or remove it.
- **The history is a column on the right**: Send to the Prompt Lab and Edit with Qwen-Image-2.1 on a render's menu. An image dropped on the canvas goes to the Prompt Lab, and Reuse These Settings is on its tile's menu: a PNG Siliconed wrote no longer changes the rack by itself.
- **Render Again (Same Seed) keeps the image's size**: an edit made at a typed size came back at its first image's proportions.

### Series, by bracketing

- **A yellow ± at the right of whatever can vary**: the seed (on the Seed line: a batch of three is three seeds, s, s+1, s+2), a LoRA's strength, the starting image's strength, the solver, the Detail, and the text. Empty, it offers; full, it varies. Its bubble (or Bracket… on a right-click) holds the values as chips, a cross on each, a + and a step and a count that redo them; three values around the current one to begin with (a LoRA ±0.2, a start ±15 points, three seeds). **Compare LoRAs…** on the LoRA stack puts a LoRA per cell, beside the image without.
- **Vary This Word…** on a word or a selection: the group is drawn as a chip in the text (« teal · coral red · mustard yellow »), braces typed by hand become one; a click on it opens its bubble.
- **Generate renders the whole series as finished images**, at their number of steps, each into the history as it ends; the canvas shows the grid while it renders and until an image is chosen, and **Add Sheet to History** makes one image of it. Two axes at most, columns and rows: a line per axis beside Generate says what varies, its ✕ brings that setting back to one value, ⇄ exchanges columns and rows, and the button counts what it will render (« Generate 9 Images »).
- **Sketches, Finish This Image and the exploration panel are gone**: a series is only finished images. Each cell is the image a render alone would give, checked to the bit (a 3 × 3 of words and seeds, and a batch of three seeds, against the same renders made one by one).

### Your writer's instructions

- **Settings › Prompt Lab shows the ten instructions** the writer follows (Rewrite and Describe, for each of the five models), whole, in English, as they are sent. Edit one and yours is sent instead of ours, for that model and that gesture only; Restore brings ours back; one left untouched follows ours from one version to the next. The Prompt Lab's bar says « Your Instruction » beside the model's name, and a click there opens it.

### The Icon chart, and Settings

- **The window takes the icon's colours**: at night an indigo with a mint glow for what runs, by day a pearl with an indigo ink; the wires in peach, rose and sky at equal lightness, a series in yellow, a refusal in red. The system's blue is gone from the window: segments, boxes and links in the chart's indigo, the caret in peach and the selection in a faint indigo in the prompt and in the writer's instructions.
- **Settings redrawn**: icon tabs, General · Macs · Prompt Lab · Advanced, one row per setting with its name, one line and the whole sentence on hover. Macs holds this Mac — its chip, its memory, its measure in a few words — and the Macs it borrows; General says where the library is, what it weighs and what is left on its disk.

### This Mac's measure

- **Its sheet asks for a Mac at rest** beside Start, when you open it yourself; the first render still starts it by itself, as the command line does. A finished measure applies even when the settings were read before it.
- **It says its own length better**: the thin products' tiles are chosen on two rounds instead of three (the same plans on the maps of three Macs), and the time it announces now counts its tile trials and its checks of a busy Mac. Maps took 1.7 to 2.1 times what they announced; a Mac slow enough to pass the five-minute ceiling now measures at a lighter tier instead.

### Libraries made of links

- **A library whose store, maps or components are symbolic links** is weighed through them (a linked folder weighed nothing), moved with the files they reach (a move carried none of them, then removed the links from the old place) and copied by the working copy. Removing anything still removes the link, never its target.

### silicontrol

- **`silicontrol lab`**: what the Prompt Lab holds, folded or unfolded; open and close it, add an image, give it a role, remove it; **`lab rewrite`** and **`lab describe N`** press its buttons, the text written in the field with its marks. The rack's LoRAs say whether they are on.
- **`silicontrol settings [general|macs|lab|advanced]`** opens Settings on a tab, and `settings lab rewrite --for ID` on one instruction; **`silicontrol instructions`** reads, sets and restores them.
- **`silicontrol grid --no-sheet`** renders a grid as Generate renders a series; `grid` hands its axes to the window's series. `grid --sketch` and `finish` are gone with the sketches.

### Checks

- **Anima's DiT and its 8-step trajectory are checked at 1536²** against diffusers, in full precision and on the half-precision paths (`siliconed check anima`); their goldens are written on request (`anima.py --size 1536`).

- **The same image as 0.19** for the same settings and seed, checked to the bit on a Z-Image render, a Z-Image start from an image and a Qwen-Image-2.1 edit with a subject and two images.

## 0.19

### Start from an image (img2img)

- **Z-Image, Anima, Krea 2 and MOSS-Image start from a picture** instead of noise and keep its composition: in the Prompt Lab, **Start From This Image** on one of its images, then Carry to the Rack. Never by default: a picture dropped to be described does not turn the next render into an img2img. ([#12](https://github.com/gwenn-ha-dev/Siliconed/issues/12), thanks to vekakela)
- **Its strength, from Faithful to Free** (0 to 100 %, diffusers' `strength` as the PNG writes it), to begin with 65 % on Krea 2, 75 % on Z-Image and Anima, 80 % on MOSS-Image. The rack's Images box shows the picture and its strength, to retouch between two renders; the size takes the recommended format nearest its proportions, and any other keeps the picture's centre. The tile says when the strength is so high that the render no longer sees the picture (at 8 steps, above 87.5 %).
- **Checked against diffusers** on the four families, Standard and Compact (`siliconed check`); the app gives the command line's image, to the bit. `silicontrol start-image` and `add --strength` do the same. Qwen-Image-2.1's start stays the image it edits.
- **The Prompt Lab will change shape** in a coming version: its gestures move into the main window, beside the image.

### The accelerators, on by default

- **One switch, Accelerators**, in the DiT's box, per model, and the choice is kept: the Neural Engine, and now the GPU's tensor units. **On by default on every version, the Standard included** (a Neural Engine turned off before 0.19 stays off). Off, the DiT is in fp32 throughout, as before. Greyed, with its reason, on a Mac whose measure gives them nothing to do, and it says so before this Mac's first measure. ([#14](https://github.com/gwenn-ha-dev/Siliconed/issues/14), thanks to mrdereksutton)
- **The GPU's tensor units**: where this Mac's measure finds bf16 faster than fp32 (an M5's GPU does, an M1 Pro's does not), the DiT rounds an activation to bf16 before a product on a bf16 weight and runs its attention on bf16 or fp16 operands, the sums in fp32; the map chooses each product's tile. **On such a Mac the Standard's image at the default settings is therefore no longer the fp32 one**: it is checked against diffusers run in bf16, its error within the reference's own plus 25 %, as the Neural Engine's products already were. Accelerators off gives the fp32 image back.
- **The Compact and the Light too**: published int8 and Q8_0 weights take their activation rounded to bf16, and the Light's Q4_K and Q5_K weights are read as published, unpacked once into exact fp16 integers (exact to fp32 accumulation against fp64). On an M5 Pro at 1024², the int8 Compacts (Krea 2, Qwen-Image-2.1, MOSS-Image) take 18 to 32 % less time, the Lights 3 to 10 %.
- **On an M5 Pro, the Standard at 1024² takes 34 to 72 % less time than in 0.18**, each version at its default settings (Faster Rendering off), the control prompt, seed 42: Z-Image 28.6 s (75.0 in 0.18), Qwen-Image-2.1 32.4 s (89.6), Anima 10.5 s (16.0), MOSS-Image 29.8 s (47.8), Krea 2 53.4 s (189.9); peaks 1.6 to 2.1 GiB, no swap. On an M1 Pro, whose GPU computes bf16 no faster than fp32, the Standard's image stays the fp32 one and most of this gain does not apply.

### The map: one plan from two measures

- **Measuring the same Mac twice gives the same plan** on the Standard and under a LoRA, so the same image for a seed; on the Compact and the Light, nearly so. Short calls are read on their fast side, a third chain is measured where two disagree, the GPU's wake after idle is measured and charged to every self-attention.
- **The Neural Engine before the CPU's matrix units**: where both could share the GPU's products, the Neural Engine is taken up to 15 % slower — fewer watts, no CPU cores at full load — and on a tie within the error of the difference.

### The window

- **Pan a zoomed image in Curtain and Switch**: zoomed in, a drag anywhere moves the image; the curtain's line moves by its handle and the arrow keys, a click switches. The trackpad does not change. ([#10](https://github.com/gwenn-ha-dev/Siliconed/issues/10), thanks to switchpants)
- **Prompt Lab**: a minimum window size, the text written from the top down, a button to clear the prompt in the rack and the Lab (⌘Z brings it back); the writer stops when it falls into a loop and keeps a single occurrence; Krea 2's and MOSS-Image's writer describe what is there instead of listing what is absent, and expand a one-word prompt. ([#7](https://github.com/gwenn-ha-dev/Siliconed/issues/7), thanks to switchpants)
- **Save Every Image To…** in Settings: each image to a folder of your choice, off by default, the PNG and its metadata as Export writes them; `silicontrol set save-images`. Thanks to mrdereksutton, whose fork had the idea, and for the VoiceOver label of the Variations menu taken from it.
- **Size in Two Scales (Beta)**: Settings › Advanced › Beta can split the Size menu into a proportion (1:1, 4:5, 3:4, 2:3, 9:16 and their landscapes) and a resolution, 1K or 2K, with sides in multiples of 32 for every model; `silicontrol add` and `grid` read the same sizes as `3:4@2K`. ([#13](https://github.com/gwenn-ha-dev/Siliconed/issues/13), thanks to mrdereksutton for the idea and the table behind it)
- **Faster Rendering becomes a Beta option**, off by default: once on, a switch beside Accelerators, per model, off for every version. With the option off no render is a faster one.
- **A base model is refused by name**: importing the Qwen-Image-2.1 base DiT, which the app does not render, now says so instead of rendering it with the Turbo's eight steps. ([#15](https://github.com/gwenn-ha-dev/Siliconed/issues/15), thanks to vekakela)

### silicontrol does what the window does

- `rewrite` and `describe` with the Prompt Lab's writer, `install writer`, `set accelerators`, `set beta` for the Beta options; the history (`remove`, `undo`, `again`, `reuse`, `crop`, `save --format`), exploration cells by name (`g2c3`), `finish`, `sheet`; `import`, `uninstall` and `library move` (a dry run without `--yes`); Compute On to a Mac already paired. All through the same functions as the buttons. Pairing, a licence's acceptance, Lend This Mac and Forget stay in the window.

### Also

- **Every engine, weight form and operand the rules allow has a route**, and a test says so: a hole is listed with its reason, never found on a user's Mac.
- **Krea 2's checks** judge their ill-conditioned boundaries by clouds of summation orders, at every step of the trajectory; the Compact checks of Krea 2 and MOSS-Image follow the int8 route the render takes.
- **Numbers on an 8 GB MacBook Neo** (ENGINE.md): Anima Turbo 91.5 s, Z-Image Turbo 246.5 s at 1024², Compact.
- **Building needs Xcode**: README and `app.sh` say it (the Command Line Tools alone lack the SwiftUI macros). From mrdereksutton's fork.

## 0.18

### The map measures the Mac, then plans every computation from it

- **A model of this Mac's engines, no longer a table of routes**: the map times what the GPU, the CPU's
  matrix unit and the Neural Engine each compute, by shape (the weight's length counts, so does its
  lift onto the Neural Engine), and how much of its speed each keeps beside the others. Every matrix
  product and attention of a render is then split over the engines by that model, down to the rows,
  before its first computation. Each render compares what each kind of computation took with what the
  map predicted.
- **The Neural Engine reads int8 weights as published**: on the Compact of Krea 2, Qwen-Image-2.1 and
  MOSS-Image, part of the products run on it in 8 bits, beside the GPU's. On an M1 Pro at 1024², every
  evaluation at full size, those three Compacts take 24 to 37 % less time than their Standard: Krea 2
  140.9 s (213.3), Qwen-Image-2.1 85.8 s (135.6), MOSS-Image 85.0 s (111.7)
  ([Numbers](https://github.com/gwenn-ha-dev/Siliconed/blob/v0.18/docs/ENGINE.md#numbers)).
- **A measure always gives a map**: nothing is orange any more. How sure the measure is of each
  engine's figure is written beside it (± a few percent), and what it found is said with its effect on
  the plan. A route that computed wrong, or whose load ended the measuring process, is left out, and
  the measure goes on without it.
- **Right in real life**: the map no longer asks you to leave the Mac alone. Activity Monitor or
  another window drawing beside it no longer moves its figures; calls that disagree are read on their
  fast side. The measure launched by the app now reads the GPU and the Neural Engine together as well
  as one launched from the Terminal.
- **About a minute, five at most**, without any model: once per version, and the same measure on every
  Mac. The memory sets how big the probes are, never the time they would take, so a slower Mac no
  longer measures less than its plan needs, and a busy start no longer measures the same Mac two ways.

### Measure This Mac reads plainly; a measure applies to the next render

- **The sheet titles every column**: each route's speed, its share of the GPU's peak (the GPU's matrix products only, with the peak in the title), “Exact” (✓), then what each engine keeps of its speed when the engines work together. The Neural Engine's 8-bit route is listed with the others.
- **A measure applies to the next render**, no longer to the next launch: never to a render under way, so that a render still reads one plan from start to end. From then on, one seed can give an image a little different from before the measure.
- **The rack says how the weights are stored**: a label on the DiT, the text encoder and the VAE (`int8`, `Q8_0`, `Q4_K_M`, `bf16`…), read from what is installed, beside the label that says what computes (“computes fp32”). A borrowed Mac publishes them too.

### Prompt Lab: the inputs of a render, prepared

- **A window of its own, in the Window menu (⌥⌘L)**, or from the wand beside the rack's Prompt: images
  on one side, one text on the other, and a line under them, “The rack will receive”, that says what is
  carried. Carry to the Rack fills the rack's boxes — its Prompt, where ⌘Z in the field (or Edit › Undo)
  brings the old one back, and its Images, which have no undo and are said to be replaced. Nothing is
  applied on its own.
- **Every image has a role**: starting image (image 1, the one a Qwen-Image-2.1 edit changes; it gives
  the format), reference, or describe only. The first image dropped is the start, the next ones
  references; on the models that read no image they are describe only. Three images at most.
- **Named subjects move here**, out of the rack and out of Settings, where they were a beta switch:
  name an image, cite it as `@name` in the text, and the lab hands the rack the prompt translated
  (“the person in image 3”) and the pictures, numbered after the start and the references. The rack
  knows nothing of them. Still in memory only; `silicontrol subjects` and `add "@name"` stay. A `@name`
  cannot sit inside a `{a|b}` group. The PNG of the render keeps the prompt the model read, as for
  any render of the rack.
- **Rewrite and Describe mix in one text** (beta), written into the field as the writer goes: Rewrite
  works on all of it, additions and removals marked; Describe writes at the caret, or fills an empty
  text; ⌘Z undoes either. A `@name` is put aside while the writer rewrites and put back; one it loses
  is said, never dropped in silence.
- **Only those two wait**: during a render, or without the writer installed, naming, framing, roles and
  Carry go on; Rewrite and Describe wait, under one sentence.
- **Following another Mac**: Rewrite and Describe are off and say so, while images, roles, subjects
  and Carry fill the rack you see, which sends its references to the Mac that renders.
- **The writer is a model already installed**: Qwen-Image-2.1's text encoder, Qwen3-VL-8B, made to write.
  Only its output layer is missing from the installed model: Install the Writer downloads it from the
  same repository, 1.25 GB, by byte range. It needs Qwen-Image-2.1 installed, and reads its layers in a
  plan chosen within the memory budget before the first word: on a 16 GB Mac, the Compact's all from
  memory; on an 8 GB Mac, or with the Standard on 16 GB, part of them from the disk at each token, more
  slowly.
- **Our instructions, one per model**, drawn from what each publisher says of its prompts: every element
  of your prompt is kept, quoted text word for word, nothing removed, softened or moralized.
- **Never during a render**: an image that starts stops the writer, and Rewrite and Describe wait.
- **Its weights go back after every gesture**, so the Mac's memory is free between two of them: on an
  M1 Pro with the Compact, the first word comes after about 10 s for Rewrite and 25 s for Describe,
  which reads the image first, then about 12 tokens a second, on the GPU.
- **Checked against the reference**: greedy decoding gives the same tokens as transformers in fp32
  (`siliconed check qwen-image-2.1 writer`).

### The menus and Settings, tidied; VoiceOver can drive it

- **A Help menu that helps**: Siliconed Help (this guide), Remote Control Help (`silicontrol`'s), Report a Problem…, then Measure This Mac….
- **Render Again (Same Seed)** replaces “Redo” (⌘R); the rack's batch field is now **Batch**.
- **Window › Show Siliconed** brings the window back (⌘N is gone), **Close Window** has ⌘W back, Full Screen moves to ⌃⌘F, and “Copy the silicontrol command” is **Copy as Terminal Command**.
- **Generate steps aside** in the Render menu while the exploration panel, the Prompt Lab or Settings is the key window, so ⌘↩ reaches that window's own button.
- **Settings › Advanced** reads This Mac, Command Line, then **Beta**: More Solvers (formerly Developer Mode) and Negative LoRA Strengths, with the Beta badge Rewrite and Describe wear too. The comparison choice left Settings for the canvas toolbar, and Measure This Mac left the Models window.
- **Clear History…** asks nothing when every image is saved (⌘Z brings the history back); “Accept and Render” is no longer the default button, so Return cannot accept a license by accident.
- **VoiceOver**: labels on every icon button, on the images (read as their prompt), on the rack's tiles and on the progress, which now speaks in percent; the curtain is one adjustable element (up and down move the line, or switch the image in Switch); the toast is announced. Click targets of the small close and stop buttons grow to 24 pt, and Reduce Motion now stops every animation of the app.
- **Keys stay with the control that has them**: with a slider, a stepper or a button focused, the arrows and Space are the control's, not the history's.
- **Smaller things**: “Reset to 0.8” in a LoRA's context menu; the rack's footnote and the preview switch say what they change (the preview does not change the image); durations follow the system's format.

### One seed, diffusers' image, on all five models

- **The same seed now gives the same starting noise as diffusers on Z-Image, Anima and Krea 2**, as
  Qwen-Image-2.1 and MOSS-Image already did: PyTorch's own `torch.randn`, reproduced to the bit. So the
  same seed gives a different image on those three, once, and it is now the one diffusers starts from.
  Qwen-Image-2.1 and MOSS-Image do not change by a bit.

### Fixed

- **Editing with a reference image crashed on some Macs (M4, macOS 26.6)**: Qwen3-VL's 72-wide attention heads now run padded to 128, exactly. The reporter's own diagnosis pointed straight at it. ([#11](https://github.com/gwenn-ha-dev/Siliconed/issues/11))

### Also

- **One spinner per render**, in the progress under the image; the sidebar keeps its width when the
  size turns square.
- **The Mac you compute on, beside Chain**: its own icon, as in About This Mac, greyed until it is
  measured; another Mac's when you compute on it.
- **The rack's footnote says what the installed version computes in**: the Standard in fp32 end to end, every stage verified against the reference; a Compact or a Light in fp32 on 8- or 4-bit weights as published, with part of the DiT in fp16 on the Neural Engine when it is on.
- **The Dock icon's progress bar moves**. It never did: the tile now draws the icon and the bar itself.
- **MOSS-Image's Civitai metadata** credits the SFT page and the DMD LoRA its 8 steps run under, so a Remix on Civitai gets the whole recipe.
- **Sharing the map is an option**: under Share… in Measure This Mac, never the default button.
- **A mouse's wheel zooms** on the image and in the curtain, toward the pointer; a horizontal wheel still
  moves the image, and the trackpad does not change. ([#10](https://github.com/gwenn-ha-dev/Siliconed/issues/10))
- **Switch**, beside Side by Side and Curtain: two images one at a time, at the same place and zoom; a
  click, or ← →, shows the other. ([#10](https://github.com/gwenn-ha-dev/Siliconed/issues/10))
- **Faster Rendering is chosen per model**, like the Neural Engine: on by default for the Compact and
  the Light, off for the Standard, which stays the image checked against the reference. The choice is
  saved with the image, so Render Again gives the same one; `silicontrol set faster-rendering on|off
  --model ID` sets one model's, `silicontrol models` tells each. **On a Standard, a render at the
  default settings therefore takes longer than in 0.17**, for the recipe at full size. If you had
  turned Faster Rendering off, it stays off for the models you have.
- **Faster Rendering, measured**: on the Compact at 1024² it takes 31 % off a render on Krea 2, 21 %
  on Z-Image, 17 % on Qwen-Image-2.1, 19 % on Anima and 7 % on MOSS-Image.

## 0.17

### Render on another Mac

- **Render › Compute On** moves the whole window to another Mac of your network that runs Siliconed: a
  MacBook in the living room renders on the Mac mini in the next room. The queue, the progress, the
  preview, the history, the models, the library, the licenses and the capacity map are the other
  Mac's; the form, your selection, exports and the clipboard stay on yours. One menu brings you back.
  Never two views at once: an “On:” menu beside Chain says where you compute, and the rack wears a
  blue edge while connected.
- **Pairing by a six-digit code** shown on both screens and accepted on the lending Mac; then TLS 1.2
  with a key per paired Mac (kept in the Keychain), nothing in clear on the network. The lending Mac
  turns lending on in Settings › Other Macs.
- **Everything you do here works there**: renders, edits with your references, variations, grids and
  explorations, enlarging and cropping, named subjects, undo; installing a model or importing a LoRA
  on the lending Mac (removing one waits for a click on that Mac); measuring it. Each Mac sees only
  its own jobs and images. `silicontrol` follows Compute On.

### The capacity map, rebuilt

- **The map now chooses a route for each computation of a render**, not one switch for all: each
  matrix product at each height, each attention, on the GPU alone, beside the AMX, beside the Neural
  Engine or the three, with the weights widened or read as published. On a Mac where the Neural
  Engine wins, it is used where it wins.
- **The map knows no model**: it measures a fixed grid of products and attentions that spans the
  shapes every model is made of, the same on every Mac, whatever is installed. Installing, removing
  or adding a model never asks for a new map, and a Mac with no model measures it whole.
- **Any format, any shape**: a computation the map did not measure — a 1024×1536 image, an edit —
  takes the route of the nearest one it measured, and only a shape far from all of them stays on the
  GPU alone. Before, everything outside the measured formats ran on the GPU alone.
- **The slowest Mac fits its minute**: a route not yet timed at one shape is judged from its timings
  at the others, and each second of the map goes where it settles the most. On a MacBook Neo the map
  used to run out of time before it reached the Neural Engine; it now finds it at every product it
  measures, 1.7 to 2.7 times as fast as the GPU alone.
- **Measured the way a render runs**: each route is timed against the simplest in alternation, so a
  Mac that heats up or runs on battery compares like with like; the routes are chosen at the warm
  regime a render of a few minutes runs at, with one witness per engine. A product is timed once on
  the engines and decided for each form its weights can be published in. About a minute.
- **Green when the measure is complete and right**, not when the Mac was at rest: heat, the battery
  and Low Power Mode are written beside the map, no longer a reason for it to be orange.
- **Under the memory budget**: the map's own need is computed before its first product, as a
  render's; it now stays under B on an 8 GB Mac (it peaked at 4.9 GB before).
- **Each render checks the map**: what each computation cost against what the map predicted; a gap
  corrects the map at the next launch, or measures it again.

### Also

- **The app in Japanese and Simplified Chinese.**
- **Lighter**: 19 MB installed instead of 25, the binaries without their debugging symbols; the same code.
- **Settings in three tabs**: General, Other Macs, Advanced.
- **One schedule**: the ComfyUI sigma schedule is gone; the official one is the only one.

## 0.16

### A fifth model: MOSS-Image

- **[MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)**, by the OpenMOSS team, joins
  Krea 2, Z-Image, Qwen-Image-2.1 and Anima. A single-stream DiT of 5.1 billion parameters that reads
  the prompt with Qwen3.5-9B, a hybrid language model (three layers in four of linear attention,
  Gated DeltaNet, new in the engine), and decodes with FLUX.2's VAE.
- **MOSS-Image is a beta**, and the app says so (a “Beta” badge on its card and in Models): its 8-step
  recipe is the community's LoRA, not its publisher's. It leaves beta when OpenMOSS releases its own
  fast version.
- **Its recipe is the community's**: its publisher released no fast version, so Siliconed runs
  MOSS-Image-SFT under [lodestones' DMD LoRA](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd)
  at strength 1: 8 evaluations, no CFG. The LoRA is kept beside the weights in fp32, never merged:
  merged into the bf16 weights, its deltas would be lost to rounding. Text-to-image; no Detail, no
  edit.
- **Your LoRAs** stack on top of the 8-step one: ComfyUI's and ai-toolkit's layout (the attention's
  fused `qkv`, split exactly), kohya's and diffusers'. LoRAs trained on MOSS-Image Base apply as the
  community uses them. Each imported module's ΔW equals PyTorch's from the published file.
- **Times**: on an M1 Pro with 16 GB, seed 42, 8 evaluations, queued in the app: 1024² in 107.7 s
  in Compact, 107.3 s in Standard; 1024×1536 in 174.2 s in both.
- **Faster Rendering takes one half-size evaluation**, not three: from the second, MOSS-Image
  smooths skin and softens fine detail where the other models keep it. 8 % less time at 1024²
  (116.9 s with every evaluation at full size).
- **The preview shows during the render**, as with the other models: a projection of the FLUX.2
  latent's 128 channels to colour, fitted on twelve renders.
- **Checked against the reference**, stage by stage: the tokenizer and the schedule to the bit, the
  text encoder's 32 layers, the denoiser with and without the LoRA, the 8-step trajectory and the
  decoder, each at the fp64 witness where the reference carries its own error. At 512², the
  denoiser's output is 1.3·10⁻⁶ from the exact result, the reference's own 1.4·10⁻⁶. Under the
  Neural Engine, both versions' denoiser stays within bf16's own error plus 25 %, as for the other
  models.
- **Standard or Compact**: 27.5 GB (the publisher's bf16, the LoRA in fp32) or 17.9 GB (the DiT and
  the text encoder in int8 convrot, as Comfy-Org publishes them); the Compact is preselected, as for
  the other models (on 8 GB too, since there is no Light to fall back on), with the Neural Engine on by default. No Light yet: a 4-bit DiT is published,
  not yet checked.
- **Within the budget**: its memory need is computed from the model's shapes before the first
  computation. The app's peak: 2.4 GiB at 1024², 2.8 GiB at 1024×1536, in both versions.
- **License**: Apache 2.0, the LoRA included. Commercial use allowed.

### Every Mac

- **The first launch after an update no longer runs slower**: when the first gesture was an
  exploration, a grid or `silicontrol add`, the session ignored this Mac's measure and ran on the
  defaults — the AMX off, about 20 % per step on an M1 Pro. `silicontrol status` now says which
  measure the session uses.
- **A measure taken off rest is taken again**: measured while the Mac was warm, in Low Power Mode, or
  with its swap growing (another app pressing on memory), the choices still serve, the Chain's chip
  stays orange, and the next launch at rest measures again before its first render — once.
- **An update that leaves the engine untouched keeps this Mac's measure**: the measure is tied to the
  engine's sources and compiler, no longer to the app's build; one that moves the engine measures again.
- **macOS 26 or later**: the only version Siliconed was ever measured and checked on. The app no
  longer installs on macOS 15.

## 0.15

### Compact by default

- **The Compact is now preselected, and marked recommended,** when you install a model on a Mac with
  more than 8 GB (the Light stays preselected on 8 GB). On an M1 Pro it renders as fast as the Standard or faster, takes half its disk space, and has the Neural Engine on by default. A model already
  installed keeps its version; the three stay one click apart.
- **Full precision costs almost nothing.** The Standard, the publisher's bf16 weights computed in
  fp32, takes the Compact's time within 4 % on Z-Image and Anima, and 6 to 10 % more on Krea 2 and
  Qwen-Image-2.1, whose weights do not fit in memory at full precision and are read again from disk
  at each step. Every figure: [Numbers](ENGINE.md#numbers).

### Larger images, lower peaks

- **No area ceiling any more: this Mac's memory budget decides.** The size picker offers 1536² and
  2048², greyed with the Mac they need where the budget refuses them. Anima Turbo renders 2048² on a
  16 GB Mac, peaking at 5.4 GB.
- **Lower peaks, the same pixels**: weights are now read from disk a few tensors at a time instead
  of a layer at a time — 0.8 to 1.4 GB less for Krea 2, 1.1 GB for Z-Image, 0.5 GB for
  Qwen-Image-2.1.
- **Fixed: Krea 2's memory crept up during the denoising** (objects freed only at the end of the
  render).

### Check our numbers yourself

- **`siliconed check <model>`** compares every stage of a model with the reference implementation,
  on your Mac, against goldens you write with the scripts of `tools/oracle/` and whose fingerprints
  we publish. `--neural-engine` judges the Neural Engine's arithmetic, `--variant compact|light`
  the Compact and the Light against the reference run on the third party's published weights. The
  command ships inside the app (`Contents/Helpers`): it checks the very engine the app renders
  with, without Xcode. How, and what it costs: [VERIFY.md](VERIFY.md).
- **`silicontrol measure`** repeats our timings and peaks with the app alone: a series of renders
  between two witnesses, the app's sampled peak memory, swap-outs, disk reads and each image's
  checksum, as a TSV. `silicontrol set faster-rendering on|off` switches Faster Rendering like
  Settings does.

### Crop and save

- **Crop** a rendered image or an edit reference: C to enter, corner and side handles, rule of thirds
  while dragging, Return to accept, Escape to cancel; never under 512 px a side. The crop is a new
  history entry; the original stays.
- **Save as PNG, JPEG or HEIC**; the last format is remembered. JPEG and HEIC carry no metadata.

### Engine

- **Large formats split their attention** between the GPU and the CPU at the share this Mac's
  measure finds fastest, the CPU heads' softmax in one NEON pass.
- **A bf16-activation path** for the denoiser's products, chosen per Mac by its measure, judged
  against diffusers in bf16; off on the M1 Pro, where it does not win.
- **This Mac is measured again** before the first render after the update, about a minute.

## 0.14

### The Neural Engine

- **The Mac's Neural Engine joins the GPU** in the image model's matrix products, where this Mac's
  measure finds the pair faster than the GPU alone. Beside the CPU's matrix unit, it takes a
  product's shape wherever it keeps 90 % of that unit's speed, for the energy it saves. It computes
  in fp16: each weight column and each activation row is lifted by a power of two into fp16's
  range, then brought back in fp32, and rows that overflow go back to the GPU. The text encoders
  and the VAE never use it.
- **Your choice, per model**: the **fp32** tag of the rack's DiT module switches it. **Off by
  default on the Standard**, which stays the publisher's weights computed in fp32, its image checked
  against the reference; **on by default on Compact and Light**, whose 8- and 4-bit weights already
  make another image. The tag reads **fp32 · ANE** when it is on, and an image computed with it
  carries `neural-engine` in its metadata. Where the measure left the Neural Engine off, there is
  nothing to choose.
- **On an M1 Pro**, 1024², Standard, Faster Rendering: 16 to 26 % less energy per image, and as
  fast or faster — Krea 2 135.4–137.4 s instead of 144.6–144.9 s, Z-Image 83.4–84.0 s instead of
  86.8–93.9 s, Qwen-Image-2.1 99.9–100.2 s instead of 103.6 s. The image moves by a tenth of a
  level on average on Z-Image and Qwen-Image-2.1; Krea 2 keeps its scene, face and light, and its
  finest details move. Every figure: The Neural Engine.
- **Eight bits against eight bits**: Z-Image Compact at 1024², with Faster Rendering and the Neural
  Engine (both by default), renders in 81.1–83.2 s; Draw Things' default 8-bit `q8p`, 135.0–144.2 s
  on the same Mac.
- **This Mac is measured again** before the first render after the update, about a minute, as after
  every version: the measure now includes the Neural Engine, on each model's own products.
- **The remote control**: `silicontrol add --ane` or `--no-ane`, like a click on the tag;
  `neural_engine` in `models`, in jobs and in images.

### Open a Hugging Face model in the app

- **The app opens `siliconed://hf` links**, relayed by a page of the site that offers the .dmg
  when the app is not installed: what Hugging Face's “Use this model” button opens, once Hugging
  Face lists Siliconed. A family's own repository opens its installation; any other repository
  lists the `.safetensors` and `.gguf` files the app could import — each judged on its header
  before anything downloads —, with their size and license. The file chosen is downloaded, verified,
  then imported like a dropped file. Nothing in the link is trusted.
- **More LoRAs import**: an integer `alpha` (as sd-scripts saves it) is read instead of refused; a
  LoRA that touches only the attention finds its family from the installed models' shapes, when
  only one takes it all; a LyCORIS file or a text-encoder LoRA is refused with its own message
  instead of being taken for something else.

### Fewer downloads

- **A text encoder or a VAE you already have is taken instead of downloaded.** Dropped on the app,
  a file equal in size and SHA-256 to one an installation fetches — the 8-bit encoders of Z-Image,
  Qwen-Image-2.1 and Krea 2, Krea 2's bf16 encoder, the Standard encoders, every family's VAE — is
  copied where the download would have put it, then verified like a download.

### Longer prompts

- **Every model reads up to 1,024 tokens of prompt**, and refuses a longer one with a message. Until
  0.13, Z-Image, Anima and Krea 2 silently ignored everything past 512 tokens, as the reference
  pipelines do by default, and Qwen-Image-2.1 refused past 512. A prompt under 512 tokens gives the
  same image as before.

### Fixed

- **A LoRA trained with a different rank per layer showed “rank 0”** in the Models window and in
  the rack's tooltip; it now shows its range, “ranks 2–57” for inCase on Anima.

## 0.13

### Your library on another disk

- **Settings moves the models** to an external disk or a network share, opens a library already
  there, or brings it back to the Mac. Each file is copied, read back and compared (SHA-256) before
  anything switches; the old place is emptied last. Stopped or failed, the library is unchanged, and
  a new attempt keeps the files already verified. A FAT disk, a read-only folder or another library
  is refused before the first byte. ([#2](https://github.com/gwenn-ha-dev/Siliconed/issues/2))
- **Renders never read the other disk.** As soon as a model is chosen, what it reads is copied to
  the Mac for the session (`~/Library/Caches/Siliconed`; several models kept, the least recently
  used evicted, 5 GB always left free), and removed when the app quits — after a crash, at the next
  launch. The same seed gives the same image as from the Mac's own disk.
- **What belongs to the Mac stays on it**: the licenses you accepted, this Mac's measure, the render
  cache. Unplugged, the disk is flagged: nothing renders until it is back, and an empty library never
  takes its place. The remote control and the command line follow a moved library.

### A model imported before its family

- **Dropping a fine-tune before its family is installed** (a Civitai or Hugging Face checkpoint of
  Z-Image, Qwen-Image-2.1, Anima or Krea 2) now opens that family's installation, the same panel as
  in the Models window: the license in full, the space, the text encoder and the VAE — never the
  family's own DiT, since the file brings its own. Once installed, the file is imported, and the
  license accepted there covers it: no second sheet at its first render. Until 0.12 the app only
  said to install the family first. ([#5](https://github.com/gwenn-ha-dev/Siliconed/issues/5))
- **A download refused by Hugging Face** (HTTP 401 or 403) no longer sends you to a terminal to sign
  in: no repository the app installs from asks for an account. The message now points at what
  refuses — a proxy, a VPN, a firewall.

### Fixed

- **A render could come out entirely non-finite** (Z-Image at 1024² under a LoRA, at certain prompt
  lengths): Apple's fast fp32 matrix product sometimes writes invalid values into some output
  buffers. Each buffer and shape is now checked once, and recomputed in a fresh buffer when wrong;
  the same bits everywhere else, no measurable cost.
- **Detail on Qwen-Image-2.1**: More and Most no longer change the person. Calibrated on the 6-step
  LoRA the family used before 0.10, they weighed on steps where the Turbo still decides the face;
  they now touch the last evaluation alone (More 1.3, Most 2): the same person, finer texture.
  Normal is unchanged, to the bit.
- **The license sheet of an imported model** says the image model is the imported file, and links
  the licenses of the installed version's encoder and VAE — a Compact's or a Light's come from third
  parties.
- **Two conversions of the same model at once** (the app and the command line, say) no longer empty
  each other's file in progress: the second one is refused.
- **Krea 2 renders' metadata** name the Civitai page that carries the same bf16 file, so Civitai
  recognizes the model.
- Two engine settings never chosen by any Mac's measure (half-precision attention, GPU widening) are
  removed; the default paths are unchanged, to the bit.

## 0.12

### A fourth model: Krea 2 Turbo

- **[Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo)**, by Krea, joins Z-Image Turbo,
  Qwen-Image-2.1 and Anima in the app, without Developer Mode. A 12.9-billion-parameter DiT, the
  largest of the four and the slowest, that reads the prompt with Qwen3-VL-4B (twelve of its layers,
  merged by a learned fusion) and decodes with the Qwen-Image VAE. Aesthetic images, from
  photography to painting.
- **Its recipe**: 8 evaluations, no CFG. Text-to-image, the rectangular formats, the four solvers
  in Developer Mode, each checked against diffusers on Krea's own schedule; LoRAs (ai-toolkit
  layout, read as diffusers and PEFT read it; ComfyUI gives the same update), applied whole on the
  Compact and the Light and judged against the reference, the time modules included;
  no editing by instruction, and no Detail: on this model its bell falls where the picture is still
  being decided, and redraws it instead of sharpening it. Subtle variations use 0.05 (0.1 changes
  the person).
- **Times**: on an M1 Pro with 16 GB, Standard, seed 42, 8 evaluations, queued in the app: 1024² in
  145.6 s, 1024×1536 in 216.9 s with Faster Rendering (below, on by default); 221.1 s and 355.3 s
  with every evaluation at full size.
- **Checked against the reference**: at 1024², the denoiser's output is 1.44·10⁻⁴ from diffusers
  in fp32.
- **Standard, Compact or Light**: 34.4 GB (the publisher's bf16), 19.5 GB (the DiT and the text
  encoder in int8 convrot, as Comfy-Org publishes them) or 12.8 GB (the DiT in GGUF Q4_K_M, as
  vantagewithai publishes it, with the Compact's text encoder). The Compact and the Light are
  checked to the bit against their reference dequantization.
- **Nothing comes from Krea's own repository**: it asks for a Hugging Face account, and the app has
  no sign-in. Each file comes from an open copy proven identical: the DiT and the text encoder from
  Comfy-Org (the DiT the very same file, the encoder equal tensor for tensor), the VAE from
  Qwen-Image (Krea's fp32 VAE is its bf16 one widened, value for value), the tokenizer from
  Qwen-Image-2.1-Turbo (the same file); Krea's configuration files are embedded as published. The
  license sheet says so, and links the card of every repository downloaded from.
- **Within the budget**: its memory need is computed from the model's shapes before the first
  computation, as for the other three. Peaks at 1024², the engine alone: 3.07 GB in Standard
  (3.51 GB at 1024×1536), 2.20 GB in Compact, 1.35 GB in Light.
- **License**: Krea 2 Community. Commercial use under $1M of annual revenue; a content filter is
  mandatory when the model is deployed. The app shows the license in full before the first byte is
  downloaded, with the attribution it asks for.

### Faster Rendering, on by default

- **A new setting, at the head of Settings, on by default, for all four models.** From 1024 px
  on each side (1024², 1024×1536, 1536×1024…), the first evaluations run on the half-size grid — 3 of 8 for Z-Image,
  Qwen-Image-2.1 and Anima, 4 for Krea 2, whose shifted schedule keeps its first noise levels
  higher — then the rest at full size. Still 8 evaluations; one at half size costs about a quarter
  of a full one. No usual portrait or landscape format qualifies: the half of 832×1216 would fall
  under 512 px on one side.
- **Times**, on an M1 Pro with 16 GB, Standard, seed 42, queued in the app (on / off): at 1024²,
  Z-Image 84.5 / 117.7 s, Qwen-Image-2.1 103.7 / 142.7 s, Anima 32.7 / 44.4 s, Krea 2 145.6 /
  221.1 s; at 1024×1536, on: 131.0 s, 161.7 s, 52.5 s and 216.9 s (Krea 2 off: 355.3 s). In
  Light, on, at 1024²: Z-Image 90–91 s, Qwen-Image-2.1 111.0 s, Anima 35.4 s, Krea 2 153.8 s — the
  Light saves disk and memory (Krea 2's peak in the app: 1.55 GB), not time.
- **Why it stays clean this time.** The half-size steps dropped in 0.8.2 decimated the state and
  enlarged the velocity: that velocity carried no high band, so the fine noise of the state was
  never taken away while they ran (sand on skin and walls), and the decimation's aliasing reached
  the model as texture (cracks). Now the half grid is fed the 2×2 mean of the state plus the low
  band of the starting noise — antialiased, at the right noise level —, and the velocity brought
  back to full size is the one that leads the full state to the enlarged clean estimate: it takes
  the fine noise away at the pace a full step would, and the state stays exactly on the recipe's
  path. Each model's number of half-size evaluations was judged by eye on two prompts, a portrait and the library, at the
  same seed: no sand, no cracks, freckles, hair and book
  spines intact; one step more, and the freckles fade, the shelves turn to blocks.
- **Another image, not a degraded one.** With the same seed, the picture is not the full-size
  recipe's: the composition is decided in the first steps (the same scene, sometimes another
  person). Not with a LoRA, Detail, an edit, another number of steps or another schedule.
- **Off, nothing moves**: every evaluation at full size, the same bits as before, the image checked
  against diffusers. The deviations from the reference published for each model are for that
  image.

### The engine measures your Mac before its first render

- **No render without a map of this Mac.** Before the very first render, and again whenever the
  Mac, macOS or the app changes, the app measures the chip, in about 30 to 40 seconds and without any
  model, then renders with what it found; the sidebar says so while it runs. Until 0.11, the map
  was optional, and the defaults were those of an M1 Pro.
- **What it measures**: the real matrix products of the four DiTs' blocks on the GPU, on the CPU's
  matrix unit (AMX) and on both at once, at several depths and widths; attention through three
  kernels; products read straight from published int8 and GGUF Q8_0 weights; bf16 products on the
  GPU's tensor units (macOS 26, Metal 4). Every output is checked against the exact result, computed
  in double precision.
- **What it decides**: a kernel turns on only if it computed right and beats the default by at
  least 5 %, or by the drift the measure itself saw if that is larger, at both a 512² and a 1024²
  image's sizes. The GPU + AMX co-execution, which turned on by chip name until 0.11, is now off
  everywhere unless measured faster, and the share each engine takes is computed for each product's
  shape instead of one frozen share. On the M1 Pro (18/10/2026): co-execution on (×1.30), attention
  split by heads between the GPU and the CPU on (×1.49, now also for Krea 2's grouped heads), flash
  attention off (×1.05, inside the margin), the int8 product on, the Q8_0 product off (×0.43), the
  bf16 tensor product off (×0.53). Another chip decides from its own measurements.
- **Published 8-bit weights read as they are**: where the map turns them on, the int8 weights of
  Compact versions (such as Krea 2's and Qwen-Image-2.1's) and the GGUF Q8_0 weights (Anima's Compact) are
  multiplied as published, instead of widened to fp32 first; the activations and the sums stay
  fp32. Where the GPU's tensor units multiply faster, the publisher's bf16 weights are read the same
  way. Each path is checked against the reference.
- **The map changes the speed, not the picture** beyond the arithmetic it checked; the same Mac
  with the same map still gives the same bits.
- **“Chain”, at the head of the rack, opens the measure**: orange, with its chip, until this Mac is
  measured, a green chip after. **Measure This Mac** (Help menu) shows the map and what it
  decided; “Open the Issue” now copies the report and opens a short GitHub form to paste it into,
  since the report no longer fits in a link; “Copy JSON” serves whoever sends it another way.

### Closer to the reference, to the rounding

- **The arithmetic rounds where the reference rounds**: Euler steps, UniPC's corrector (solved as
  LAPACK does), the integer timesteps diffusers gives the DiT under DPM++ 2M and UniPC, the schedules
  of Z-Image, Anima and Krea 2, every model's rotary position tables, and the gated residuals and
  modulations (a·b + c in two roundings, as torch computes it). **Every picture changes by a few
  units in the last place**, and each model stays within the reference's own distance of an fp64
  computation: an image made with 0.11 does not come out again to the bit.
- **Z-Image at 832×1216 and 1216×832 changes image**: its image tokens are now padded to a multiple of
  32 as diffusers does; those two formats were 16 tokens short.
- **LoRAs reach every module the reference applies them to**: on Z-Image the outer modules (patch
  and caption embedders, time embedder, final layer), on Krea 2 the time embedding and modulation,
  which were imported and then ignored. A LoRA aiming at a module the engine does not apply is
  refused before any computation, with the reason.
- **Qwen-Image-2.1 edits keep a reference's transparency** as diffusers does: the VAE reads the
  image with its alpha, only the copy the encoder sees is pasted on white.

### Sturdier

- **A broken render is no longer delivered.** If a render comes out with non-finite values (a
  black image), the app says so and keeps nothing, instead of adding it to the history as a
  success; in a batch, only that image is dropped, the others are still delivered. Nothing non-finite is carried from one render to the next: the render cache neither
  keeps nor reads back such a value, and a Qwen-Image-2.1 edit keeps its attention keys and values
  only behind a finite first step (one bad value there used to blacken every later edit of the same
  image for the session); a VAE pass the GPU refuses is reported instead of ignored. `silicontrol` reports it as `"error"` with the code
  `non_finite_image`, and the verdict of `wait` (and the `end` line of `follow`) now carries the
  engine's `"warnings"`.
- **Formats per model**: Qwen-Image-2.1 wants sides in multiples of 32, Anima at most 2048 px; both
  are refused before any computation, and the size field says the chosen model's rule.
- **The render cache lasts one session**: emptied at launch and at quit, it no longer counts in the
  Models window's used space.
- **Importing never downloads**: a LoRA or a fine-tune whose model is not installed is refused, and
  the app says which model to install first; real errors (a full disk) are no longer swallowed.
- **Hostile files are refused**: a LoRA whose alpha pattern would make the matcher backtrack without
  end, non-finite alphas or strengths, rank 0, a GGUF Q8_0 block with a non-finite scale.
- **The memory need counts what it missed**: the scratch of rotated int8 weights (Krea 2's
  Compact overran its text stage by 7 MB), Z-Image's padded tokens. A long Krea 2 prompt, past about
  170 tokens, no longer stops with “arena exhausted”.
- **Attention without the head split is sliced by queries** where it would exceed the GPU's matrix
  limit (Z-Image at 1024×1536 on a Mac whose map turns the split off).
- The flash attention kernel computes in safe math and lost two branches that were never used and
  could misread a key; the int8 and Q8_0 products no longer write past the GPU's columns; a damaged
  download registry is ignored; the queue waits for an enlargement or a grid sheet to finish;
  `silicontrol` requests have a deadline.

### Interface

- **A LoRA takes its file's name**: an imported LoRA is called by its file, no longer by the name
  written in its metadata, often a trainer's default (“my first lora v1 copy copy”). The
  trainer's name, and the trigger words when the file states them beyond doubt, show in a tooltip on
  the LoRA, in the rack and in the Models window. LoRAs imported before keep their name.
- Krea 2's license sheet shows the whole license; hairlines and fills a little stronger, secondary
  text where it informs, one export symbol; the Settings window opens centered; the import dialog's
  sentence is shorter, so the Finder's sidebar keeps its width.
- For developers: Siliconed ships an app, not a library. The library product and its API
  documentation are gone; `swift build` builds the app and `silicontrol`.

Timings are measured on a MacBook Pro M1 Pro with 16 GB.

## 0.11

- **Enlarge ×4** (the button under the image, its context menu, the Image menu): macOS's own
  super-resolution, the kind of network Pixelmator uses. It sees only the image — no prompt —, so it
  sharpens edges, hair and texture without adding anything: 1024 × 1024 becomes 4096 × 4096 in a second
  or two, beside the original, which stays. The model is Apple's: macOS downloads it once, after
  asking. Needs macOS 26; `silicontrol enlarge i7` does the same.
- **The curtain compares an image with its enlargement**, and any two marked images of the same
  proportions; **zooming goes toward the pointer**, on the canvas and under the curtain, to slide
  the line over a detail.
- **Paste an image** with ⌘V (outside the prompt): copied in Procreate, Photoshop, Preview or the
  Finder, it goes where a drop on the Images box would — an image to edit, or a subject to name.
- **LoRA in the open**: the stack sits right under the model; “Add” is a menu of the model's
  LoRAs; each one shows its strength's slider, its figure (double-click: back to 0.8) and a remove
  button — no more popover to open and close.
- **Explore stands beside Generate**: the same gesture, many small images instead of one.
- **The rack says more, in fewer places**: each box shows what its stage took as soon as it ends;
  hovering a stage's name says what it does (text encoder, DiT, VAE…); the memory a render needs is
  said once, under the rack; what keeps Generate greyed (“Write a prompt”…) is said above it.
- **The queue scrolls** past a few renders and shows the running one at its head: its image k/N in a
  batch, the time left, a stop that lets the rest go on. The diagnostic leaves the toolbar (Settings
  and the Help menu keep it).

### Fixed

- A crash when marking images to compare, most likely with a large image still being read.
- PNG metadata always writes `CFG scale: 1`: Civitai's “Remix” no longer starts from its own
  default scale, which burnt the image.
- The Dock icon no longer bounces when the queue empties.

## 0.10.2

- **A Settings window** (Siliconed → Settings…, ⌘,) replaces the switches of the app menu: Developer
  Mode, Experimental (Named Subjects, Negative LoRA Strengths), the comparison's curtain or side by
  side, this Mac's capacity map, the silicontrol command (installed or not, and where) and the models
  folder, shown in the Finder; each with a sentence saying what it does.
- **Negative LoRA strengths** (Settings → Experimental): the LoRA sliders go from −1.5
  to 1.5, in the panel and in the exploration. A negative strength pushes the image away from what
  the LoRA learned: it is meant for “slider” LoRAs (age, detail…), trained to be used from −x to
  +x; on an ordinary LoRA it mostly damages the image, hence the switch. Off, a negative value is
  refused, with what to turn on. `silicontrol add --lora name:-0.5` follows the same switch.
- **A solver axis in the exploration** (Developer Mode): Euler, Euler a, DPM++ 2M and UniPC side by
  side, same seed, same steps; `silicontrol grid --x solver=euler,dpmpp-2m` does the same. The
  sheet's subtitle names the solver and the ComfyUI schedule when they are not the defaults.

### Fixed

- **LoRA strengths typed with a point in the exploration** (`0.4, 0.8`) were unreadable on a Mac
  set to a language that writes decimals with a comma, and “Explore” stayed greyed out. Both
  forms now read.

## 0.10.1

- **Anima images credit Anima on Civitai.** Drop an Anima render on Civitai and it links the model
  page, as Z-Image and Qwen-Image-2.1 renders already did: the PNG names Anima Turbo v1.1
  (circlestone_labs' own page), whose file is byte for byte the one the app installs. Compact and
  Light credit the same page.

## 0.10

### A third model: Anima Turbo v1.1

- **[Anima](https://huggingface.co/circlestone-labs/Anima) Turbo v1.1**, by CircleStone Labs and
  Comfy Org, joins Z-Image Turbo and Qwen-Image-2.1 in the app, without Developer Mode. A
  2-billion-parameter DiT (Cosmos-Predict2) that reads the prompt with Qwen3-0.6B and an adapter, and
  decodes with the Qwen-Image VAE. It makes illustration, painting and anime; **no photorealism**, by its
  publisher's choice. It knows artists by name, written with `@` in front (`@name`), as its model
  card says.
- **Its recipe**: 8 evaluations, CFG 1. Text-to-image, image-to-image, LoRAs (kohya and ComfyUI
  layouts), the rectangular formats, the four solvers in Developer Mode; no editing by instruction,
  and no Detail: on this model it makes mosaic blocks, or nothing visible.
- **Times**: on an M1 Pro with 16 GB, Standard, seed 42, 8 evaluations, 512² in 12.1 s, 1024² in
  43.7 s, 1024×1536 in 75.6 s.
- **Standard, Compact or Light**: 5.65 GB, 4.10 GB (the DiT in GGUF Q8_0) or 3.31 GB (the DiT in
  GGUF Q4_K_M), the DiTs as vanes430 publishes them. The text encoder stays the publisher's bf16 in
  all three: no 8-bit version of it is published.
- **Checked against the reference**, stage by stage: at 1024², the denoiser's output is 1.43·10⁻⁵
  from an fp64 computation of the same evaluation, the fp32 reference 1.47·10⁻⁵; the VAE closer
  to the fp64 than the reference; a LoRA against ComfyUI's own merge.
- **License**: CircleStone Labs Non-Commercial for the model, which derives from NVIDIA's
  Cosmos-Predict2 (NVIDIA Open Model License). **The images it makes may be used commercially**,
  as its publisher's model card says. The app shows the license before the first byte is downloaded.

### Qwen-Image-2.1: the recipe as published

- **Every step at full size.** Until now a 1024² generation took its first two steps at half size,
  a shortcut of ours; it is gone: the image is the Turbo's 8 published steps and nothing else. A
  1024² takes 134 s in the app (142 s from the command line) instead of ~120 s on an M1 Pro with 16 GB;
  1024×1536 232 s instead of 190 s. Edits are unchanged: they never took a step at half size.
- **ComfyUI's schedule, to compare** (Developer Mode): a “ComfyUI schedule” switch walks the noise
  levels ComfyUI uses for this model — the base model's, not the Turbo's — same seed, same steps.
  `silicontrol add --schedule comfyui` does the same.

### Fixed

- **An artist written `@name` in an Anima prompt** was refused by `silicontrol` with Named Subjects on
  (“No subject is called @name”): a model that reads no images now keeps its `@` as text, as the
  rack already did.
- **The text encoder's time** in the rack could read “≈ 0.00 s” after a prompt read back from the
  render cache; only a prompt actually encoded now teaches it.
- **The time left** counted the running render as nothing until its first full step: the pace learned
  for that model and size now stands in.
- **The rack's seed** kept showing an old fixed seed after a `silicontrol` render with a random one; it
  now says Random.

## 0.9

### Report My Configuration now measures the chip

- **The diagnostic no longer renders a model.** In about 15 seconds, without any model, it maps what
  your Mac's chip computes: the matrix products of the models' blocks on the GPU, on the CPU's matrix
  unit and on both at once, fp16 and bf16 products, attention through the engine's three kernels,
  weight widening on the CPU and on the GPU — each result checked against the exact one, computed in
  double precision. The JSON report says what the chip computes, and whether it computes it right.
- **Fixed: with the Compact install, the diagnostic always said “differs from the reference”.** It
  compared the 8-bit weights' output with the full-precision reference: the weights differed, not the
  chip.

### The engine follows the map

- **Once you have run it, Siliconed uses what it measured, from the next launch:** the GPU and the
  CPU's matrix unit together on the large products, and at which share; the attention's heads split
  between the GPU and the CPU; the in-house attention kernel — each only if it is faster on this Mac,
  beyond the measurement's own noise, and only if it computed right. Until you run it, nothing
  changes. The sheet says what this Mac uses, and whether it applies now or at the next launch.
- After a macOS or Siliconed update, the map is set aside until you run it again.
- With a map, the same seed may give slightly different bits than without; the same Mac with the same
  map still gives the same bits.

## 0.8.2

### Fixed: Z-Image Turbo follows its recipe

- **8 steps are now 8 full-size evaluations, as the model card says.** Until 0.8.1, Siliconed ran
  7 (it followed an older diffusers schedule whose last step moved nothing), and at 1024² it
  computed the first two at half size. Both are gone; checked again against diffusers, stage by
  stage. The images come out cleaner, with finer detail.
- **Z-Image Turbo 1024² now takes 113–119 s** (118–120 s in Light), 512² ~34 s. The times
  published until 0.8.1 (82–85 s at 1024²) were for the shorter schedule; Siliconed's figures in the
  README are remeasured; its comparison with Draw Things now sets 8 evaluations against 8, Draw
  Things' figures being those measured on 13/10/2026.
- A Z-Image image made with 0.8.1 or earlier no longer comes out again to the bit; the same version
  on the same Mac still gives the same bits. Qwen-Image-2.1 is unchanged.

Timings are measured on a MacBook Pro M1 Pro with 16 GB.

## 0.8.1

### Fixed

- **The rack's last rows take the click again.** Just above the column's footer, the LoRA row,
  **+ LoRA** and **Import…** were drawn but did not respond until the column was scrolled. The
  footer now sits under the rack instead of over it.

### PNG metadata Civitai reads

- **Upload an image to Civitai and its settings show up.** Beside its own keys, each PNG now carries
  the text Civitai reads: the prompt with a `<lora:name:weight>` tag per LoRA, then the steps, the
  solver, the seed, the size and the model. Z-Image Turbo and Qwen-Image-2.1 renders credit their
  Civitai page with no manual entry.
- **LoRAs are credited too**, by the sha256 of the file as it was published, kept when you import
  it. A LoRA imported with an earlier version is named but not credited: import it again to credit it.

## 0.8

### Check for Updates

- **In the app menu, on demand only.** Siliconed asks GitHub for its latest release and compares it
  with the version running; if a newer one exists, it opens its page. Nothing is checked in the
  background, nothing is installed for you.

### Solvers (Developer Mode)

- **Euler ancestral, DPM++ 2M and UniPC**, besides Euler, on Z-Image Turbo and Qwen-Image-2.1: the
  same steps, the same σ, another walk between them. Each one is checked against diffusers'
  scheduler of the same name. Euler, the default, gives the same images as before, bit for bit.
- **Another image, the same time.** UniPC may recompose a Qwen-Image-2.1 picture; the ancestral
  solver may flatten a background. Edits keep image 1 under all four. Previews and sketches show
  each solver's own estimate. In the rack, the history caption, the PNG and `silicontrol add|grid
  --solver`.

### The numbers

- **Remeasured through the app**, every render queued by `silicontrol`: Z-Image Turbo 1024² in 82 to
  85 s, Qwen-Image-2.1 in 118 s, an edit with one image in 212 s, with two in 285 s; 0 swap-out.
  The README sets them next to the Draw Things engine on the same Mac. *Note (0.8.2): Z-Image ran 7 of the 8 evaluations of its recipe until 0.8.1; these Z-Image times are for 7 (see 0.8.2).*

Timings and memory are measured on a MacBook Pro M1 Pro with 16 GB.

## 0.7.1

0.7 was never released: 0.7.1 carries it, with the memory computation made exact in the cases it
missed.

### Memory: a fixed budget

- **Siliconed never takes more than its budget**: three quarters of the Mac's memory minus 2 GB
  (10 GB on a 16 GB Mac, 4 on an 8 GB one). It no longer reads how busy the Mac is: the same render
  on the same Mac always gets the same answer, whatever else is open. What the other apps hold is
  theirs.
- **Known before the first step.** Each render computes the memory it needs from its format, its
  prompt, its images and its LoRAs, takes the fastest plan that fits in the budget, and checks its
  own peak against that figure. Nothing switches plans halfway through any more. The figure is an
  upper bound: a long prompt on Qwen-Image-2.1, a batch of several images and the app's own memory
  are counted, and a render whose need cannot be computed is refused rather than started blind.
- **Greyed out ahead.** A format or a model beyond this Mac's budget is greyed out before you click,
  with the Mac it would need: “needs a Mac with 24 GB”.
- **Batches of Qwen-Image-2.1** no longer keep two copies of the model at once.
- Same images, bit for bit. Measured on the M1 Pro: Z-Image Turbo 1024² in 81 s, Qwen-Image-2.1
  1024² in 116 s; the largest edit (1024×1536, three images) peaks at 3.2 GB. *Note (0.8.2): Z-Image ran 7 of the 8 evaluations of its recipe until 0.8.1; these Z-Image times are for 7 (see 0.8.2).*
- The diagnostic report (schema 4) gives the budget, the need of each stage and the peak measured
  against it.

### Named Subjects (Experimental)

- **Nothing kept.** Subjects now live in memory only, like the session's images: nothing is written
  to disk, they go when the app quits. A subjects folder written by 0.6 is deleted at launch.
- **Images or Subjects.** The box above the prompt holds either the images of an edit (1 to 3) or
  your subjects (as many as you like, the prompt citing 3 at most) — one or the other, never both.
- **The name never reaches the model.** “@alice” becomes “the person in image 1”: a name read as
  content gave Alice in Wonderland.

Timings and memory are measured on a MacBook Pro M1 Pro with 16 GB.

## 0.6

### One Images box, above the prompt

- **The images come first.** On Qwen-Image-2.1, the box that holds the images to edit is now called
  Images and sits above the prompt: you lay the picture down, then say what to make of it. Its wires
  run past the prompt to the encoders that read them.
- **One budget, counted once.** With Named Subjects on (Experimental), the subjects live in the same
  box, under the edit's images: to the model, a subject you cite is one more image. The box's title
  counts both against the model's 3 images, and turns red past them.

### Memory

- **An idle Mac no longer refuses Qwen-Image-2.1 at 1024².** A plain generation was charged the
  memory of an edit with 3 images, and the safety margin ignored what macOS frees by compressing the
  other apps' memory. Now a render is charged the peak measured for its own number of images, and
  the margin counts that compression: on the Mac of the report, from 2.9 to 4.5 GB available for
  the same desktop. The no-swap rule is unchanged: everything is still measured at the worst case.

### Named Subjects (Experimental)

- **Compare with the subject.** “@ana as a western comic” keeps the picture's framing, as an edit
  does: the curtain under the image now compares the result with its image 1, whether it came from
  the Images box or from a subject (its frame, as it was sent).

### Under the hood

- Superseded kernels and settings removed (a scalar attention kernel, a half-precision mode): one
  version of each computation lives, and it is the one that is checked. Nothing changes in the
  images.

Timings and memory are measured on a MacBook Pro M1 Pro with 16 GB.

## 0.5

### Qwen-Image-2.1 is now Qwen's official Turbo

- **One model, from its publisher.** Qwen-Image-2.1 now runs Qwen's own distilled model,
  [Qwen-Image-2.1 Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo). Until 0.4, the app ran
  the base model under a third party's turbo LoRA (Viggle's); that LoRA and the base model are
  gone. Text-to-image, editing by instruction with 1 to 3 images and your own LoRAs work as before.
- **8 steps, on the schedule Qwen publishes.** The step count is fixed at 8: the 9-step mode is
  gone, and any other count is refused.
- **Compact and Light follow.** The Compact takes Comfy-Org's 8-bit (int8 convrot) Turbo, the
  Light unsloth's GGUF Q4_K_M Turbo; the Compact's 8-bit text encoder is unchanged. On disk:
  31.2 GB in Standard, 17.3 GB in Compact, 14.2 GB in Light (33.2, 19.4 and 16.2 GB before: the
  turbo LoRA is no longer stored).
- **An existing installation is recognized.** The Models window asks you to “Finish
  Installing…”: the old transformer and small files are removed, the Turbo's are downloaded in
  the same version (Standard, Compact or Light). The text encoder is kept: the Turbo's is the base
  model's, bit for bit, so it is not downloaded again. Fine-tunes of Qwen-Image-2.1 imported for
  the base model can no longer render and are removed.
- **Same license**: Qwen Research, non-commercial — the Turbo carries the base model's text.
- **Checked like the rest.** Every stage is compared with Qwen's reference implementation; the
  engine stays within 3.0·10⁻⁶ of the exact (fp64) computation.

### Faster than 0.4 for an image, slower for an edit

The Turbo takes 8 steps where the third-party LoRA took 6. We chose it anyway: it is the quality Qwen
publishes and checks, with no third-party piece in between that could change or disappear. Then we
made its steps cheaper, without lowering the precision: everything is still computed in fp32 and
checked against the exact computation.

- **The first two steps at half size.** At 1024² and above, a generation computes its first two
  steps at 512², then enlarges, as Z-Image already does. The image changes (the same seed gives
  another composition) but stays clean. Not under a LoRA or Detail, nor in an edit.
- **Attention shared between the GPU and the CPU.** In every layer, 13 of the 32 attention heads
  go to the CPU's matrix unit while the GPU computes the others.
- **Smaller savings**, with the same bits: the model is read in one stream, and normalizations are
  fused.

On the reference Mac:

- 1024² generation: ~120 s (~134 s in 0.4, ~160 s for the Turbo without these savings);
- an edit with 1 reference: ~210 s (~190 s), with 2 references ~285 s;
- the worst case, 1024×1536 with 3 references: ~515 s, 4.7 GB of memory at the peak, without any
  swap;
- the Light takes the same time as the Standard.

### Installation

- **Faster, and lighter on memory.** Preparing a downloaded model for the engine now takes seconds
  instead of minutes, and the next file downloads while the previous one is prepared. On a fast
  connection (85 MB/s), Qwen-Image-2.1 installs in ~6½ min in Standard (~8 min in 0.4), ~3½ min in
  Compact (~5½) and ~3 min in Light (~4); the network is now what sets the time. The installed
  model is the same, byte for byte.
- **No swap while installing.** The installation's memory peak goes from 4.6 GB to 2.2–2.5 GB, and
  freshly downloaded files no longer crowd the rest of your Mac out of memory: an installation
  that could swap on a busy Mac no longer does.

### Batches

- **Batches no longer swap.** Each image of a batch used to rebuild the model, and on a busy Mac a
  batch could end up swapping. Now every image is computed with the same model, then every image
  is decoded: the same images, with no swap, on Z-Image and Qwen-Image-2.1.
- **Including with your own LoRA.** On Qwen-Image-2.1, a batch with a LoRA of yours keeps the
  model, LoRA applied, from one image to the next.

Timings are measured on a MacBook Pro M1 Pro with 16 GB.

## 0.4

### Installation

- **Standard, Compact or Light.** Z-Image Turbo and Qwen-Image-2.1 install with the publisher's
  weights (Standard), with 8-bit weights published by third parties for the transformer and the text
  encoder (Compact: 11.7 GB instead of 20.4 for Z-Image, 19.4 GB instead of 33.2 for
  Qwen-Image-2.1), or with the transformer in 4 to 6 bits (GGUF Q4_K_M) and the Compact's text
  encoder (Light: 9.5 GB and 16.2 GB). The Light is preselected on a Mac with 8 GB of memory. The
  installed version keeps rendering until the new one is complete.
- **Downloads that resume.** Large files come in chunks, several at a time; a stalled chunk is asked
  again, and a cut download resumes where it stopped. Every file is still checked by sha256.
- **Signed and notarized.** The app and the disk image are signed with a Developer ID and notarized
  by Apple: they open with a double click.

### Editing

- **Edit from anywhere.** Right-click an image in the history and choose “Edit with
  Qwen-Image-2.1”, even when the rack is set to a model that does not edit: the rack switches to
  the editor and the image becomes image 1. A thumbnail dragged from the history onto the Edit box
  becomes a reference.
- **Original / edited curtain.** An edited image has a button that lays it over its original, with a
  line to drag across to see exactly what changed. Escape leaves it.

### Images

- **Detail at 1024².** “Detail: Normal · More · Most” now gives clean results at 1024² too, on
  Z-Image and Qwen-Image-2.1: its strength follows the size of the image, and it no longer leaves
  a grainy texture at high resolution.
- **Variations follow “Images”.** Subtle or strong variations of an image now make as many images
  as the rack's “Images” field (1 by default), instead of always four.

### Exploration

- **Pick the model in the panel.** The exploration panel has its own “Model” menu.
- **One status line.** The panel says where it is in a single line: “Sketch at n steps of N”, or
  “Finished images, N steps” for Qwen-Image-2.1, which now explores with finished images (its
  early sketches were blurry).

### Imported models

- **8-bit stays 8-bit.** A fine-tune imported in 8 bits — fp8, int8, GGUF Q8_0 or int8 convrot — is
  kept in 8 bits on disk, about half the size of the 16-bit file (Z-Image: 6.2 GB instead of 12.3
  GB). The computation is still fp32, and every weight is checked bit for bit against the
  publisher's own conversion. The app imports `.gguf` files as well as `.safetensors`.
- **GGUF down to 4 bits.** A `.gguf` fine-tune in Q4_0 to Q6_K is kept as published, its blocks
  copied whole (Z-Image: about 5 GB in Q4_K_M instead of 12.3 GB). Files below 4 bits, and 4-bit
  files outside GGUF, are refused, with the reason.

### Speed and memory

- **Z-Image is faster at 1024²**: about 82 s instead of about 107 s, and 153 s instead of 168 s at
  1024×1536, still without any swap. *Note (0.8.2): Z-Image ran 7 of the 8 evaluations of its recipe until 0.8.1; these Z-Image times are for 7 (see 0.8.2).*
- **A memory check on the machine's real state**: before each render, the app reads the memory it can
  really have at that moment (not just the Mac's total) and refuses, with the figures, a render that
  would not fit — instead of letting it swap. If memory gets short during a render, the engine
  switches to a leaner plan: the same image, a little slower, rather than swapping.

### Languages

- **German, Spanish and Italian**, besides English and French: the app follows the system language.

Timings are measured on a MacBook Pro M1 Pro with 16 GB.
