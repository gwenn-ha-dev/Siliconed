import Foundation

extension ModelManifest {
    /// **The checks of a model, as data**: what `silicheck` runs against the oracle's references (`goldens/`).
    package struct Checks: Sendable, Decodable {
        package let text: TextCheck?
        package let dit: DiTCheck?
        package let vae: VAECheck?
        package let img2img: StartCheck?
        package let render: RenderCheck?
        package let trajectory: TrajectoryCheck?
        package let vision: VisionCheck?
        package let references: ReferencesCheck?
        /// An edit's references as their posterior's samples (`ModelManifest.References.posterior`), a stage `references`.
        package let copies: CopiesCheck?
        package let writer: WriterCheck?
        /// A video's keyframe (`ModelManifest.Keyframes`), stages `keyframe` and `keyframe-text`.
        package let keyframe: KeyframeCheck?
        /// A video's sound (`GraphSound`), a stage `audio`, and its movie (`GraphFilm`), a stage `movie`.
        package let audio: SoundCheck?
        package let movie: MovieCheck?
    }

    /// **A soundtrack's decoder on the reference's latent** (`latent`, a tensor `[channels, C, n]` of `reference`), its
    /// waveforms (`waveforms`) per channel at the fp64 witness (`witness`). A file's name is written without its extension.
    package struct SoundCheck: Sendable, Decodable {
        package let oracle: String
        package let reference: String
        package let witness: String
        package let latent: String, waveforms: String
    }

    /// **The movie a render writes, from the references' own latents**: the video's of the VAE's check (`VAECheck`), at each
    /// of its sizes, as many frames as its reference holds, with as much of the sound's latent (`SoundCheck`) as they last.
    package struct MovieCheck: Sendable, Decodable {
        package let oracle: String
    }

    /// **A video's keyframe** (`silicheck <family> keyframe`), at each of `sizes` (`{size}` in a file's name, the
    /// canvas's): the reference's picture (`source`, bytes `[h, w, 3]`) put on the canvas by Pillow's Lanczos, stretched
    /// (`canvas`), to the byte; its planes as the pipeline hands them to the VAE's encoder (`pixels`) to the bit; the
    /// encoder's moments (`moments`) and the latent sampled under the pipeline's seed (`PublishedPipeline.keyframes`) as
    /// the manifest's keyframes say (`latent`), per plane at the fp64 witness (`witness`); the canvas's patches as the vision
    /// tower reads them, to the bit, against the text's reference (`text.pictures`' `pixels`). Then the canvas read with the
    /// prompt (`keyframe-text`): the text's check with one picture (`TextCheck.Pictures`). A file's name is written
    /// without its extension.
    package struct KeyframeCheck: Sendable, Decodable {
        package let sizes: [String]
        package let oracle: String
        package let reference: String
        package let witness: String
        package let source: String, canvas: String, pixels: String, moments: String, latent: String
        package let text: TextCheck
    }

    /// **An edit's references where they are their posterior's samples** (`silicheck <family> references`), from the
    /// reference's pictures (`pictures`: its tensors of bytes `[h, w, 3]`): each copy the resize step makes, of a picture
    /// kept at its size (`kept`: the source's tensor, its VAE copy the reference's) and of a smaller one (`small`: the
    /// source's, its copies' tensors, the VAE's and the vision's), to the byte; the VAE's copy cut to cells, its planes
    /// (`pixels`) to the bit; the encoder's moments (`moments`) and the latent sampled off the reference's seed (`seed`, a
    /// key of its JSON) and cut to patches (`latent`), per plane at the fp64 witness (`witness`); then the vision's copies
    /// of `vision` (its file's `cut{i}`, `grid{i}`, `pixel_values{i}`, `count` of them) brought to the multiple, their grids
    /// and patches to the bit. A file's name is written without its extension.
    package struct CopiesCheck: Sendable, Decodable {
        package let oracle: String
        package let reference: String
        package let witness: String
        package let seed: String
        package let kept: Kept
        package let small: Small
        package let pixels: String, moments: String, latent: String
        package let vision: Vision

        package struct Kept: Sendable, Decodable { package let source: String, vae: String }
        package struct Small: Sendable, Decodable { package let source: String, vae: String, vision: String }
        package struct Vision: Sendable, Decodable {
            package let reference: String
            package let count: Int
            package let cuts: String, grids: String, pixels: String
        }
    }

    /// **The text encoder made to write** (`silicheck <family> writer`), on the check's own cases:
    /// each case's reference (`reference`, `{case}` its name) and the publisher's run in bf16 teacher-forced on it
    /// (`half`); the int8 encoder on its single case against the fp32 run on its weights dequantized (`int8`). A reference's
    /// file is written without its extension.
    package struct WriterCheck: Sendable, Decodable {
        package let oracle: String
        package let reference: String
        package let half: TrajectoryCheck.Half
        package let int8: String
    }

    /// **The vision tower against the reference's**, on each of its pictures alone (`count`, `{i}` from 0 in a tensor's
    /// name): from the reference's patches (`pixels`) and grid in patches (`grids`, `[frames, h, w]`), each output of the
    /// tower (`outputs`: the graph's name — `tokens`, `deepstack<j>`, `layer<i>` the i-th block's output — → the reference's) by
    /// the rule beside the publisher's run in bf16 (`half`). The reference's file is written without its extension.
    package struct VisionCheck: Sendable, Decodable {
        package let oracle: String
        package let reference: String
        package let half: TrajectoryCheck.Half
        package let count: Int
        package let grids: String, pixels: String
        package let outputs: [String: String]
    }

    /// **A reference picture as the model reads it, from its file**, bit for bit (`ManifestDenoisingModule`): its size, its
    /// resampling, the planes the VAE's encoder reads and the patches the vision tower reads. The reference's pictures
    /// (`pictures`, a value naming the oracle's test pictures), the patches of all of them one after the other (`patches`),
    /// each one's planes in `encoded` (`image`, `{i}` from 0); then one picture alone (`alone`: its JSON's `picture`, its
    /// planes `image`, its patches `patches`), one with transparency. A file's name holds `{size}`, the side.
    package struct ReferencesCheck: Sendable, Decodable {
        package let sizes: [String]
        package let oracle: String
        package let pictures: RenderCheck.Value
        package let patches: TrajectoryCheck.Tensor
        package let encoded: String
        package let image: String
        package let alone: Alone

        package struct Alone: Sendable, Decodable {
            package let reference: String
            package let picture: String
            package let image: String, patches: String
        }
    }

    /// **The whole text against the reference's**, each piece from the reference's own input (one thing judged at a
    /// time): each tokenizer's identifiers of the reference's prompt (`tokens`: the manifest's tokenizer → the reference's
    /// tensor), bit for bit, and on a corpus of edge cases where one is written (`corpus`: a tokenizer → its JSON of
    /// `text`, `ids`, and the cut it was written under); then each graph of the manifest's text, in its order (`graphs[i]`), from the reference's tensors
    /// (`inputs`: the graph's input → the reference's tensor), its output against the reference's (`output`), by the rule
    /// beside the publisher's run in bf16 (`half`). The reference's file is written without its extension (its JSON beside it).
    /// `masks`: a reference's tensor padded in the middle → its mask, its values read where the mask is not zero (the
    /// render runs the real tokens alone). `stacks`: a stack's own reference and run (its own encoder), read
    /// in place of `reference` and `half` under `--stack`. `lengths`: the same graphs on longer texts, a stage each
    /// (`text-<name>`).
    package struct TextCheck: Sendable, Decodable {
        package let oracle: String
        /// The float stack's reference and run; none for a model without one (its `stacks` alone).
        package let reference: String?
        package let half: TrajectoryCheck.Half?
        package let prompt: RenderCheck.Value
        package let tokens: [String: String]
        package let masks: [String: String]?
        package let corpus: [String: Corpus]?
        package let graphs: [Graph]
        package let stacks: [String: Written]?
        package let lengths: [String: Length]?
        /// The template's first identifiers the reference drops (a value of its JSON), the pipeline's own.
        package let dropped: RenderCheck.Value?
        /// The text read with pictures (`--edit N`).
        package let pictures: Pictures?

        /// **The text read with N pictures** (`--edit N`, N of `counts`): the reference's prompt (the check's key) and its
        /// pictures' patches (`pixels`) and grids (`grids`, `[frames, h, w]` each) from its file; its identifiers (the check's
        /// tensor), each row's position on three axes (`positions`, `[3, rows]`) bit for bit; the rotation's table
        /// (`cos`, `sin`) within 1e-3; the text from the reference's identifiers and patches (the graphs' last output) by the
        /// rule beside the publisher's run in bf16 (`half`). A file's name holds `{edit}`, N, and `{size}`, the side.
        /// Where the reference writes the first graph's first layers alone (`layers`: a layer's index → its tensor), those
        /// layers and the tower's rows (`tower`: `merged`, `deepstack<j>` → the reference's tensors) in place of the text;
        /// `tags`, the reference's tensor marking each row of text (non-zero) and not of a picture's vision block.
        package struct Pictures: Sendable, Decodable {
            package let counts: [Int]
            package let oracle: String
            package let reference: String
            package let half: TrajectoryCheck.Half
            package let grids: String, pixels: String
            package let positions: String?
            package let cos: String?, sin: String?
            package let layers: [String: String]?
            package let tower: [String: String]?
            package let tags: String?
        }

        /// **The same graphs on a longer text** (a recurrence carried past its chunk, the longest prompt admitted): from
        /// its reference's own inputs, by the rule beside its run; its identifiers not judged (the check's prompt's are).
        /// `reference` and `half`, the float stack's; `stacks`, as the check's. A stack it writes nothing for, refused.
        package struct Length: Sendable, Decodable {
            package let reference: String?
            package let half: TrajectoryCheck.Half?
            package let stacks: [String: Written]?
        }

        /// A corpus of edge cases (its JSON's `text`, `ids`), written under a cut of `cut` identifiers where it says one.
        /// `cases`: the corpus written as a reference (`file`, without its extension), each case a tensor of its
        /// identifiers, its text the `prompt` of that key of its JSON's `cases`; a case the reference cut (`tokens` under
        /// `before_the_cut`) is no render's, not read.
        package struct Corpus: Sendable, Decodable {
            package let file: String
            package let cut: Int?
            package let cases: String?
        }

        /// A graph's inputs, its output carried on (`output`) and its others judged too (`outputs`: the graph's name →
        /// the oracle's); `stacks`: by stack, where the reference writes its outputs when not in the text's (a
        /// fusion the DiT's reference runs), the inputs read from `inputs` there.
        /// `lengths`: on a longer text (`TextCheck.lengths`'s name), by stack, where its outputs are written apart.
        package struct Graph: Sendable, Decodable {
            package let inputs: [String: String]
            package let output: String
            package let outputs: [String: String]?
            package let stacks: [String: Written]?
            package let lengths: [String: [String: Written]]?
        }

        /// A reference and the publisher's run beside it; `inputs`, the file the inputs are read from where not that one.
        package struct Written: Sendable, Decodable {
            package let reference: String
            package let half: TrajectoryCheck.Half
            package let inputs: String?
        }
    }

    /// **One evaluation of the DiT against the reference's**, boundary by boundary: the reference's latent, text and
    /// time (`inputs`: `latent`, `text`, `time`, its tensors) given to the DiT drawn from the manifest, at the told time
    /// (`PublishedPipeline.Schedule.told`); each boundary read where the graph's name says (`boundaries`: the oracle's
    /// name, the graph's — a group of the cycle, the stream after it; a place of rows, its rows after the edge that writes
    /// it; a place of values, after the evaluation), the output against the reference's (`output`) per latent plane at
    /// the fp64 witness where one is written, by the rule beside the publisher's run (`stacks`: each stack's
    /// reference, its bf16 or W8A8 run, its witnesses: a boundary judged at the first that writes it). A file's name holds
    /// `{size}`; the reference's is written without its extension. `textFirst`: the reference writes a stream's rows the
    /// text's first, then the latent's (the engine holds the latent's first, the text's after them). `told`: the
    /// reference's time is the one its DiT is told, given as it is.
    package struct DiTCheck: Sendable, Decodable {
        package let sizes: [String]
        package let oracle: String
        package let stacks: [String: Judged]
        package let inputs: [String: String]
        package let output: String
        package let boundaries: [[String]]
        package let textFirst: Bool?
        package let told: Bool?
        /// Where the DiT reads the step's index (`GraphDiT.Kind.step`): the key of the reference's JSON that writes it.
        package let step: String?
        /// **The other streams the DiT steps beside the latent** (`GraphDiT.Kind.latents`, MiniMax H3's sound), by the
        /// pipeline's stream: the reference's tensors of its latent in (`latent`) and its velocity (`output`), the key of
        /// its JSON that writes its time (`time`).
        package let streams: [String: Stream]?
        package struct Stream: Sendable, Decodable {
            package let latent: String, output: String, time: String
        }
        /// The same evaluation with a video's keyframes (`dit-keyframe`).
        package let keyframes: Keyframes?
        package let lora: LoRA?
        package let guided: Guided?
        package let prefix: Prefix?
        /// **The same evaluation in an edit** (`--edit N`, N of `counts`, the float stack's): its reference, its run beside it
        /// and its text (the prefix's, with N pictures) stand for the check's. A file's name holds `{edit}`, N.
        package let edit: Edit?

        /// **An evaluation over a prefix** (`ModelManifest.Denoiser.Prefix`, `GraphDiT.Prefix`): the reference writes its
        /// latent input and its output token-major (`[cells, channels]`), the references' tokens first in the input, the
        /// target's after them; the encoder's rows its text (`text`, a tensor of another file), the picture's slots among
        /// them marked by `slots` (a tensor of the reference, its first rows the encoder's), each picture's latent grid and
        /// the target's last in `shapes` (a key of the reference's JSON, `[frames, h, w]` each). The layout judged before
        /// the evaluation: the segments (`segments`, a key of its JSON: `[start, end, text]` each), the target's rows
        /// (`target`, a mask of the reference), the CPU's tables (`rope`: the graph's places, in order, their real and
        /// imaginary parts against the reference's tensors `cos` and `sin`).
        ///
        /// A boundary of such a DiT is read in both passes: `[oracle, item]`, the stream after that item in the part run
        /// once (the prefix's rows) then in the cycle (the target's), joined as the reference writes the joint sequence;
        /// `[oracle, item, once]`, the part run once's own item where it differs (`""`: none, the target's rows alone,
        /// judged against the reference's last ones); a fourth, `text` (the prefix's text rows, the reference's at the
        /// encoder's rows that are no slot) or `pictures` (the prefix's references' rows, then the target's). A place of
        /// values named with its part run once's: the cycle's values, then the part run once's.
        package struct Prefix: Sendable, Decodable {
            package let text: TrajectoryCheck.Tensor
            package let slots: String
            package let shapes: String
            package let segments: String
            package let target: String
            package let rope: Rope

            package struct Rope: Sendable, Decodable {
                package let tables: [String]
                package let cos: String, sin: String
            }
        }

        /// **The same evaluation with keyframes** (`dit-keyframe`, `GraphDiT.Clock`), on the stack `stack`: a case by the
        /// ends of the video its keyframes hold (`--anchors`, `GraphDiT.Clock.Anchor` in packed order), `cases` each one's
        /// name in a file's (`{anchors}`). From the reference's clean latents (`clean`, `[keyframes, channels, h, w]`; the
        /// case `apart` names, its one keyframe's `[channels, h, w]` in another file) and its seed (`seed`, a key of its
        /// JSON): the draws in the pipeline's order (`GraphDiT.Clock.drawn`), the keyframes noised to the point the
        /// pipeline holds them at against `conditions`, the video's and the sound's noise against the inputs, to the bit;
        /// the text's rows of a keyframe's vision block, the reference's `tags` at 0.
        package struct Keyframes: Sendable, Decodable {
            package let cases: [String: String]
            package let oracle: String
            package let stack: String
            package let reference: String
            package let half: TrajectoryCheck.Half
            package let seed: String
            package let clean: String, conditions: String, tags: String
            package let apart: [String: TrajectoryCheck.Tensor]?
        }

        /// Where the DiT lays its images on frames (`frames`, `GraphDiT.Frames`): the text the reference's own (the check's
        /// input), the stack the one the reference is written for (`stack`).
        package struct Edit: Sendable, Decodable {
            package let counts: [Int]
            package let oracle: String
            package let reference: String
            package let half: TrajectoryCheck.Half
            package let text: TrajectoryCheck.Tensor?
            package let stack: String?
            package let frames: Frames?
        }

        /// **An edit's references on frames**, from the reference's moments (`moments`, `{k}` from 0) and seed (`seed`, a
        /// key of its JSON): the render's own draws (`ManifestParts.drawn`), the image's noise against the reference's
        /// latent input and each reference noised to the pipeline's point against `conditions`, to the bit; the rows'
        /// positions (`positions`, `[rows, 3]` in float64, `[text | references | image]`) to the bit; the text's rows of a
        /// picture's vision block, the reference's `tags` at 0; the time, σ the key `sigma` of its JSON.
        package struct Frames: Sendable, Decodable {
            package let seed: String
            package let moments: String, conditions: String
            package let positions: String, tags: String
            package let sigma: String
        }

        /// **The same evaluation guided** (`dit-guided`), as the pipeline's guided step makes it: the DiT's reference's
        /// inputs, the unconditional side given the reference's negative text (`negative`), its identifiers the template's
        /// negative prompt's through the tokenizer named (`ids`: the tokenizer → the reference's tensor), bit for bit;
        /// the conditional output against the DiT's reference, the unconditional (`unconditional`) and their combination at
        /// the pipeline's scale (`combined`) against this one's, by the rule beside the stack's run. By stack.
        package struct Guided: Sendable, Decodable {
            package let oracle: String
            package let stacks: [String: Written]
            package let negative: String
            package let ids: [String: String]
            package let unconditional: String
            package let combined: String

            package struct Written: Sendable, Decodable {
                package let reference: String
                package let half: TrajectoryCheck.Half
            }
        }

        package struct Judged: Sendable, Decodable {
            package let reference: String
            package let half: TrajectoryCheck.Half
            package let witness: [String]?
        }

        /// **The same evaluation under a user's LoRA** at strength 1, the file the oracle was given (`file`, a value of
        /// the reference's JSON) given to the check (`--lora`): the same inputs, output and boundaries, each boundary
        /// the reference writes judged beside the publisher's run in bf16 with the LoRA kept apart (`half`), the output
        /// per latent plane at the fp64 witness (`witness`). A file's name holds `{size}`; the reference's is written
        /// without its extension. **Without a reference under a LoRA** (`change`): the change the LoRA brings (with − at
        /// strength 0) on the int8 stack against the float one's, the text's graphs beside the DiT run under it from the text
        /// check's inputs, each of their outputs `change` names within its bar, the boundaries and the output within the
        /// floor two rounded runs leave (each stack's reference and run of the DiT's check).
        package struct LoRA: Sendable, Decodable {
            package let sizes: [String]
            package let oracle: String?
            package let reference: String?
            package let half: TrajectoryCheck.Half?
            package let witness: String?
            package let file: RenderCheck.Value?
            package let change: [String: Double]?
            /// The publisher's run (`half`) is the DiT's without the LoRA, on the same inputs: the bar is its distance from
            /// the DiT's reference (the float stack's), + 25 %, on the worst latent channel; no boundary judged.
            package let bare: Bool?
            /// The stack the reference is written for (the float one where none is said).
            package let stack: String?
            /// The text's graphs that read the DiT's file run under the LoRA from the text check's inputs, their output
            /// judged against this tensor of the reference (the text the DiT is given, its own).
            package let text: String?
            /// What the text's graph that reads the DiT's file is given (the encoder's states), for a model with no text check.
            package let states: TrajectoryCheck.Tensor?
        }
    }

    /// **The VAE's decoder on the reference's latent** (`latent`, a tensor of `reference`), its picture (`image`) per
    /// plane at the fp64 witness (`witness`) beside the publisher's run in bf16 (`half`); a rectangle's transposed
    /// picture must deviate. A video's: its latent `[C, frames, h, w]` in clips (`GraphClips`), its frames `[3, frames, h, w]`.
    /// A file's name holds `{size}`; the reference's is written without its extension.
    package struct VAECheck: Sendable, Decodable {
        package let sizes: [String]
        package let oracle: String
        package let reference: String
        package let latent: String
        /// The reference's latent written as the DiT's tokens `[h·w, C]`: the tensor whose shape is its planes' `[C, h, w]`.
        package let tokens: String?
        /// The reference's picture; written RGBA, its RGB judged (the picture a render hands back).
        package let image: String
        package let witness: String?
        /// The publisher decoding in bf16; none for a VAE its pipeline runs in f32, judged at the witness against the reference alone.
        package let half: TrajectoryCheck.Half?
        /// The encoder judged alone, a stage of its own (`vae-encode`).
        package let encoder: Encoder?

        /// **The VAE's encoder on the reference's pictures** (`pictures`, `{i}` from 0, each its planes as the encoder reads
        /// them): its output (`raw`, not yet normalized) and the latent the DiT reads (`latent`), plane by plane beside the
        /// publisher encoding in bf16 (`half`). A file's name holds `{size}`; the reference's is written without its extension.
        package struct Encoder: Sendable, Decodable {
            package let sizes: [String]
            package let oracle: String
            package let reference: String
            package let half: TrajectoryCheck.Half
            package let count: Int
            package let pictures: String, raw: String, latent: String
        }
    }

    /// **An image to start from** (`StartImageReference`): the reference's picture through the VAE's encoder beside the
    /// publisher's run in bf16 (`half`), the first step, σ and the starting latent exact, then the app's render from the
    /// picture of the reference's prompt (`prompt`). A file's name holds `{size}`; the reference's is written without its extension.
    package struct StartCheck: Sendable, Decodable {
        package let sizes: [String]
        package let oracle: String
        package let reference: String
        /// The publisher encoding in bf16; none for an encoder its pipeline runs in f32, judged per plane against the reference.
        package let half: TrajectoryCheck.Half?
        package let prompt: RenderCheck.Value
        /// What the reference was rendered under, beyond the prompt (`RenderCheck.lora`, `guidance`).
        package let lora: String?
        package let guidance: Double?
    }

    /// **Each step of a render judged alone, from the reference's own latent at that step**: the reference's prompt and
    /// seed rendered by the app (`Engine.render`), its text the reference's (`text`), each step evaluating the reference's
    /// latent there (`velocity`'s step); the seed's noise and the σ exact, each step's derivative against the
    /// reference's velocity by the rule, at the error of the publisher's DiT in bf16 (`half`; W8A8 for the int8 stack) on the
    /// same latent, against its fp64 witness where one is written (`witness`). A file's name holds `{size}`, a tensor's
    /// or a file's `{step}`.
    package struct TrajectoryCheck: Sendable, Decodable {
        package let sizes: [String]
        /// The one stack its references were written for.
        package let stack: String
        /// The oracle's commands that write the references.
        package let oracle: String
        /// The references' file, without its extension: `latent_init`, `latent_<step>`, each step's velocity, the σ (a
        /// tensor, or its JSON's).
        package let reference: String
        package let velocity: String
        /// The prompt rendered; none where the steps are evaluated without a render (`streams`).
        package let prompt: RenderCheck.Value?
        package let seed: RenderCheck.Value
        package let text: Tensor
        package let half: Half
        package let witness: Tensor?
        /// **The other streams the DiT steps beside the latent**, by the pipeline's stream (`GraphDiT.Kind.latents`, MiniMax
        /// H3's sound). With them, the reference's first steps (as many as it writes velocities), on its own frames, are
        /// evaluated by the loop's pieces (`StreamWalks`, `GraphDenoiser`) rather than by a whole render.
        package let streams: [String: Stream]?
        /// A stream's tensors: its latents `<latent>_init` then `<latent>_<step>`, each step's velocity, its σ.
        package struct Stream: Sendable, Decodable {
            package let latent: String, velocity: String, sigmas: String
        }
        /// The tensor of the pipeline's told times, where the reference writes them.
        package let told: String?
        /// Where the reference writes the latent token-major (`[cells, channels]`), the app's planar.
        package let tokens: Bool?
        /// Where the reference's velocity is the opposite of the derivative the solver walks.
        package let negated: Bool?
        package let lora: String?
        package let guidance: Double?
        /// The same steps in an edit, where the model reads pictures beside its text (`--edit N`).
        package let edit: Edit?

        /// A tensor of a references' file. `slots`: a tensor of the same file marking the text's rows a picture's slots
        /// take (non-zero), where the encoding hands its DiT only the others.
        package struct Tensor: Sendable, Decodable {
            package let file: String
            package let tensor: String
            package let slots: String?
        }

        /// **An edit's steps**, `--edit N` for N of `counts`: the reference rendered from N pictures (`pictures`, a value
        /// of a references' JSON naming the oracle's test pictures), at the width and height its JSON writes; the
        /// pictures' latents are the reference's (`latents`, a tensor of `reference`, in the form the family's encoding
        /// hands its DiT), given to the render as its text is. These fields stand for the check's; a file's name holds
        /// `{edit}`, N.
        package struct Edit: Sendable, Decodable {
            package let counts: [Int]
            package let oracle: String
            package let reference: String
            package let prompt: RenderCheck.Value
            package let seed: RenderCheck.Value
            package let text: Tensor
            package let half: Half
            package let pictures: RenderCheck.Value
            package let latents: String
        }

        /// The publisher's DiT on the same latents, in bf16 (`int8` false) or W8A8, and the oracle's command that writes it;
        /// `tensor`, its output's name where not the check's (a run that writes its output alone, under another name).
        package struct Half: Sendable, Decodable {
            package let file: String
            package let oracle: String
            package let int8: Bool?
            package let tensor: String?
        }
    }

    /// **A whole render against the reference's picture**: the reference's prompt and seed rendered by the app
    /// (`Engine.render`), its picture judged against the reference's fp32 one — past `bar` dB, or, where diffusers' own
    /// bf16 render is written (`bf16`), no more than 3 dB under it; the int8 stack's finite, its PSNR said, not judged.
    /// A file's name holds `{size}`, the size checked. **A video's** (`sound`): `picture` holds its frames
    /// `[3, frames, h, w]` and `sound` names, in the same file, its waveforms `[channels, samples]`; the movie is read back
    /// from its own file, every frame and its sound there, finite, the PSNR of its frames said.
    package struct RenderCheck: Sendable, Decodable {
        package let sizes: [String]
        package let stacks: [String]
        package let steps: Int
        /// The oracle's commands that write the references.
        package let oracle: String
        package let picture: Picture
        package let sound: String?
        package let prompt: Value
        package let seed: Value
        package let bf16: Picture?
        package let bar: Double?
        /// What the reference was rendered under, beyond the prompt: a LoRA the check is given (`--lora`, the file the
        /// oracle names), a guidance.
        package let lora: String?
        package let guidance: Double?
        /// The same render in an edit, `--edit N`.
        package let edit: Edit?

        /// **An edit's render** (`--edit N`, N of `counts`, the reference's N pictures, `pictures`), at the width and height
        /// its JSON writes (`size`, a file without its extension); its picture, bf16 render, prompt and seed stand for the
        /// check's. A file's name holds `{edit}`, N.
        package struct Edit: Sendable, Decodable {
            package let counts: [Int]
            package let oracle: String
            package let picture: Picture
            package let bf16: Picture?
            package let prompt: Value
            package let seed: Value
            package let size: String
            package let pictures: Value
        }

        /// A tensor of a references' file: `planes` of it kept (an RGBA reference's 3 first), `unit` when it holds
        /// [0, 1] (the publisher's 8-bit picture, compared in the app's [−1, 1]).
        package struct Picture: Sendable, Decodable {
            package let file: String
            package let tensor: String
            package let planes: Int?
            package let unit: Bool?
            package let oracle: String?
        }

        /// A value of a references' JSON (its file without `.json`).
        package struct Value: Sendable, Decodable {
            package let file: String
            package let key: String
        }
    }
}
