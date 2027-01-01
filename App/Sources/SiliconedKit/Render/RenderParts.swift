import Foundation
import SiliCore

/// **A family's part of a render**: what differs from one family to the other — its text, its image stage, its DiT
/// and the time it is told, what its decoder reads and gives. Everything else is `RenderLoop`'s, the same for all.
///
/// The stages are called in this order, each once a batch: `tokens`, `admitDenoiser`, `encode`, `image` (when
/// `encodes`), `give`, then `decoderInput` and `picture` once an image; `denoiser` from the judgment on, by a task of
/// its own, beside the text where the family opens its DiT ahead (`opensAhead`), after it otherwise. What one stage makes for a later one (ids, a
/// conditioning, an edit's references) the family keeps.
package protocol RenderParts: SendableMetatype {
    associatedtype Decoder: RenderDecoder
    /// What `admitDenoiser` judged: what `denoiser` opens.
    associatedtype Judged: Sendable = Arithmetic.Admitted
    /// The family's part of `request` on `model`, as admitted: what it refuses before any computation (a module of
    /// another family, a LoRA it does not recognize) thrown here.
    init(_ request: Request, _ admitted: Admission, model: Model) throws
    /// **What the family refuses of a request on its pictures' sides alone** (`RequestOutline`): the prompt past its bound,
    /// an edit's text past its encoder's, a picture under the model's floor — what `init` and `tokens` refuse at the render,
    /// by the same functions, judged before the queue (`FamilyTraits.admit`) so that an accepted request does not fail on them.
    static func admit(_ outline: RequestOutline, model: Model) throws
    /// Whether the render has an image stage: an image to start from, or an edit's references.
    var encodes: Bool { get }
    /// The prompt tokenized: the tokens the render reports.
    mutating func tokens() throws -> Int
    /// **The text encoded, or read from `RenderCache`**: whether it was. `ahead`: the DiT opening beside the family's
    /// last stage before it (`Stage.Ahead`) — the family says it comes (`next`) right before that stage, the last it
    /// opens before the DiT; nil where the image stage comes after the text, or the DiT does not open ahead.
    mutating func encode(ahead: Stage.Ahead?) async throws -> Bool
    /// The image stage (`encodes`): the latent to start from, or nil when what it encodes goes to the DiT instead.
    /// `ahead`, as `encode`'s: the family says it comes right before its last stage (its last reference's encoder).
    mutating func image(ahead: Stage.Ahead?) async throws -> Latent?
    /// **The DiT for the batch, judged under B from what the tokens say** — its shapes, its LoRAs —, nothing allocated nor
    /// read, on the floor the process comes back to (`Arithmetic.admit`): `OverBudget` before any computation of the
    /// render, the text's included. Its functions built and named once: what `denoiser` opens. `pending`: the bytes the
    /// loop will hold beside it once it runs (`RenderLoop.held`), counted on that floor.
    func admitDenoiser(height: Int, width: Int, pending: Int) async throws -> Judged
    /// **The DiT `judged`, opened under B**, the text not read yet (`give`): by a task of its own, beside the family's
    /// last stage before it where B holds both (`opensAhead`); its plan judged again on the floor then, `pending` on it.
    func denoiser(_ judged: Judged, height: Int, width: Int, pending: Int) async throws -> any RenderDenoiser
    /// **What the DiT reads once, given once the text is encoded** and the image stage done: the text, an edit's references.
    func give(_ dit: any RenderDenoiser) async throws
    /// Whether its DiT opens from the tokens alone (`denoiser`), beside the text: not where the text is fused into it
    /// before it opens (Krea 2's fusion holds its stage before the DiT's).
    var opensAhead: Bool { get }
    /// **What its stages would specialize**, after `tokens`: the text, the image stage (`encodes`) and the DiT, each at
    /// the shapes the render opens it (`SiliCore`'s `prepare`), nothing allocated, nothing computed.
    func prepare(height: Int, width: Int) throws -> [Preparation]
    /// **The DiT's latent, stream by stream**, in the order its derivative gives them back: each its values and the σ
    /// the solver walks it on, from `schedule` (the denoiser's, `DenoisingModule.sigmas`). One stream by default: the
    /// latent `[C, height, width]` of `space` on that schedule.
    func streams(_ space: LatentSpace, height: Int, width: Int, schedule: [Float]) throws -> [LatentStream]
    /// **A seed's noise over every stream**, in their order — the one a variation draws too. `Latent.noise` by default.
    func noise(_ space: LatentSpace, height: Int, width: Int, seed: UInt64) -> [Float]
    /// **What the DiT reads once an image, from its seed**, before that image's first step: a held starting image's
    /// rows, noised by the seed's own draw (`DenoisingModule.holdsStartImage`). Nothing by default.
    func begin(_ dit: any RenderDenoiser, seed: UInt64) async throws
    /// **What this Mac has yet to measure for its VAE**, before its stages are judged (`GraphVAE.measureFormats`), nothing else on
    /// the GPU. Nothing by default.
    func measureFormats() async throws
    /// **The decoder of the render's latents judged under `budget`**, nothing allocated (`BandStage.admit` at
    /// the render's grid, for a picture): `OverBudget` otherwise; what the render opens after its DiT.
    func admitDecoder(height: Int, width: Int, budget: Int) throws -> Decoder.Admitted
    /// **What the decoder would specialize** under `budget`, nothing allocated (`BandStage.prepare`, for a picture).
    func prepareDecoder(height: Int, width: Int, budget: Int) throws -> [Preparation]
    /// What the decoder reads of a final latent (the family's normalization).
    func decoderInput(_ latent: [Float]) -> [Float]
    /// The picture's planes `[3, H, W]` of what the decoder gave.
    func picture(_ decoded: [Float]) -> [Float]
}

extension RenderParts {
    package var opensAhead: Bool { true }
    package func measureFormats() async throws {}
    package func streams(_ space: LatentSpace, height: Int, width: Int, schedule: [Float]) -> [LatentStream] {
        [LatentStream("", count: space.channels * height * width, schedule: schedule)]
    }
    package func begin(_ dit: any RenderDenoiser, seed: UInt64) async throws {}
    package func noise(_ space: LatentSpace, height: Int, width: Int, seed: UInt64) -> [Float] {
        Latent.noise(space, height: height, width: width, seed: seed).values
    }
    package func decoderInput(_ latent: [Float]) -> [Float] { latent }
    package func picture(_ decoded: [Float]) -> [Float] { decoded }
}

/// **A family's DiT as the loop runs it**: closed by the loop once its last evaluation is done, beside the decoder.
package protocol RenderDenoiser: AnyObject {
    /// The derivative the solver walks for `latent` at step `step`, each of its `streams` (laid one after the other) at the
    /// σ of its own schedule there: the family's time (the solver's integer timestep at `first`, or its own), its sign.
    func derivative(_ latent: [Float], streams: [LatentStream], step: Int, solver: Solver, first: Bool) async throws -> [Float]
    /// Everything it holds let go (`Stage.close`).
    func close() async
    /// **The evaluations left**, told before each, that one included: this image's and the batch's after it — what its
    /// DiT weighs a move of the ANE's share against (`SiliCore.Block.expect`).
    func expect(evaluations: Int)
}

/// **A DiT that runs one cycle of its block an evaluation**: the evaluations left are its block's cycles left.
package protocol BlockDenoiser: RenderDenoiser {
    var block: Block { get }
}

extension BlockDenoiser {
    package func expect(evaluations: Int) { block.expect(cycles: evaluations) }
    package func close() async { await block.close() }
}
