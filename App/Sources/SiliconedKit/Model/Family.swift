import Foundation
import SiliCore

/// A family of models: an architecture, and the models published of it (`models`), which share their graphs, their text encoder
/// and their VAE. **Everything a family is lives in its manifest**; the rest of the app reads only its `traits`. Adding one drawn from its manifest: the manifest, a case here and in `every`, its
/// checks in `Verification`'s registry (`GraphStages`).
package enum Family: String, CaseIterable, Sendable, Codable {
    case zImage = "z-image"
    case anima
    case krea2
    case mossImage = "moss-image"
    case qwenImage21 = "qwen-image-2.1"
    case ideogram46 = "ideogram-4.6"
    case flux2Klein4B = "flux2-klein-4b"
    case flux2Klein9B = "flux2-klein-9b"
    case h3Image = "h3-image"
    case h3

    /// **Every family, in the catalog's order**: one whose manifest has a stack to install. A family without one yet (its text
    /// or its VAE ported before its DiT) is no model the app offers: it is not listed, its checks run
    /// (`Family(rawValue:)` reads it), and it is listed of itself when its first stack enters.
    package static var allCases: [Family] { listed }

    private static let every: [Family] = [.zImage, .anima, .krea2, .mossImage, .qwenImage21, .ideogram46, .flux2Klein4B, .flux2Klein9B, .h3Image, .h3]
    private static let listed = every.filter { !$0.models.isEmpty }

    /// **The traits of its first model, drawn from its manifest alone** (`FamilyTraits.init(drawn:)`), read once: what every
    /// model of the family has alike is read here; what is a model's own, by its card (`ModelCard.traits`).
    package var traits: FamilyTraits { drawn[0] }

    /// Those of each of its models, in the manifest's order.
    var drawn: [FamilyTraits] { Self.drawn[self]! }

    private static let drawn: [Family: [FamilyTraits]] = Dictionary(uniqueKeysWithValues: every.map { f in
        let manifest = ModelManifest.shipped(f.rawValue)
        return (f, manifest.models.indices.map { FamilyTraits(drawn: f, manifest.reading($0)) })
    })

    /// **The models published of it that have a stack to install**, the first the family's own.
    package var models: [ModelCard] { drawn.filter { !$0.stacks.isEmpty }.map(\.card) }

    /// **The family of the model `id`**: a published one's, or an imported one's (`<family>/<name>`).
    package init?(model id: String) {
        guard let family = Self.every.first(where: { f in f.drawn.contains { $0.card.id == id } })
                ?? id.firstIndex(of: "/").flatMap({ Family(rawValue: String(id[..<$0])) }) else { return nil }
        self = family
    }

    package var name: String { traits.name }

    /// The product's default: the family a request that names none goes to, the first declared.
    package static var `default`: Family { allCases[0] }
}

extension ModelCard {
    /// **What the app reads of the model**: its own traits; an imported one's, those of its family's first model.
    package var traits: FamilyTraits { family.drawn.first { $0.card.id == id } ?? family.traits }

    /// The stacks published of it, the float one first.
    package var stacks: [Stack] { Stack.allCases.filter { traits.stacks[$0] != nil } }
}

/// **A writer installed alone**: its model's name, and the tokenizers it reads beside its text encoder — files of the
/// family's own, downloaded once whoever asks for them first.
package struct WriterAlone: Sendable {
    package let name: String
    package let tokenizers: [PublishedFile]
    package init(name: String, tokenizers: [PublishedFile]) { (self.name, self.tokenizers) = (name, tokenizers) }
}

/// Why a model is in beta (`FamilyTraits.beta`), said on hover of its badge. From its port until it is judged against its reference, no
/// longer: a badge most models wear warns of nothing.
package enum Beta: Sendable {
    /// The port is new to the app and still being settled: its renders and its times may change.
    case newPort
}

/// What the app reads of a family's model: its manifest's data (`ModelManifest`), and what is still code.
package struct FamilyTraits: Sendable {
    /// The family's manifest, read for the model: its name, its components' files, what the interface offers of it.
    package let manifest: ModelManifest
    package var name: String { manifest.name }
    /// The weights published of each component, one entry a format, and the files read whatever the formats: pinned, what an
    /// installation downloads (`Installer`). Read once, off the manifest.
    package let weights: [Component: [ComponentWeights]]
    package let common: [PublishedFile]
    /// The file of each component in each stack, by its place.
    package let stacks: [Stack: [Component: String]]
    /// The published model's sheet.
    package let card: ModelCard
    /// What the interface says of the model, its manifest's.
    package var presentation: FamilyPresentation { FamilyPresentation(manifest.presentation, blurb: manifest.model.blurb) }
    /// **The family's writer installed without its image model** (`Installer.installWriter`), when its text encoder writes.
    package var writerAlone: WriterAlone? = nil
    /// The version of the model's page on Civitai that its published DiT is a file of, written in an image's
    /// `parameters` (`Infotext`).
    package var civitaiModelVersion: Int? { manifest.model.civitai }
    /// The multiple each side must be, when coarser than the app's 16 px.
    package var sideMultiple: Int? { manifest.interface.sideMultiple }
    /// The longest side the model renders, when shorter than the app's.
    package var maximumSide: Int? { manifest.interface.maximumSide }
    /// The smallest area the model renders, in pixels, when its reference has one: below it the reference renders on a
    /// larger canvas and reduces the picture, which the app does not do — the size is refused, never offered.
    package var minimumArea: Int? { manifest.interface.minimumArea }
    /// The largest area the model's recipe draws, in pixels, before its sides are rounded to `sideMultiple`
    /// (`Format.check`): past it, the model is out of what it was trained on.
    package var maximumArea: Int? { manifest.interface.maximumArea }
    /// The farthest proportions the recipe draws, `n` for 1:n to n:1.
    package var maximumRatio: Int? { manifest.interface.maximumRatio }
    /// The strength of a subtle variation (`Variation.Amount`), when the family's schedule asks for less than 0.1.
    package var subtleVariation: Double { manifest.interface.subtleVariation ?? 0.1 }
    /// **Why the model is said « Beta » beside its name**, if it is: `nil`, it is not.
    package var beta: Beta? { manifest.betaReason }
    /// The license in full, when it asks whoever makes the model available for a copy of itself: shown whole where
    /// it is accepted, and part of what a borrower's Mac agrees to (`LicenseDigest`). Its manifest's notice, its text the
    /// resource beside it.
    package var agreement: Agreement? { manifest.agreement.map { Agreement(notice: $0.notice, text: $0.text) } }
    /// **Its images may be used commercially, though the model may not be** — a license that says yes to its outputs and no
    /// to the model (`License.commercial` says the model's). An imported model of the family inherits it.
    package var commercialImages: Bool { manifest.interface.commercialImages ?? false }
    /// The strength a starting image comes with (`StartImage.defaultStrength`).
    package var startStrength: Double { manifest.interface.startStrength ?? 0.65 }
    /// Its sampler walks every solver (`DenoisingModule.solvers`), not Euler alone.
    package var everySolver: Bool { manifest.interface.everySolver ?? false }
    /// **The bases a LoRA's file names for the family** (`LoRAFile.base`, its normal form: lowercase letters and digits),
    /// where another DiT has the same modules: a file is the family's only if it names one of them. Empty: the file's word
    /// is not read, its tensors decide alone.
    package var loraBases: [String] { manifest.interface.loraBases ?? [] }
    /// How the name of the base's own file begins, for a LoRA that names that file (`LoRAFile.baseFile`, the same form).
    package var loraBaseFiles: [String] { manifest.interface.loraBaseFiles ?? [] }
    /// **The publisher's undistilled models of the family's architecture**, each file byte for byte: the same names
    /// and shapes as the model the family renders, and an image ruined by its few steps without guidance — refused
    /// at the import (`ModelImport.refuseBase`). Nothing in a header tells them apart; only the bytes do.
    package var baseCheckpoints: [BaseCheckpoint] { manifest.baseCheckpoints }
    /// **A prompt too short for the model**: a prompt's tokens by its text's tokenizer, the count under which the model
    /// wants a detailed description written out, and the fewest its text encoder is ever handed — a shorter prompt is
    /// refused (`EngineError.promptTooShort`); its manifest's (`ModelManifest.ShortPrompt`). `nil`: any prompt is read.
    package var shortPrompt: ShortPrompt? = nil
    package struct ShortPrompt: Sendable {
        package let below: Int
        package let floor: Int
        package let tokens: @Sendable (_ prompt: String, _ model: Model) throws -> Int
        package init(below: Int, floor: Int, tokens: @escaping @Sendable (_ prompt: String, _ model: Model) throws -> Int) {
            (self.below, self.floor, self.tokens) = (below, floor, tokens)
        }
        /// **`prompt` brought to the floor**, for a preparation: no render hands the text encoder fewer tokens, so the
        /// functions of a shorter text would never serve. Its words do not matter, only its length.
        package func atFloor(_ prompt: String, count: (String) throws -> Int) rethrows -> String {
            let missing = floor - (try count(prompt))
            guard missing > 0 else { return prompt }
            return prompt + String(repeating: " a", count: missing)
        }
    }
    /// **Its render is a video with its sound, not a picture** (`Engine.Render.movie`): its canvas is its publisher's, no
    /// size of the pictures' table offered (`SizeScales.offers`), and the help's pages on pictures do not name it.
    package var video: Bool { manifest.interface.video != nil }
    /// The lengths its videos come in, the shortest first; none for a picture's.
    package var videoLengths: [VideoLength] { manifest.interface.video?.lengths ?? [] }
    /// **The writer's instruction for a video of `length`** (`nil`: the shortest): where it says the shortest's end, as the
    /// bound of a shot's time, it says that length's. The user's own instruction follows too, if it kept those words.
    package func instruction(_ text: String, for length: VideoLength?) -> String {
        func end(_ l: VideoLength) -> String { String(format: "00:%02d.000", l.seconds) }
        guard let length, let shortest = videoLengths.first else { return text }
        return text.replacingOccurrences(of: end(shortest), with: end(length))
    }
    /// **A workaround the family offers for a defect of its published model**, a render of its own that the app proposes
    /// beside « Generate » and never runs unasked (`Request.workaround`): what the interface says of it, its manifest's.
    /// `nil`: none.
    package var workaround: Workaround? { manifest.workaround.map(Workaround.init) }
    /// **Whether a render of `request` runs the family's workaround**: asked, declared, and no picture brought.
    package func runsWorkaround(_ request: Request) -> Bool { request.workaround && workaround != nil && request.references.isEmpty }
    package struct Workaround: Sendable {
        /// The SF Symbol of its zone beside « Generate ».
        package let symbol: String
        /// Its name, short: the zone's on hover and for VoiceOver, the Render menu's.
        package let label: LocalizedStringResource
        /// That it is a workaround, what it buys and what it costs.
        package let note: LocalizedStringResource
        /// The defect, and that the render leaves the publisher's recipe.
        package let help: LocalizedStringResource
        init(_ w: ModelManifest.Workaround) {
            (symbol, label, note, help) = (w.symbol, .said(w.label), .said(w.note), .said(w.help))
        }
    }
    /// The model over one file a component, `places` in `store/` or absolute: those the library reads, an imported DiT among
    /// them, or those of the stack a check judges.
    package let model: @Sendable (_ library: Library, _ card: ModelCard, _ places: [Component: String]) throws -> Model
    /// **What it refuses of a request before the queue** (`RenderLoop.admission`, `Admission.outline`): its render's own
    /// rules on the text and the pictures, on their sides alone.
    package let admit: @Sendable (_ outline: RequestOutline, _ model: Model) throws -> Void
    /// **Its render of a call's cells** (`RenderLoop.render`), each cell's admission beside it, in their order.
    package let render: @Sendable (_ request: Request, _ admitted: [Admission], _ cells: [Request.Cell], _ model: Model,
                                   _ cancellation: Cancellation?, _ emit: @escaping @Sendable (Engine.Event) -> Void) async throws -> Void
    /// **What its render of a request would specialize** (`RenderLoop.preparation`), compiled before the render comes.
    package let prepare: @Sendable (_ request: Request, _ admitted: Admission, _ model: Model) throws -> [Preparation]

    /// **Every module a LoRA may adapt in the family's DiT**, by each name a trainer gives it (its published file's, less
    /// `.weight`, and its traced module's), with the product's shape and where it lands: every product its DiT's graphs read
    /// (`ModelManifest.Denoiser.graphs`, `NeutralGraph.lowRankModules`), what the DiT drawn from them adapts. Empty: the
    /// family applies none.
    package func loraModules() throws -> [String: LoRAStack.Shape] {
        guard let dit = manifest.dit else { return [:] }
        var all: [String: LoRAStack.Shape] = [:]
        let weights = try Self.tensors(dit.graphs)
        for graph in dit.graphs {
            for (name, m) in try PublishedGraph.named(graph).lowRankModules() {
                all[name] = LoRAStack.Shape(out: m.out, inn: m.inn, product: m.product, row: m.row, bias: weights[(m.product ?? name) + ".bias"] == [m.out])
            }
        }
        return all
    }

    /// **Every tensor the family's DiT reads**, by the name its published file gives it, with its shape there: what a
    /// model brought by the user is recognized against (`ModelImport`), its DiT's graphs' (`NeutralGraph.publishedWeights`).
    /// Empty where its DiT is not drawn from its graph, or where no model brought is the family's (`Denoiser.imported`).
    package func ditTensors() throws -> [String: [Int]] {
        guard let dit = manifest.dit, dit.imported ?? true else { return [:] }
        return try Self.tensors(dit.graphs)
    }

    /// **Every tensor the family reads in the file of `component`**, likewise: its text encoder's by its text's graphs, with
    /// pictures and without, its vision tower's and its writer's; its VAE's by its decoder's and its encoder's.
    package func tensors(_ component: Component) throws -> [String: [Int]] {
        component == .dit ? try ditTensors() : try Self.tensors(graphs(component))
    }

    /// **Those of its vision tower**, in its text encoder's file; none where its text reads no picture.
    package func towerTensors() throws -> [String: [Int]] { try Self.tensors([manifest.text?.vision?.graph].compactMap(\.self)) }

    /// The other names each of them may have in a file (`PublishedGraph.moduleNames`), by the published one.
    package func otherNames(_ component: Component) throws -> [String: [String]] {
        try graphs(component).reduce(into: [:]) { all, graph in
            for (other, name) in try PublishedGraph.moduleNames(graph) { all[name, default: []].append(other) }
        }
    }

    /// The parts a file may keep each fused one of them in (`NeutralGraph.partNames`): a DiT's alone is opened so.
    package func partNames(_ component: Component) throws -> [String: [String]] {
        guard component == .dit else { return [:] }
        return try graphs(component).reduce(into: [:]) { all, graph in all.merge(try PublishedGraph.partNames(graph)) { a, _ in a } }
    }

    /// The graphs that read the file of `component`.
    private func graphs(_ component: Component) -> [String] {
        switch component {
        case .dit: return manifest.dit?.graphs ?? []
        case .text:
            guard let text = manifest.text else { return [] }
            let own = text.graphs.filter { $0.file == "text" }.flatMap { [$0.graph, $0.pictured].compactMap(\.self) }
            let writer = manifest.writer.language.map { [$0.prefill, $0.pictured, $0.decode] } ?? []
            return own + [text.vision?.graph].compactMap(\.self) + writer
        case .vae: return [manifest.vae?.decoder, manifest.vae?.encoder].compactMap(\.self)
        }
    }

    private static func tensors(_ graphs: [String]) throws -> [String: [Int]] {
        try graphs.reduce(into: [:]) { all, graph in all.merge(try PublishedGraph.named(graph).publishedWeights()) { a, _ in a } }
    }
}

/// **What the interface says of a model**, its manifest's (`ModelManifest.Presentation`): English sentences, the keys of
/// the app's catalog (`tools/translations.sh` reads them from the manifests). A sentence is looked up in the main bundle:
/// the app's translations; a tool without them prints the English.
package struct FamilyPresentation: Sendable {
    /// The SF Symbol of the family's card.
    package let symbol: String
    /// What the model does, in one sentence — said, not sold.
    package let blurb: LocalizedStringResource
    /// What a stack changes, where the general sentence is not true of this family.
    package let summaries: [Stack: LocalizedStringResource]
    /// Whose bytes a stack is, in which format — for whoever wants to know.
    package let details: [Stack: LocalizedStringResource]
    /// What its license adds where it is accepted: a parent license, a duty it puts on whoever deploys the model.
    package let licenseNotes: [LocalizedStringResource]
    /// Where a stack's files come from, when it is not simply from the publisher or, for the int8 one, from third parties.
    package let sources: [Stack: LocalizedStringResource]
    /// The license's name as the interface says it, when its text (`License.text`, English, for the JSON) does not stay the
    /// same in every language.
    package let licenseName: LocalizedStringResource?

    init(_ p: ModelManifest.Presentation, blurb said: String) {
        func byStack(_ d: [String: String]?) -> [Stack: LocalizedStringResource] {
            Dictionary(uniqueKeysWithValues: (d ?? [:]).map { key, sentence in
                guard let v = Stack(rawValue: key) else { fatalError("a manifest's presentation names no stack \(key)") }
                return (v, .said(sentence))
            })
        }
        symbol = p.symbol
        blurb = .said(said)
        summaries = byStack(p.summaries)
        details = byStack(p.details)
        licenseNotes = (p.licenseNotes ?? []).map { .said($0) }
        sources = byStack(p.sources)
        licenseName = p.licenseName.map { .said($0) }
    }
}

extension LocalizedStringResource {
    /// A manifest's English sentence, the key of the app's catalog, looked up in the main bundle.
    static func said(_ sentence: String) -> LocalizedStringResource {
        LocalizedStringResource(String.LocalizationValue(sentence), bundle: .main)
    }
}

/// A license quoted whole: its attribution notice, word for word, and its text.
package struct Agreement: Sendable, Equatable {
    package let notice: String
    package let text: String
    package init(notice: String, text: String) { self.notice = notice; self.text = text }
}
