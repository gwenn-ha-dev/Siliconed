// **What the line sets**, one group of rows per word (`LineWord`): the same rows in the word's bubble and in the panel of
// every setting (`SettingsPanel`), so that a setting has one drawing wherever it is reached. The model's word alone opens a menu
// (`ModelMenu`): its files and its license are in the panel.

import AppKit
import SiliconedKit
import SwiftUI

/// **The rows of one word.**
struct SettingRows: View {
    @Bindable var app: AppState
    let word: LineWord
    @State private var customSize = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            switch word {
            case .model: model
            case .loras: loras
            case .steps: steps
            case .size: size
            case .seed: seed
            }
        }
    }

    // ── the model and its files ──

    @ViewBuilder private var model: some View {
        Field(title: "Model") {
            Picker("Model", selection: $app.identifier) {
                // Only what renders; the line's own model stays named when it is not there.
                ForEach(app.visibleCards.filter { app.readySet.contains($0.id) || $0.id == app.identifier }) { card in
                    if app.readySet.contains(card.id) {
                        Text(card.name).tag(card.id)
                    } else {
                        Text("\(card.name) (not installed)").tag(card.id)
                    }
                }
            }
            .labelsHidden().buttonSizing(.flexible)
            .help("The denoiser: the publisher’s model, or a fine-tune you imported")
            Button("Models…") { LineModel.shared.close(); app.managementOpen = true }
                .buttonStyle(.chartLink)
                .help("Install, import, remove — and what each takes on disk (⇧⌘M)")
                .fixedSize()
        }
        if let card = app.card {
            if app.missing != nil {
                HStack {
                    Text("Not installed").font(.callout).foregroundStyle(Palette.secondary)
                    Spacer()
                    Button("Install…") { LineModel.shared.close(); app.installSelectedModel() }
                        .controlSize(.small)
                        .unavailable(app.managementRefusal)
                }
                .padding(.trailing, BracketMark.gutter)
            } else {
                // A line per component the library holds several files of; otherwise how the denoiser is stored, a tag.
                ForEach(Self.components.filter { WeightsMenu.offered(app, $0.0) }, id: \.0) { component, title in
                    Field(title: title, app: app, bracket: component == .dit ? .weights : nil) { WeightsMenu(app: app, component: component, title: title) }
                }
                HStack(spacing: 5) {
                    if !WeightsMenu.offered(app, .dit) { WeightsTag(format: app.weightFormats?.dit) }
                    Tag(text: Text(verbatim: card.licenseName),
                        symbol: card.license.commercial ? "checkmark.seal" : "info.circle")
                        .help(card.license.commercial ? String(localized: "Commercial use allowed")
                              : card.imagesCommercial ? String(localized: "Non-commercial model: personal and research use only. Its images may be used commercially.")
                              : String(localized: "Non-commercial: personal and research use only"))
                }
            }
        }
    }

    private static let components: [(Component, LocalizedStringKey)] = [(.dit, "DiT"), (.text, "Text encoder"), (.vae, "VAE decoder")]

    // ── the LoRAs ──

    @ViewBuilder private var loras: some View {
        let header = HStack(spacing: 8) {
            Text("LoRA").foregroundStyle(Palette.secondary)
            Spacer(minLength: 4)
            Button("Import…") { app.chooseToImport() }
                .controlSize(.small)
                .help("A .safetensors file, as published on Civitai")
                .unavailable(app.importRefusal)
        }
        .font(.callout)
        // The title's ±: « Compare LoRAs », one of them per image beside the image without — where this model has some.
        if app.applies(.comparedLoRAs) {
            header.bracketable(app, .comparedLoRAs, menu: false)
        } else {
            header.padding(.trailing, BracketMark.gutter)
        }
        let turbo = app.missing == nil ? app.card.flatMap(app.turboToOffer) : nil
        if app.compatibleLoras.isEmpty, app.loras.isEmpty, turbo == nil {
            Text("No LoRA for this model").font(.caption).foregroundStyle(Palette.secondary)
        }
        LoRAList(app: app).id(app.identifier)
        if let turbo, let card = app.card { TurboOffer(app: app, model: card, turbo: turbo) }
    }

    // ── how it computes: steps, guidance, solver ──

    @ViewBuilder private var steps: some View {
        // **The steps**: the count the model is distilled for, or its publisher's full one (MOSS-Image's 50, H3's 49), and the way
        // back to it once off it; under a distilled LoRA whose name states its count, that one (`recipeSteps`). More is longer. A count the model has no
        // schedule for greys Generate with the counts it has (`blocker`).
        let recipe = app.recipeSteps, distilled = app.stated(by: app.loras) != nil
        Field(title: "Steps") {
            // Typed or stepped: from 49 to 4 is not forty-five clicks. A number out of range comes back within it.
            let typed = Binding(get: { app.steps }, set: { app.steps = min(max($0, 1), Request.maximumSteps) })
            TextField("Steps", value: typed, format: .number.grouping(.never))
                .labelsHidden().monospacedDigit().multilineTextAlignment(.trailing).frame(width: 52)
            Stepper("Steps", value: typed, in: 1...Request.maximumSteps).labelsHidden()
        } accessory: {
            if app.steps != recipe { backToRecipe(recipe) }
        }
        .help(distilled ? String(localized: "\(recipe) steps: the count this LoRA is distilled for, read in its file’s name")
              : String(localized: "\(recipe) steps: this model’s own count. Fewer for a LoRA distilled to fewer steps"))
        // **The guidance**, on a model that guides (MOSS-Image at 3): from 1, which combines nothing — one evaluation a step
        // instead of two, the recipe of a LoRA distilled without guidance (MOSS-Image's DMD) —, by halves.
        if let own = app.recipeGuidance, let modelsOwn = app.defaultGuidance, let guidance = app.guidance {
            let ownText = modelsOwn.formatted()
            Field(title: "Guidance", app: app, bracket: .guidance) {
                if guidance != own { backToOwnGuidance(own) }
                Stepper(value: Binding(get: { guidance }, set: { app.guidance = $0 }), in: AddOrder.guidances, step: 0.5) {
                    Text(verbatim: guidance.formatted()).monospacedDigit()
                }
                .fixedSize()
            }
            .help(String(localized: "A guidance of \(ownText): this model’s own. 1 renders without guidance, twice as fast, for a LoRA distilled without it"))
        }
        // How a step moves to the next. Euler is the distillation's own.
        if app.offeredSolvers.count > 1 {
            Field(title: "Solver", app: app, bracket: .solver) {
                Picker("Solver", selection: $app.solver) {
                    ForEach(app.offeredSolvers, id: \.self) { Text(verbatim: $0.choice).tag($0) }
                }
                .labelsHidden().fixedSize()
            }
            .help("How each step moves to the next, with the same steps: Euler is the one this model was distilled for")
        }
        Toggle("Preview every step", isOn: $app.previews)
            .font(.callout).tint(Palette.control)
            .help("Shows the image taking shape on the canvas after each step. It does not change the image.")
    }

    // ── the size ──

    @ViewBuilder private var size: some View {
        // The size is chosen unless an image is edited: references or cited subjects alone take the menu's (`framingImage`).
        if !app.edits, app.sizeScalesBeta {
            scales
        } else if !app.edits {
            Field(title: "Size") {
                Picker("Orientation", selection: $app.orientation) {
                    ForEach([RecommendedFormat.Orientation.square, .portrait, .landscape], id: \.self) { o in
                        Image(systemName: o.symbol).help(o.label).accessibilityLabel(Text(verbatim: o.label)).tag(o)
                    }
                }
                .pickerStyle(.segmented).labelsHidden().fixedSize().tint(Palette.control)
                Picker("Size", selection: $app.format) {
                    ForEach(app.pickerFormats, id: \.self) { f in
                        Text(verbatim: Figures.size(f.width, f.height)).tag(f)
                    }
                }
                .labelsHidden()
            } accessory: {
                sizePencil
            }
        } else {
            let f = app.outputFormat
            Field(title: "Size") {
                Text(verbatim: Figures.size(f.width, f.height)).monospacedDigit()
            } accessory: {
                Image(systemName: "lock.fill").imageScale(.small).foregroundStyle(Palette.secondary)
            }
            .help(app.editingSurface > 1024 * 1024
                  ? String(localized: "An edit keeps the framing of image 1: at its proportions, at the model’s smallest area, \(Figures.megapixels(app.editingSurface)) MP at most")
                  : String(localized: "An edit keeps the framing of image 1: about 1 megapixel at its proportions, each side at least 512, 1024² at most"))
        }
        // Beside the size, as what the film is; what it costs is said by the button once it is chosen (`price`).
        // The lengths as this body read them: SwiftUI reads the binding once more after the line went to a model of pictures,
        // which has none, before it takes the menu away.
        let lengths = app.videoLengths
        if lengths.count > 1, let shortest = lengths.first {
            Field(title: "Length") {
                Picker("Length", selection: Binding(get: { app.effectiveVideoLength ?? shortest },
                                                    set: { app.videoLength = $0 == shortest ? nil : $0 })) {
                    ForEach(lengths, id: \.self) { Text(verbatim: Figures.duration(Double($0.seconds))).tag($0) }
                }
                .labelsHidden().fixedSize()
            }
            .help("The film is computed whole: a longer one takes much longer, and more memory")
        }
        // A video's codec, with what the film is and not how it is computed; chosen before the render: its frames go into it as they are decoded.
        if app.makesVideo {
            Field(title: "Video") {
                Picker("Video", selection: $app.videoFormat) {
                    ForEach(Movie.Format.allCases, id: \.self) { Text(verbatim: $0.label).tag($0) }
                }
                .labelsHidden().fixedSize()
            }
            .help("HEVC is the smallest file; H.264 plays everywhere; ProRes 422 HQ, for editing, is 6 to 30 times larger")
        }
    }

    // ── Size in two scales (Beta): a proportion, then a resolution; the table is `SizeScales` ──

    /// The two menus and the pixels they give. The shown choice is read from the form's size, so a size typed by hand, or
    /// restored with an image, shows « Custom » instead of a proportion it is not, and no resolution. Each menu offers only what the chosen
    /// model renders (`AppState.offers`): Anima's 2K is the square alone, MiniMax-H3-Image has no 1K.
    @ViewBuilder private var scales: some View {
        let current = app.sizeCell
        // A size off the table: the first resolution the model offers the square at (MiniMax-H3-Image has no 1K).
        let resolution = current?.resolution
            ?? SizeResolution.allCases.first { app.offers(SizeScales.cell(SizeRatio(1, 1), $0)!) } ?? .oneK
        let ratio = current?.ratio ?? SizeRatio(1, 1)
        Field(title: "Size") {
            Picker("Proportion", selection: Binding<SizeRatio?>(
                get: { current?.ratio },
                set: { if let r = $0 { app.selectScale(r, resolution) } })) {
                if current == nil { Text("Custom").tag(SizeRatio?.none) }
                ForEach(Array([[SizeRatio(1, 1)], SizeScales.portraits, SizeScales.landscapes].enumerated()), id: \.offset) { group in
                    if group.offset > 0 { Divider() }
                    ForEach(group.element.filter { app.offers(SizeScales.cell($0, resolution)!) }, id: \.self) { r in
                        Text(verbatim: ratioTitle(SizeScales.cell(r, resolution)!)).tag(Optional(r))
                    }
                }
            }
            .labelsHidden().fixedSize()
            .help(approximateHelp(current))
            // Off the table the resolution has no menu: « Custom » once, in the proportion's (issue 21); a proportion chosen
            // brings the size back into the table at the first resolution the model offers, and the menu with it.
            if let current {
                Picker("Resolution", selection: Binding<SizeResolution>(
                    get: { current.resolution },
                    set: { app.selectScale(ratio, $0) })) {
                    ForEach(SizeResolution.allCases.filter { app.offers(SizeScales.cell(ratio, $0)!) }, id: \.self) { q in
                        Text(verbatim: q.rawValue).tag(q)
                    }
                }
                .labelsHidden().fixedSize()
                .help("1K is about 1 megapixel, 2K about 4, 4K about 16")
            }
            Text(verbatim: Figures.size(app.format.width, app.format.height)).monospacedDigit().foregroundStyle(Palette.secondary)
        } accessory: {
            sizePencil
        }
    }

    /// The pencil of a size typed by hand, in the marks' column.
    private var sizePencil: some View {
        Button { if !BubbleClick.closed("size by hand") { customSize.toggle() } } label: { Image(systemName: "pencil") }
            .buttonStyle(.borderless)
            .help("Type a size (width × height)")
            .accessibilityLabel(Text("Type a size (width × height)"))
            .popover(isPresented: Binding(get: { customSize }, set: { if !$0, customSize { customSize = false; BubbleClick.dismissed("size by hand") } }),
                     arrowEdge: .trailing) { CustomSize(app: app).bubbleGround() }
    }

    /// « 3:4 », or « ≈ 9:16 » where the pixels at this resolution are not quite that proportion.
    private func ratioTitle(_ cell: SizeCell) -> String {
        cell.isApproximate ? "≈ \(cell.ratio)" : cell.ratio.description
    }

    /// The footnote of an approximate proportion, as a tooltip.
    private func approximateHelp(_ cell: SizeCell?) -> Text {
        guard let cell, cell.isApproximate else { return Text("The proportion of the size; the resolution is next to it") }
        let pixels = Figures.size(cell.width, cell.height)
        let really = cell.actualRatio.description, asked = cell.ratio.description
        let off = cell.deviation.formatted(.percent.precision(.fractionLength(1)))
        return Text("\(pixels) is really \(really), \(off) off \(asked): an exact \(asked) in multiples of 32 has no size near this resolution.")
    }

    // ── the seed ──

    private var seed: some View { SeedRows(app: app) }

    /// The ✕ that brings the steps back to the model's own count, in the marks' column: there or not, the count stays put.
    private func backToRecipe(_ recipe: Int) -> some View {
        Button { app.steps = recipe } label: { Image(systemName: "xmark.circle.fill") }
            .buttonStyle(.borderless).foregroundStyle(Palette.secondary)
            .help(String(localized: "Back to \(recipe) steps, the recipe’s count"))
            .accessibilityLabel(Text("Back to \(recipe) steps, the recipe’s count"))
    }

    /// The ✕ that brings the guidance back to the model's own, as `backToRecipe` the steps.
    private func backToOwnGuidance(_ own: Double) -> some View {
        let ownText = own.formatted()
        return Button { app.guidance = own } label: { Image(systemName: "xmark.circle.fill") }
            .buttonStyle(.borderless).foregroundStyle(Palette.secondary)
            .help(String(localized: "Back to \(ownText), the recipe’s guidance"))
            .accessibilityLabel(Text("Back to \(ownText), the recipe’s guidance"))
    }
}

// MARK: - The seed

/// **The seed**: left to chance, chosen — a number one can type, this image's to begin with —, or several compared, by its ± (`SeedChoice`).
/// A variation is not here: it is an image's, in its Retouch menu.
struct SeedRows: View {
    @Bindable var app: AppState
    /// Ten digits, the most a seed drawn has (`Request.drawnSeed`).
    private static let fieldWidth: CGFloat = 100

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Seed").font(.caption).foregroundStyle(Palette.secondary).padding(.bottom, 4)
            row(.random)
            row(.same)
            several
            Text(note).font(.caption).foregroundStyle(Palette.secondary).fixedSize(horizontal: false, vertical: true).padding(.top, 6)
        }
    }

    private var bracketed: Bool { app.varies(.seed) }

    /// The seeds compared, under the series' ±, the whole row opening its bubble.
    private var several: some View {
        Button { app.toggleBracket(.seed) } label: {
            HStack(spacing: 8) {
                Image(systemName: "checkmark").fontWeight(.semibold).opacity(bracketed ? 1 : 0).accessibilityHidden(true)
                Text("Several Seeds, Compared")
                Spacer(minLength: 8)
            }
            .frame(minHeight: 26).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(bracketed ? .isSelected : [])
        .bracketable(app, .seed)
        .font(.callout)
    }

    private func row(_ choice: SeedChoice) -> some View {
        let on = app.seedChoice == choice && !bracketed
        return HStack(spacing: 8) {
            Button { app.choose(choice) } label: {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark").fontWeight(.semibold).opacity(on ? 1 : 0).accessibilityHidden(true)
                    Text(choice.title)
                    Spacer(minLength: 8)
                    if !(choice == .same && on) { Text(verbatim: detail(choice)).foregroundStyle(Palette.secondary).monospacedDigit() }
                }
                .frame(minHeight: 26).contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityAddTraits(on ? .isSelected : [])
            if choice == .same, on {
                TextField("Seed", value: $app.seed, format: .number.grouping(.never))
                    .labelsHidden().multilineTextAlignment(.trailing).monospacedDigit().frame(width: Self.fieldWidth)
            }
        }
        .font(.callout)
    }

    private func detail(_ choice: SeedChoice) -> String {
        switch choice {
        case .random: String(localized: "new seed")
        case .same: app.seedShown ? String(app.seed) : String(localized: "type a number")
        }
    }

    private var note: String {
        if bracketed { return String(localized: "One image of each seed, side by side over the yellow line.") }
        guard app.seedChoice == .same else { return String(localized: "The same seed and the same recipe give the same image again: useful to change a single setting.") }
        if app.batch > 1 {
            return String(localized: "Seeds \(String(app.seed)) to \(String(app.seed &+ UInt64(app.batch - 1))), one image each.")
        }
        // The seed of a variation is its origin's: the number alone would not say it.
        if !app.variations.isEmpty { return String(localized: "This image is a variation: the same one is made again. Another number leaves the variation out.") }
        return String(localized: "The same seed and the same recipe give the same image again: useful to change a single setting.")
    }
}

extension SeedChoice {
    /// The choice, in the bubble and in the line.
    var title: LocalizedStringResource {
        switch self {
        case .random: "At Random"
        case .same: "A Chosen Seed"
        }
    }
}
