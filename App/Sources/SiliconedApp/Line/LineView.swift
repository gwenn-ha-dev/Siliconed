// **The line: where the next image is prepared**, one object over the image, wherever the window stands:
//
//     ┌──────────────────────────────────────────────────────────────┐
//     │ (what went wrong, an installation, the renders of others)    │
//     │ (New image, after this one, which won’t change   its recipe) │
//     │ (the source images, once there are some: `LabImages`)        │
//     │ ＋  a lighthouse on a cliff…                  ⓧ ±  [Rewrite] │
//     │ Krea 2 · 2 LoRAs · 8 steps · 1248 × 832 · New seed  ☰  ≈ 24 s · 1 image [ Generate ] │
//     └──────────────────────────────────────────────────────────────┘
//
// - **A word says a setting and opens it** (`LineWord`): its bubble holds its rows (`SettingRows`), the model's is a menu of the models and
//   the presets (`ModelMenu`). « All Settings » shows them all in
//   a panel beside the image (`SettingsPanel`), where a word then lights its own.
// - **In the middle of an empty window, at the foot of an image**: with nothing to look at, writing is the only thing to do.
// - **It is the recipe of what the canvas shows** (`AppState+Recipe`): opening an image puts its own here; changing anything begins the one
//   new image, which says so over the text, with the way back.
// - **It never leaves an image looked at**: Space moves it aside with the rest, a crop takes its place. The gallery and a comparison have
//   none: no one recipe is looked at there.
// - **What stops the render is said here, whole** — except an empty text, which the placeholder says already.
// - **A model or a LoRA missing is said here**, and « Generate » says what is: « Install » for a model that can be.

import AppKit
import SiliconedKit
import SwiftUI

/// The settings the line says in words, each with its bubble.
typealias LineWord = GestureOrder.LineWord

/// **What of the line is open**: the panel of every setting, or one word's bubble. Never both: a setting is drawn once.
@MainActor @Observable
final class LineModel {
    static let shared = LineModel()

    /// Every setting shown in the panel (`SettingsPanel`).
    var detached = false { didSet { if detached { open = nil } } }
    private(set) var open: LineWord?
    /// The panel's group a word was just clicked for, lit a moment.
    var pointed: LineWord?

    /// A word clicked: its bubble, or its group in the panel when the panel is there.
    func choose(_ word: LineWord) {
        if detached { pointed = word } else { open = word }
    }
    /// The bubble closed; the panel stays, it hides nothing.
    func close() { open = nil }

    /// The ± of `key` opens its bubble beside its row: the row is drawn first — the DiT's files are in the panel alone. The text's and
    /// the start image's are in the line.
    func reveal(_ key: SeriesKey) {
        switch key {
        case .weights: detached = true; choose(.model)
        case .loraStrength, .comparedLoRAs: choose(.loras)
        case .solver, .guidance: choose(.steps)
        case .seed: choose(.seed)
        case .group, .startStrength, .seeds: break
        }
    }

    /// **The line has no place**: under a crop, whose own bar is at the foot — the line covered « Crop » and the frame's lower handles —,
    /// and at the first launch, where the models have the window until there is something to say.
    func isOut(_ app: AppState) -> Bool { app.cropping != nil || app.welcomes && !LineNotices.any(app) }

    /// The panel of every setting is the line's: it leaves with it.
    func showsPanel(_ app: AppState) -> Bool { detached && !app.componentsAway && !app.galleryOpen && !app.compares }

    /// The keyboard in its text.
    func write(_ app: AppState) {
        app.showLine()
        // The field exists once the line is drawn.
        DispatchQueue.main.async {
            guard let field = PromptTextView.current else { return }
            field.window?.makeFirstResponder(field)
        }
    }

    /// The line brought back in sight, the keyboard in its text when that is what is missing.
    func show(_ app: AppState) {
        app.bringLine()
        guard app.prompt.isEmpty, let field = PromptTextView.current else { return }
        field.window?.makeFirstResponder(field)
    }
}

struct LineView: View {
    @Bindable var app: AppState
    @Bindable var lab: LabModel
    @Bindable var line: LineModel
    /// A small window: the source images stand before the text (`LabTile.isSmall`).
    var small = false
    @State private var typing = false
    @State private var targeted = false
    /// Where each word stands in the line: its bubble opens over it from the line's top, over the image, not over the prompt.
    @State private var places: [LineWord: CGRect] = [:]
    /// The prompt is short for its model: the writer develops it first (`AppState.writesOut`).
    @State private var writesOut = false
    /// What the model of the line would download, once missing.
    @State private var toDownload: Int?

    private static let shape = RoundedRectangle(cornerRadius: Corner.glass, style: .continuous)
    private nonisolated static let space = "line"
    /// Its width, at most.
    static let width: CGFloat = 880
    /// The text's height, at most: beyond, the field scrolls and the image stays in sight.
    private static let textHeight: CGFloat = 150

    var body: some View {
        if app.welcomes {
            // Nothing to render with: the models have the window, an installation says here how far it is.
            VStack(alignment: .leading, spacing: 10) { LineNotices(app: app) }
                .padding(.horizontal, 18).padding(.vertical, 14)
                .frame(maxWidth: Self.width)
                .lineGlass(Self.shape)
        } else {
            whole
        }
    }

    @ViewBuilder private var whole: some View {
        // The series read once, for the reason and for the count: each reading builds its grid again.
        let series = app.seriesReading
        let blocker = app.blocker(reading: series)
        VStack(alignment: .leading, spacing: 10) {
            LineNotices(app: app)
            if app.lineState.saysNew || app.amended != nil || app.promptRewritten { newImage }
            if !small, holdsImages { LabImages(model: lab) }
            text
            if let failure = lab.failure {
                Text(failure).font(.caption).foregroundStyle(Palette.failure)
            }
            SeriesSummary(app: app)
            unused
            writtenOut
            fewSteps
            if let note = app.lineNote {
                Label(note, systemImage: "info.circle").font(.caption).foregroundStyle(Palette.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if app.installs {
                toInstall
            } else if let blocker, blocker != AppState.writeAPrompt, blocker != AppState.promptBeingWritten {
                Text(blocker).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 14) { words; Spacer(minLength: 8); ComputeOnMenu(app: app); price(series.renders); count(series.renders); launch(blocker, series.renders) }
                // The price in short before a second row: the line changed height as a render began.
                HStack(spacing: 14) { words; Spacer(minLength: 8); ComputeOnMenu(app: app); price(series.renders, short: true); count(series.renders); launch(blocker, series.renders) }
                // Then « All Settings… » in one word, then as its symbol.
                HStack(spacing: 14) { words(.word); Spacer(minLength: 8); ComputeOnMenu(app: app); price(series.renders, short: true); count(series.renders); launch(blocker, series.renders) }
                HStack(spacing: 14) { words(.symbol); Spacer(minLength: 8); ComputeOnMenu(app: app); price(series.renders, short: true); count(series.renders); launch(blocker, series.renders) }
                // Then the figure alone: a seed of ten digits still took a second row as a render began.
                HStack(spacing: 14) { words(.symbol); Spacer(minLength: 8); ComputeOnMenu(app: app); price(series.renders, short: true, figure: true); count(series.renders); launch(blocker, series.renders) }
                VStack(alignment: .leading, spacing: 8) {
                    words
                    HStack(spacing: 14) { ComputeOnMenu(app: app); price(series.renders); Spacer(minLength: 8); count(series.renders); launch(blocker, series.renders) }
                }
            }
        }
        .padding(.horizontal, 18).padding(.vertical, 14)
        .coordinateSpace(.named(Self.space))
        // On the line, not on the word: a setting changed may change the row's form (`ViewThatFits`), whose words are then others, and a
        // bubble leaves with the view it hangs from.
        .popover(item: Binding(get: { line.open }, set: { if $0 == nil, let word = line.open { line.close(); BubbleClick.dismissed(word) } }),
                 attachmentAnchor: .rect(.rect(CGRect(x: line.open.flatMap { places[$0]?.midX } ?? 0, y: 0, width: 1, height: 1))), arrowEdge: .top) { word in
            Group {
                if word == .model { ModelMenu(app: app).padding(6).frame(width: 330) }
                else { SettingRows(app: app, word: word).padding(16).frame(width: 380) }
            }
            .bubbleGround()
        }
        .frame(maxWidth: Self.width)
        .lineGlass(Self.shape)
        .overlay { LinkEdge(app: app, shape: Self.shape) }
        .overlay { if targeted { Self.shape.strokeBorder(Palette.live, lineWidth: 2) } }
        .dropDestination(for: DroppedImage.self) { items, _ in
            guard !items.isEmpty else { return false }
            for item in app.takingPresets(items) { lab.load(item) }
            return true
        } isTargeted: { targeted = $0 }
        .sheet(item: $lab.draft, onDismiss: { lab.sheetClosed() }) { draft in SubjectSheet(lab: lab, draft: draft) }
        // A render refused for its memory: said until what it asks for changes, not over the settings that answer it.
        .onChange(of: app.preparationKey) { if app.problem?.code == "insufficient_memory" { app.problem = nil } }
        // Counted in tokens, once the hand pauses.
        .task(id: app.writingKey) {
            guard (try? await Task.sleep(for: .milliseconds(400))) != nil else { return }
            let writes = await app.writesOut()
            if !Task.isCancelled { writesOut = writes }
        }
        .task(id: app.installs ? app.identifier : nil) {
            toDownload = app.installs ? app.modelToInstall.flatMap { app.installPlan($0, stack: $0.preselectedStack)?.toDownload } : nil
        }
        // A problem is said in the line: seen even with the components moved aside.
        .onChange(of: app.problem != nil) { _, said in if said { app.componentsAway = false } }
    }

    // MARK: The new image

    /// **What is written here is another image**: the one it was begun from stays as it is, one click away — and ⌘Z.
    private var newImage: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            // From an empty window, there is only the prompt to go back to.
            if app.lineState.saysNew || app.amended != nil {
                Text(app.amended == nil ? "New image" : "Waiting render").fontWeight(.semibold).foregroundStyle(Palette.live)
                if app.amended != nil { Text("changed where it waits, once updated").foregroundStyle(Palette.secondary) }
                else if app.lineState.begunFrom == app.lineState.place { Text(after).foregroundStyle(Palette.secondary) }
            }
            if app.promptRewritten {
                if app.lineState.saysNew { Text(verbatim: "·").foregroundStyle(Palette.secondary) }
                (app.rewritten?.describes == true ? Text("Prompt from the image") : Text("Prompt rewritten")).foregroundStyle(Palette.secondary).fixedSize()
            }
            Spacer(minLength: 8)
            if app.promptRewritten {
                Button("Back to Mine") { app.backToMine() }
                    .buttonStyle(.chartLink)
                    .help("The prompt as you wrote it (⌘Z does the same)")
            } else {
                Button("Back to Its Recipe") { app.backToRecipe() }
                    .buttonStyle(.chartLink)
                    .help("The line shows the recipe of what you are looking at again (⌘Z does the same)")
            }
        }
        .font(.callout).lineLimit(1)
    }

    private var after: LocalizedStringKey {
        switch app.lineState.place {
        case .render: "after the one being made, which won’t change"
        case .series: "after this series, which won’t change"
        default: "after this one, which won’t change"
        }
    }

    /// The model is missing and can be installed: what it takes, and what follows.
    private var toInstall: some View {
        let name = app.lineModelName
        let writes = !app.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        return VStack(alignment: .leading, spacing: 2) {
            Text(toDownload.map { String(localized: "\(name) isn’t installed: \(Figures.disk($0)) to download.") } ?? String(localized: "\(name) isn’t installed."))
                .font(.callout)
            if writes {
                Text("The image starts by itself once the model is there.").font(.caption).foregroundStyle(Palette.secondary)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    // MARK: The text

    private var holdsImages: Bool { !lab.pictures.isEmpty || !lab.subjects.all.isEmpty }

    private var text: some View {
        HStack(alignment: .top, spacing: 10) {
            Menu {
                Button("Open Images…") { lab.chooseImages() }
                Button("Name an Image…") { lab.chooseImageToName() }
            } label: {
                Image(systemName: "plus").font(.body.weight(.medium)).frame(width: 26, height: 26)
                    .background(Circle().fill(Palette.well)).contentShape(Circle())
            }
            .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden)
            .help("Open images — or drop them here, or add one from the gallery (Add to the Line)")
            .accessibilityLabel(Text("Add an Image"))
            if small, holdsImages { LabImages(model: lab, small: true) }
            ZStack(alignment: .topLeading) {
                PromptField(text: $lab.text, subjects: lab.subjects, focused: $typing, editable: app.rewriting == nil,
                            arriving: app.rewriting?.text, written: app.promptRewritten, before: app.promptBefore,
                            reading: reading, series: app, turn: app.lineTurns, maximumHeight: Self.textHeight)
                // The assistant writes in an empty line: its text comes where this one stands.
                if lab.text.isEmpty, app.rewriting?.text == nil {
                    (app.edits ? Text("Say what changes in the image.")
                        : app.readsImages ? Text("Type or paste a prompt. Write @ to cite a subject.") : Text("Type or paste a prompt."))
                        .font(Font(PromptStyle.font)).foregroundStyle(.tertiary)
                        .lineLimit(1).padding(.leading, 5).padding(.top, 3)
                        .allowsHitTesting(false)
                }
            }
            .padding(.top, 2)
            HStack(spacing: 6) {
                if !lab.text.isEmpty {
                    Button { lab.text = "" } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(.tertiary) }
                        .buttonStyle(.plain)
                        .help("Clear the prompt (⌘Z brings it back)")
                        .accessibilityLabel(Text("Clear Prompt"))
                }
                PromptBracketMark(app: app, refusal: app.rewriting == nil ? nil : AppState.promptBeingWritten)
            }
            .padding(.top, 5)
            if app.hasWriter { rewrite }
        }
    }

    /// **« Rewrite »**, only where a writer is installed (`AppState+Rewrite`); while it writes, the way to stop it.
    @ViewBuilder private var rewrite: some View {
        if app.rewriting != nil {
            Button { app.stopRewriting() } label: {
                HStack(spacing: 6) { ProgressView().controlSize(.mini); Text("Stop") }
            }
            .buttonStyle(WordStyle(on: true)).fixedSize()
            .help("Stop writing: your prompt stays as it is")
        } else {
            Button("Rewrite") {
                // The keyboard in the text: ⌘Z is then its own.
                if let field = PromptTextView.current {
                    field.window?.makeFirstResponder(field)
                    if field.hasMarkedText() { field.unmarkText() }
                }
                _ = try? app.rewritePrompt()
            }
            .buttonStyle(WordStyle(on: true)).fixedSize()
            .help("Develops the prompt in the style of \(app.lineModelName). ⌘Z brings yours back")
            .unavailable(app.rewriteRefusal?.problem.title)
        }
    }

    /// What the model reads of the text — the field greys the rest. Refused (too many images): no reference greyed. A start
    /// image counts only where the model holds it (a video's first frame, its `<Picture 1>`): img2img does not read it.
    private var reading: PromptReading {
        let rack = app
        let carried = (try? rack.carried.get()).map { carry in
            carry.images.filter { if case .plain(_, .start) = $0 { rack.holdsStart } else { true } }.count
        } ?? Int.max
        return PromptReading(reads: rack.readsImages, carried: carried, model: rack.card?.name ?? rack.identifier)
    }

    // MARK: The words

    /// How the button of the whole panel is said, as the row's room allows.
    private enum PanelName { case full, word, symbol }
    private var words: some View { words(.full) }

    private func words(_ panel: PanelName) -> some View {
        HStack(spacing: 4) {
            ForEach(LineWord.allCases, id: \.self) { word in
                Button { if line.open == word { line.close() } else if !BubbleClick.closed(word) { line.choose(word) } } label: {
                    Text(verbatim: said(word)).lineLimit(1)
                        .foregroundStyle(word == .seed && app.varies(.seed) ? AnyShapeStyle(Palette.bracketText) : AnyShapeStyle(.foreground))
                }
                .buttonStyle(WordStyle(on: line.open == word))
                .help(word.help)
                .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(Self.space)) } action: { places[word] = $0 }
            }
            Button { line.detached.toggle() } label: {
                switch panel {
                case .full: Text("All Settings…").lineLimit(1)
                case .word: Text("Settings…").lineLimit(1)
                case .symbol: Image(systemName: "slider.horizontal.3")
                }
            }
                .buttonStyle(WordStyle(on: line.detached))
                .help(line.detached ? "Hide Settings (⌥⌘R)" : "All Settings (⌥⌘R)")
                .accessibilityLabel(line.detached ? Text("Hide Settings") : Text("All Settings"))
        }
        .fixedSize()
    }

    /// A name given by hand or by a file, cut in its middle: the words stand on one line, whole names are in their bubble.
    private static func short(_ name: String) -> String { name.count > 30 ? name.prefix(18) + "…" + name.suffix(9) : name }

    /// The setting as it stands, in a word.
    private func said(_ word: LineWord) -> String {
        switch word {
        case .model: return Self.short(app.lineModelName)
        case .loras:
            let on = app.loras.filter(\.on)
            return switch on.count {
            case 0: String(localized: "No LoRA")
            case 1: Self.short(app.loraCard(on[0].path)?.name ?? "LoRA")
            default: String(localized: "\(on.count) LoRAs")
            }
        case .steps: return String(localized: "\(app.steps) steps")
        case .size:
            let f = app.outputFormat
            return Figures.size(f.width, f.height)
        // An image's own, even drawn; a new one's is still to draw, unless kept.
        case .seed:
            if let b = app.bracket(.seed) { return String(localized: "\(b.seeds.count) seeds") }
            switch app.seedChoice {
            case .random where !(app.lineState.untouched && app.seedShown): return String(localized: "New seed")
            case .random, .same: return String(localized: "Seed \(String(app.seed))")
            }
        }
    }

    // MARK: The price and the button

    /// What the click will cost, and Core AI's light while it compiles.
    @ViewBuilder private func price(_ renders: Int, short: Bool = false, figure: Bool = false) -> some View {
        let wait = app.preparationWait
        if app.compilingCoreAI { CoreAIMark(app: app, short: short).fixedSize() }
        if app.missing == nil, !app.compilingCoreAI || wait != nil && !short {
            Group {
                if let wait, !short {
                    // Chosen during a render: its compilation comes after, on top of the render's own time.
                    let after = wait == .image ? String(localized: "prepares after this image") : String(localized: "prepares after the queue")
                    Text(verbatim: (app.plannedCost(renders: renders).map { "≈ " + Figures.duration($0) + " · " } ?? "") + after).monospacedDigit()
                } else if let t = app.plannedCost(renders: renders) {
                    // Over a render, whose own time is said above: this one is the next's.
                    Text(app.inProgress && !figure ? String(localized: "next: ≈ \(Figures.duration(t))") : "≈ " + Figures.duration(t)).monospacedDigit()
                } else if short {
                    Image(systemName: "clock").accessibilityLabel(Text("time known after one render"))
                } else {
                    Label("time known after one render", systemImage: "clock")
                }
            }
            .font(.callout).foregroundStyle(Palette.secondary).fixedSize()
            .help("Learned on this Mac: the first render at this size, with this model, sets the estimate")
        }
    }

    /// **How many images the click makes**, and the choice of it: of the line's recipe, or of each value when something else varies —
    /// the count is then the series', in its yellow.
    private func count(_ renders: Int) -> some View {
        let series = app.seriesPresent.contains { $0 != .seeds }
        let n = max(renders, series ? 1 : app.batch)
        return Menu {
            Picker(series ? "Images of Each Value" : "Images", selection: Binding(get: { app.batch }, set: { app.setImages($0) })) {
                ForEach(Array(AddOrder.batches), id: \.self) { Text(Self.images($0, video: app.makesVideo)).tag($0) }
            }
            .pickerStyle(.inline)
        } label: {
            Text(Self.images(n, video: app.makesVideo)).monospacedDigit().foregroundStyle(series ? Palette.bracketText : .primary)
        }
        .menuStyle(.button).buttonStyle(WordStyle(on: false)).menuIndicator(.hidden).fixedSize()
        .help(series ? "How many images of each value" : "How many images, each one different")
        .unavailable(app.varies(.seed) ? String(localized: "One image of each seed compared: the ± of the seed sets how many") : nil)
    }

    private static func images(_ n: Int, video: Bool) -> String { video ? String(localized: "\(n) videos") : String(localized: "\(n) images") }

    private func launch(_ blocker: String?, _ renders: Int) -> some View {
        let workaround = app.offersWorkaround ? app.workaround : nil
        let places = app.inProgress
        return HStack(spacing: 1) {
            if app.installs {
                Button { line.close(); app.installThenRender() } label: { Text("Install").fontWeight(.semibold).lineLimit(1) }
                    .buttonStyle(.prominent(.whole)).controlSize(.large).fixedSize()
                    .help("Its license and its size are shown before anything is downloaded")
                    .unavailable(app.managementRefusal)
            } else {
                generate(blocker, renders, workaround == nil && !places ? .whole : .leading)
                if places {
                    // An image renders: the next one's place, and the family's workaround with it.
                    Menu {
                        Button("Render Right After This Image") { launched { app.render(.next) } }
                            .keyboardShortcut(.return, modifiers: [.command, .option])
                        Button("Stop This Image and Render") { launched { app.render(.now) } }
                            .keyboardShortcut(.return, modifiers: [.command, .shift])
                        if let w = workaround {
                            Divider()
                            Button { launched { app.render(workaround: true) } } label: { Label { Text(w.label) } icon: { Image(systemName: w.symbol) } }
                                .keyboardShortcut(.return, modifiers: [.command, .control])
                        }
                    } label: { Image(systemName: "chevron.up").fontWeight(.semibold) }
                        .menuStyle(.button).buttonStyle(.prominent(.trailing)).menuIndicator(.hidden).controlSize(.large).fixedSize()
                        .accessibilityLabel(Text("When to Render"))
                        .help("When to render: right after this image, or in its place")
                        .unavailable(blocker)
                } else if let w = workaround {
                    // The family's workaround (`FamilyTraits.workaround`): its symbol, its name and its cost on hover.
                    Button { launched { app.render(workaround: true) } } label: { Image(systemName: w.symbol).fontWeight(.semibold) }
                        .buttonStyle(.prominent(.trailing)).controlSize(.large).fixedSize()
                        .accessibilityLabel(Text(w.label))
                        .help(Text(verbatim: String(localized: w.label) + " — ⌃⌘↩\n" + String(localized: w.note) + "\n" + String(localized: w.help)))
                        .unavailable(blocker)
                }
            }
        }
    }

    private func generate(_ blocker: String?, _ renders: Int, _ side: ProminentButtonStyle.Side) -> some View {
        Button { launched { app.render() } } label: {
            Text(Self.title(app, renders: renders)).fontWeight(.semibold).lineLimit(1)
        }
        .buttonStyle(.prominent(side)).controlSize(.large).fixedSize()
        .help(Text(verbatim: "⌘↩"))
        .unavailable(blocker)
    }

    /// Launched, its bubble closes: what comes next is the image.
    private func launched(_ render: () -> Void) {
        line.close()
        render()
    }

    /// The button's words: what is missing, or what the click makes — several images (`renders`: the series', one image each),
    /// the next one of the queue, another of the image looked at, whose seed was drawn.
    static func title(_ app: AppState, renders n: Int) -> String {
        if app.missing != nil { return String(localized: "Model Missing") }
        if !app.missingLoRAs.isEmpty { return String(localized: "LoRA Missing") }
        if app.amended != nil { return String(localized: "Update") }
        // A model whose render is a video makes videos (`FamilyTraits.video`).
        if n > 1 { return app.makesVideo ? String(localized: "Generate \(n) Videos") : String(localized: "Generate \(n) Images") }
        if app.busy { return String(localized: "Generate Next") }
        return app.lineState.untouched && app.seedChoice == .random ? String(localized: "Generate Another") : String(localized: "Generate")
    }

    /// A count of steps that will not finish the image, and the way back.
    @ViewBuilder private var fewSteps: some View {
        if let own = app.stepsWanted {
            HStack(spacing: 8) {
                Label("\(app.card?.name ?? app.identifier) is made for \(own) steps: at \(app.steps), the image stays unfinished.", systemImage: "exclamationmark.triangle")
                    .font(.callout).fixedSize(horizontal: false, vertical: true)
                Button("Use \(own) Steps") { app.steps = own }.controlSize(.small)
            }
        }
    }

    /// The model will not read what is typed, but what the writer makes of it: said before the click, shown once written.
    @ViewBuilder private var writtenOut: some View {
        if let text = app.writtenNow {
            Label { Text(verbatim: text).lineLimit(4).textSelection(.enabled) } icon: { Image(systemName: "text.append") }
                .font(.caption).foregroundStyle(Palette.secondary)
                .help("The text the model reads, written out from yours")
        } else if writesOut, !lab.text.isEmpty {
            Label(app.edits ? String(localized: "Short instruction: it will be written out before the render")
                            : String(localized: "Short prompt: it will be written out before the render"), systemImage: "text.append")
                .font(.caption).foregroundStyle(Palette.secondary)
                .help("This model reads a detailed description of the whole image. The text it read is kept with the image.")
        }
    }

    /// What the line holds and the render will not read, never in silence.
    @ViewBuilder private var unused: some View {
        let n = app.unusedInputs
        if n > 0 {
            Label(n == 1 ? String(localized: "1 image of the line not used") : String(localized: "\(n) images of the line not used"),
                  systemImage: "info.circle")
                .font(.caption).foregroundStyle(Palette.secondary)
                .help("Without a role, or with one this model lacks: click the symbol on its corner to give it one")
        }
    }
}

extension LineWord: Identifiable {
    package var id: Self { self }
    fileprivate var help: LocalizedStringKey {
        switch self {
        case .model: "The model, or one of your presets"
        case .loras: "The LoRAs and their strength"
        case .steps: "The steps, and how each one is computed"
        case .size: "The size of the image"
        case .seed: "The seed: at random, one of your choice, or several compared"
        }
    }
}

/// A word of the line: quiet, a ground under the pointer or while its bubble is open.
private struct WordStyle: ButtonStyle {
    let on: Bool

    func makeBody(configuration: Configuration) -> some View { Face(configuration: configuration, on: on) }

    private struct Face: View {
        let configuration: Configuration
        let on: Bool
        @State private var hover = false

        var body: some View {
            configuration.label
                .font(.callout)
                .padding(.horizontal, 9).frame(minHeight: 26)
                .background(Capsule().fill(Palette.well).opacity(on || hover ? 1 : 0))
                .opacity(configuration.isPressed ? 0.7 : 1)
                .contentShape(Capsule())
                .onHover { hover = $0 }
        }
    }
}

// MARK: - What is said above the text

/// **An installation, the renders of others, what went wrong, the journal**: at the head of the line, only when there is one.
private struct LineNotices: View {
    let app: AppState

    /// Whether there is one.
    static func any(_ app: AppState) -> Bool {
        app.othersQueued > 0 && app.mirror != nil || app.libraryJob != nil || app.problem != nil || app.journalLine != nil || app.rewriting?.waits == true
    }

    var body: some View {
        // In a mirror: the other Mac busy with renders that are not this Mac's — why this one waits.
        if app.othersQueued > 0, let mirror = app.mirror {
            Label(app.othersSeconds.map { s in
                String(localized: "Renders for others on “\(mirror.macName)”: \(app.othersQueued), about \(Figures.duration(s))")
            } ?? String(localized: "Renders for others on “\(mirror.macName)”: \(app.othersQueued)"),
                  systemImage: "person.2")
                .font(.caption).foregroundStyle(Palette.secondary)
        }
        if let title = app.libraryJob {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(title).font(.callout).lineLimit(2)
                    Spacer()
                    Button("Stop") { app.cancelLibraryJob() }
                        .buttonStyle(.chartLink).font(.caption)
                        .help(app.libraryStopHelp)
                }
                if let line = app.libraryJobLine {
                    Text(line).font(.caption).monospacedDigit().foregroundStyle(Palette.secondary).lineLimit(2)
                }
            }
            .help(app.libraryJobHelp)
        }
        if app.rewriting?.waits == true {
            Label("Waiting for another program’s render to finish", systemImage: "hourglass")
                .font(.caption).foregroundStyle(Palette.secondary)
        }
        if let problem = app.problem {
            ProblemView(problem: problem) { app.problem = nil }
        }
        if let line = app.journalLine {
            Label(line, systemImage: "info.circle")
                .font(.caption).foregroundStyle(Palette.secondary).lineLimit(2)
                .help(app.journal.joined(separator: "\n"))
        }
    }
}

extension View {
    /// **A bubble's ground**: the column's color, full. The system's material took the image's, and dark words over a dark image were not
    /// read; the card's own, near white by day, was lost over a white image.
    func bubbleGround() -> some View { presentationBackground(Palette.column) }

    /// **The line's glass**, washed in the column's ink so that its words hold over any image: the system's, which its own
    /// Reduce Transparency makes opaque. The progress at the image's foot wear the same.
    func lineGlass<S: InsettableShape>(_ shape: S) -> some View {
        background { Color.clear.glassEffect(.regular.tint(Palette.column.opacity(0.6)), in: shape) }
            .contrastRim(shape)
    }
}
