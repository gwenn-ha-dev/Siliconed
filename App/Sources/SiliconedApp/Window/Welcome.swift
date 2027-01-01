// The first launch, the waiting states and the progress indicator: what the canvas shows
// before there is an image. Split from `MainView.swift`.

import AppKit
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

/// **The first launch**: nothing comes with the app, so the canvas says so and offers the published models
/// (`ModelCard.allCards`) in one table, a line each, that reads the same at twelve models and at fifty: the name first, then
/// the figures one compares, a click on a heading sorting by it. « Install… » opens the Models sheet on that model's
/// versions and license: nothing is downloaded before it is accepted.
struct Welcome: View {
    let app: AppState
    /// What an installation's progress takes of the canvas's foot.
    let foot: CGFloat
    @State private var order = Order.catalog

    /// What the lines are sorted by; a second click on a heading gives the catalog's order back.
    enum Order { case catalog, name, steps, disk }

    static func sorted(_ cards: [ModelCard], by order: Order) -> [ModelCard] {
        switch order {
        case .catalog: cards
        case .name: cards.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
        case .steps: cards.sorted { $0.defaultSteps < $1.defaultSteps }
        case .disk: cards.sorted { disk($0) < disk($1) }
        }
    }

    /// The version « Install… » opens on; the other is chosen there.
    private static func disk(_ model: ModelCard) -> Int { model.installedSize(model.preselectedStack) }

    /// The canvas runs under the window's band: the title stands clear of it.
    private static let top: CGFloat = 60
    private static let stepsWidth: CGFloat = 64, diskWidth: CGFloat = 92, licenseWidth: CGFloat = 200, installWidth: CGFloat = 96

    var body: some View {
        VStack(spacing: 22) {
            VStack(spacing: 8) {
                Text("Welcome to Siliconed").font(.largeTitle.weight(.semibold))
                Text("Choose a model to begin. Its license and the space it takes are shown before anything is downloaded.")
                    .font(.callout).foregroundStyle(Palette.secondary).multilineTextAlignment(.center)
                    .frame(maxWidth: 460).fixedSize(horizontal: false, vertical: true)
            }
            table
            Button("Models…") { app.managementOpen = true }.buttonStyle(.chartLink)
        }
        .padding(.top, Self.top).padding(.bottom, 20 + foot).padding(.horizontal, 32)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    /// The headings stay while the lines scroll.
    private var table: some View {
        VStack(spacing: 0) {
            HStack(spacing: 16) {
                heading("Model", .name).padding(.leading, 38).frame(maxWidth: .infinity, alignment: .leading)
                heading("Steps", .steps).frame(width: Self.stepsWidth, alignment: .trailing)
                heading("On Disk", .disk).frame(width: Self.diskWidth, alignment: .trailing)
                Text("License").frame(width: Self.licenseWidth, alignment: .leading)
                Color.clear.frame(width: Self.installWidth, height: 1)
            }
            .font(.caption.weight(.medium)).foregroundStyle(Palette.secondary)
            .padding(.horizontal, 18).padding(.vertical, 10)
            Divider()
            ScrollView {
                LazyVStack(spacing: 0) {
                    let cards = Self.sorted(ModelCard.allCards, by: order)
                    ForEach(cards) { model in
                        line(model)
                        if model != cards.last { Divider().padding(.leading, 56) }
                    }
                }
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        .background(RoundedRectangle(cornerRadius: Corner.card, style: .continuous).fill(Palette.surface))
        .clipShape(RoundedRectangle(cornerRadius: Corner.card, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: Corner.card, style: .continuous).strokeBorder(Palette.hairline))
        .frame(maxWidth: 1040)
    }

    private func heading(_ words: LocalizedStringKey, _ by: Order) -> some View {
        Button { order = order == by ? .catalog : by } label: {
            HStack(spacing: 4) {
                Text(words)
                if order == by { Image(systemName: "chevron.up").imageScale(.small) }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(order == by ? .isSelected : [])
    }

    private func line(_ model: ModelCard) -> some View {
        HStack(spacing: 16) {
            HStack(spacing: 14) {
                Image(systemName: Self.symbol(model)).font(.title3).foregroundStyle(Palette.live).frame(width: 24)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(verbatim: model.name).font(.title3.weight(.semibold))
                        if let beta = model.beta { BetaBadge(beta) }
                    }
                    // Said: the environment is centered here, and a sentence on two lines was.
                    Text(Self.blurb(model)).font(.callout).foregroundStyle(Palette.secondary).multilineTextAlignment(.leading)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            steps(model).frame(width: Self.stepsWidth, alignment: .trailing)
            Text(Figures.disk(Self.disk(model))).font(.body.weight(.medium)).monospacedDigit()
                .frame(width: Self.diskWidth, alignment: .trailing)
            Text(verbatim: model.licenseName).font(.caption)
                .foregroundStyle(Palette.secondary).multilineTextAlignment(.leading)
                .fixedSize(horizontal: false, vertical: true)
                .frame(width: Self.licenseWidth, alignment: .leading)
            Button("Install…") { app.offerInstall(model, stack: model.preselectedStack) }
                .buttonStyle(.bordered)
                .unavailable(app.managementRefusal)
                .frame(width: Self.installWidth, alignment: .trailing)
        }
        .padding(.horizontal, 18).padding(.vertical, 11)
    }

    /// The publisher's steps, then those of the turbo LoRA offered with the model.
    @ViewBuilder private func steps(_ model: ModelCard) -> some View {
        let own = Text(verbatim: "\(model.defaultSteps)").font(.body.weight(.medium)).monospacedDigit()
        if let turbo = model.turbo {
            HStack(spacing: 4) {
                own
                Text(verbatim: "(\(turbo.recipe.steps))").font(.body).monospacedDigit().foregroundStyle(Palette.secondary)
            }
            .help("\(turbo.recipe.steps) steps with its turbo LoRA, offered when you install the model")
        } else { own }
    }

    static func symbol(_ model: ModelCard) -> String { model.traits.presentation.symbol }

    /// **What the model does, in one sentence** (`FamilyPresentation.blurb`): what no column says. Also the tooltip of its
    /// row in the Models sheet.
    static func blurb(_ model: ModelCard) -> String { String(localized: model.traits.presentation.blurb) }
}

/// Before the first preview: the frame of the coming image. The stage is in the progress under it, or here while the
/// components are aside. No animated glint: it redrew the view at 30 frames/s during the computation.
struct Waiting: View {
    let words: String
    /// The progress is hidden: the words are nowhere else.
    let alone: Bool

    var body: some View {
        ZStack {
            Palette.well
            if alone {
                Text(verbatim: words)
                    .font(.callout).foregroundStyle(Palette.secondary)
            }
        }
    }
}

/// **The progress of the running render**: the stage, the step, the batch, the remaining time, one segment
/// per DiT evaluation. A click opens the Machine window. « Stop » is in the top band (`StopButton`).
struct ProgressIndicator: View {
    let app: AppState

    var body: some View {
        HStack(spacing: 14) {
            Button { MainWindow.shared.showMachine() } label: {
                VStack(alignment: .leading, spacing: 7) {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.mini)
                        // One line each, whatever the model is called: the time left is served first, then where the render is, and an
                        // imported file's name gives up its middle. Served first, a name of 52 letters left the time no width: it
                        // broke letter by letter and stretched the bar from 72 points to 332.
                        HStack(spacing: 0) {
                            // Waiting for another program, the sentence takes the whole line: it left the name one letter.
                            let name = app.machineHeld ? nil : app.currentJob?.modelName
                            if let name { Text(verbatim: name).truncationMode(.middle) }
                            Text(verbatim: (name == nil ? "" : " · ") + place).layoutPriority(1)
                        }
                        .font(.callout).lineLimit(1).layoutPriority(1)
                        Spacer(minLength: 12)
                        TimelineView(.periodic(from: .now, by: 1)) { context in
                            // What compiles is said once, in the line (`CoreAIMark`); here, why no time is said.
                            if app.machineHeld {
                                EmptyView()
                            } else if app.compilingCoreAI {
                                Text("Estimate after compilation").font(.callout).foregroundStyle(Palette.secondary).lineLimit(1)
                            } else if let r = app.remaining(at: context.date) {
                                Text("\(Figures.duration(r)) left")
                                    .font(.title3.weight(.semibold)).monospacedDigit().lineLimit(1)
                                    .contentTransition(.numericText())
                            }
                        }
                        .layoutPriority(2)
                    }
                    if app.stage == .denoising, app.totalSteps > 0, app.totalSteps <= 60 {
                        HStack(spacing: 3) {
                            ForEach(1...app.totalSteps, id: \.self) { i in
                                Capsule()
                                    .fill(i <= app.currentStep ? Palette.live : Palette.well)
                                    .frame(height: 4)
                            }
                        }
                        .accessibilityHidden(true)
                        .animation(Motion.pick(.easeOut(duration: 0.3)), value: app.currentStep)
                        // The worker tells no shares of an enlargement.
                        if app.currentJob?.enlargement == nil { UnitsBar(share: share, small: true) }
                    } else {
                        ProgressView(value: app.fraction).progressViewStyle(.linear).tint(Palette.live)
                    }
                }
                .frame(width: 400)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("See what the Mac is doing (⌥⌘U)")
            // One element: what the render is doing, and how far it is.
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(Text(verbatim: label))
            .accessibilityValue(Text(verbatim: [Figures.percent(Int(app.fraction * 100)), app.stage == .denoising ? share.map { String(localized: "Neural Engine") + " " + Figures.percent(Int(($0 * 100).rounded())) } : nil].compactMap { $0 }.joined(separator: ", ")))
            .accessibilityHint(Text("Opens the Machine window"))
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { MainWindow.shared.showMachine() }
            InformationButton(app: app).labelStyle(.iconOnly).buttonStyle(.borderless).imageScale(.large)
        }
        .padding(.horizontal, 16).padding(.vertical, 10)
        .lineGlass(RoundedRectangle(cornerRadius: Corner.card))
    }

    private var share: Double? { app.measurements.held.first { $0.stage == .denoising }?.neuralShare(now: true) }

    private var label: String { [app.currentJob?.modelName, place].compactMap { $0 }.joined(separator: " · ") }

    /// Where the render is: its image of the batch, its step or its stage.
    private var place: String {
        var pieces: [String] = []
        if app.batchSize > 1 {
            pieces.append(String(localized: "image \(app.batchImage + 1)/\(app.batchSize)"))
        }
        pieces.append(app.stepWords ?? app.stageWords)
        return pieces.joined(separator: " · ")
    }
}
