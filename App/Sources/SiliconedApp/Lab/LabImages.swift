// **The Prompt Lab's images**, wrapped under the text: those the render reads first, in their numbers, then the rest.
//
//     ┌─────┐ ┌─────┐ ┌───────┐        the render's, by number: the edited image, the references,
//     │ ▣   │ │ ▣   │ │ ▣     │        the subjects the text cites
//     │✎ 1  │ │◉ 2  │ │3 @alic│
//     └─────┘ └─────┘ └───────┘
//     ┌┄┄┄┄┄┐ ┌┄┄┄┄┄┐                  then what does not go: the images without a role (or one the
//     ┊◌    ┊ ┊@bob ┊  ＋              model lacks), the subjects the text does not cite; last, ＋
//     └┄┄┄┄┄┘ └┄┄┄┄┄┘
//
// - **The role is a pill on the picture**, its symbol and its number: a click changes it, the pointer over it says its name and
//   what it does. Beside the picture the words took as much room again (27/12).
// - **The edge says the role**: the image wire's rose, full for the image the model edits or starts from, lighter for
//   a reference or a cited subject; dashed for an image that does not go — neutral, or with a role the model lacks, which
//   the pill says under the pointer (« “Reference”: no effect with <model> »). A change of model never gives nor converts a role (`LabInputs`).
// - **Under a model whose encoder reads images** (`readsImages`) an image takes the next place as it comes in; its pill
//   changes it (Image to Edit, Reference, No Role) or names it. No count bounds them (`LabInputs`).
// - **Under a model that starts from an image** (`startIsImg2Img`) an image comes in without a role: « Start From This
//   Image », in its pill, makes it the start (the rack's strength is then beside it).
//   **Subjects show under every model**: one is named under any model, then cited under one that reads images. Under a
//   model that reads none they go nowhere — dashed, their `@names` greyed in the field — and are deleted from here all the same.
// - **Right-click**: Crop…, Replace…, Name…, Describe, Enlarge (by a restorer: no prompt, the line left as it is), Take This File’s Recipe (a PNG Siliconed wrote), Remove. **The ✕ of a hovered
//   tile** removes an image, or deletes a subject as Delete… does, asked first.
// - A **subject** (`SubjectSheet.swift`) goes only when the text cites it by `@name`, after the images the roles send; the
//   others stay at the end, to be cited by a click or a drag into the text.
// - **In a small window** (`LabTile.isSmall`) the tiles stand before the text instead, small and all of one size, in one row that
//   scrolls: over the text, they took with it two fifths of a window of 960 × 640, and the image being edited with them. Pill,
//   menu and ✕ are the same; a subject's pill says « @ », its name under the pointer; the text's own ＋ adds, and no hint is written.
// - **A tile is as wide as its picture**, and tiles flow side by side while the box's width holds them.
// - **The grip under the tiles** gives the box more rows, or fewer: the tiles keep their size, more of them show; past
//   the rows given, the box scrolls. It stops on whole rows only, the bottoms the tiles are laid at (`TileRows`): what is
//   kept is a number of rows, not a height that would cut a row once the column's width changes.

import AppKit
import SiliconedKit
import SwiftUI

struct LabImages: View {
    @Bindable var model: LabModel
    /// Before the text, small (`LabTile.isSmall`).
    var small = false
    /// How many rows of tiles the box shows, dragged by the grip under them and kept.
    @AppStorage(LabTile.rowsKey) private var rows = LabTile.defaultRows
    /// Each tile's frame in the tiles' own space, keyed by its entry: the rows' bottoms are read from them.
    @State private var frames: [String: CGRect] = [:]
    @State private var dragStart: CGFloat?
    private nonisolated static let space = "lab images"
    private static let addID = "add"
    /// The box's height until its tiles are laid out: one tile's.
    private static let unlaid = LabTile.height + 4

    /// A tile of the box: an image of the rack, or a subject of the library.
    private enum Entry: Identifiable {
        case picture(InputImage, number: Int?)
        case subject(NamedSubjects.Subject, numbers: [Int])
        var id: String {
            switch self {
            case .picture(let p, _): "picture \(p.id)"
            case .subject(let s, _): "subject \(s.id)"
            }
        }
        /// The first place the render gives it, `nil` when it does not go.
        var place: Int? {
            switch self {
            case .picture(_, let n): n
            case .subject(_, let ns): ns.min()
            }
        }
    }

    /// **The tiles in their order**: what the render reads, by its number; then the images that do not go, as they came;
    /// then the subjects the text does not cite, as the library keeps them — all of them under a model that reads no image.
    private var entries: [Entry] {
        var plain: [InputImage.ID: Int] = [:], cited: [String: [Int]] = [:]
        if case .success(let carry) = model.rack.carried {
            for (i, image) in carry.images.enumerated() {
                switch image {
                case .plain(let id, _): plain[id] = i + 1
                case .subject(let p): cited[p.subject.id, default: []].append(i + 1)
                }
            }
        }
        let all = model.pictures.map { Entry.picture($0, number: plain[$0.id]) }
            + model.subjects.all.map { Entry.subject($0, numbers: cited[$0.id] ?? []) }
        let going = all.filter { $0.place != nil }.sorted { $0.place! < $1.place! }
        return going + all.filter { $0.place == nil }
    }

    var body: some View {
        if small { strip } else { box }
    }

    /// The small tiles, before the text: past the width given, they scroll and the text keeps its own.
    private var strip: some View {
        let entries = self.entries
        let strength = model.pictures.contains { $0.role == .start } && model.startIsImg2Img && !model.rack.holdsStart
        let width = CGFloat(entries.count) * (LabTile.small.width + 8) - 8 + (strength ? LabTile.strength + 26 : 0) + 4
        return ScrollView(.horizontal) {
            HStack(alignment: .top, spacing: 8) {
                ForEach(entries) { tile($0) }
            }
            .padding(2)
        }
        .scrollIndicators(.never)
        // Two thirds of a fourth tile in sight: it says there are more.
        .frame(width: min(width, 270))
    }

    @ViewBuilder private func tile(_ entry: Entry) -> some View {
        switch entry {
        case .picture(let picture, let number): PictureTile(model: model, picture: picture, number: number, small: small)
        case .subject(let subject, let numbers): SubjectTile(model: model, subject: subject, numbers: numbers, small: small)
        }
    }

    private var box: some View {
        // The tiles and the rows they make, once per drawing.
        let entries = self.entries
        let stops = rowStops(entries)
        return VStack(alignment: .leading, spacing: 4) {
            ScrollView(.vertical) {
                FlowRow(spacing: 14) {
                    ForEach(entries) { entry in
                        tile(entry)
                        .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(Self.space)) } action: { frames[entry.id] = $0 }
                    }
                    addTile
                        .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(Self.space)) } action: { frames[Self.addID] = $0 }
                }
                .padding(.vertical, 2)
                .coordinateSpace(.named(Self.space))
            }
            .frame(height: TileRows.height(stops, rows: rows, empty: Self.unlaid))
            .scrollIndicators(.automatic)
            if stops.count > 1 { grip(stops) }
            Text(hint).font(.caption).foregroundStyle(Palette.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private var hint: LocalizedStringKey {
        if model.startIsImg2Img && model.rack.holdsStart {
            switch model.pictures.count {
            case 0: return "Drop an image here to start or end the video on it."
            case 1, 2: return "The video can start from one image and end on another: its first and last frames."
            default: return "The video can start from one image and end on another: its first and last frames. The others stay here."
            }
        }
        if model.startIsImg2Img {
            switch model.pictures.count {
            case 0: return "Drop an image here to start the render from it."
            case 1: return "The render can start from one image: it keeps its composition, the strength says how far it moves away."
            default: return "The render can start from one image: it keeps its composition, the strength says how far it moves away. The others stay here."
            }
        }
        if !model.readsImages {
            return "This model does not read images: they stay here."
        }
        if model.pictures.isEmpty && model.subjects.all.isEmpty {
            return "Drop images here. The first one is the image to edit; a name makes a picture citable as @name in the text."
        }
        if !model.pictures.isEmpty, model.pictures.allSatisfy({ $0.role == .neutral }), model.subjects.all.isEmpty {
            return "Without a role, an image stays here: the render does not read it."
        }
        if !model.rack.edits {
            return "No image to edit: the render makes a new image from these, at the size chosen."
        }
        return "Image 1 is the one edited and gives the format."
    }

    /// **The heights at which the box shows whole rows** (`TileRows.stops`), from the frames of the tiles shown — the
    /// padding under the last row included. The rows kept, or all there are when fewer, make the box's height.
    private func rowStops(_ entries: [Entry]) -> [CGFloat] {
        let ids = Set(entries.map(\.id) + [Self.addID])
        return TileRows.stops(Array(frames.filter { ids.contains($0.key) }.values), padding: 2)
    }

    /// **The box's grip**: dragged down, more rows of tiles show; up, fewer — a row at a time, the nearest to the hand;
    /// never fewer than one, never more than there are.
    private func grip(_ stops: [CGFloat]) -> some View {
        Capsule().fill(Palette.secondary.opacity(0.5)).frame(width: 36, height: 4)
            .frame(maxWidth: .infinity).frame(height: 10)
            .contentShape(Rectangle())
            .pointerStyle(.rowResize)
            .gesture(DragGesture(minimumDistance: 1, coordinateSpace: .global)
                .onChanged { drag in
                    let start = dragStart ?? TileRows.height(stops, rows: rows, empty: Self.unlaid)
                    dragStart = start
                    if let n = TileRows.rows(nearest: start + drag.translation.height, in: stops, limit: LabTile.rows.upperBound) {
                        rows = n
                    }
                }
                .onEnded { _ in dragStart = nil })
            .help("Drag to show more images, or fewer")
            .accessibilityHidden(true)
    }

    private var addTile: some View {
        Menu {
            Button("Open Images…") { model.chooseImages() }
            Button("Name an Image…") { model.chooseImageToName() }
        } label: {
            RoundedRectangle(cornerRadius: Corner.control, style: .continuous)
                .strokeBorder(style: StrokeStyle(lineWidth: 1.25, dash: [4, 3]))
                .foregroundStyle(WireKind.image.color.opacity(0.7))
                .overlay(Image(systemName: "plus").foregroundStyle(WireKind.image.color))
                .frame(width: LabTile.width(aspect: 0.75), height: LabTile.height)
                .contentShape(Rectangle())
        }
        .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden)
        .help("Open images — or drop them here, or add one from the gallery (Add to the Line)")
        .accessibilityLabel(Text("Add an Image"))
    }
}

enum LabTile {
    /// The pictures' height: a face, a composition read at a glance; the box shows more of them, never larger.
    static let height: Double = 112
    /// A small window's, every picture cut to it.
    static let small = CGSize(width: 66, height: 44)
    /// Whether a canvas `height` high takes the small tiles.
    static func isSmall(_ height: CGFloat) -> Bool { height < 760 }
    /// The rows the box shows: one at least, ten at most; one by default — the box stands over the image.
    static let rows: ClosedRange<Int> = 1...10
    static let defaultRows = 1
    static let rowsKey = "labImagesRows"
    /// The strength's width, beside the image a render starts from.
    static let strength: CGFloat = 150

    /// A picture's width: its own proportions, between a tall portrait and a wide landscape.
    static func width(aspect: Double) -> Double { height * min(max(aspect, 0.5), 1.8) }

    /// The edge of a tile's picture: the image wire's colour, full for the image the render edits or starts from, lighter
    /// for a reference or a subject; dashed for what does not go.
    @ViewBuilder static func edge(goes: Bool, main: Bool) -> some View {
        let shape = RoundedRectangle(cornerRadius: Corner.control, style: .continuous)
        if goes {
            shape.strokeBorder(WireKind.image.color.opacity(main ? 1 : 0.6), lineWidth: 2)
        } else {
            shape.strokeBorder(Color.secondary.opacity(0.6), style: StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
        }
    }
}

/// **What a tile's picture says of itself, over its bottom left corner**: on black whatever the picture, so in the night's colours.
private struct TilePill: ViewModifier {
    let goes: Bool
    var small = false

    func body(content: Content) -> some View {
        content.font((small ? Font.caption2 : .caption).weight(.semibold)).lineLimit(1)
            .foregroundStyle(goes ? WireKind.image.color : .white.opacity(0.8))
            .padding(.horizontal, small ? 5 : 6).frame(height: small ? 16 : 20)
            .background(Capsule().fill(Palette.scrim))
            .contentShape(Capsule())
            .environment(\.colorScheme, .dark)
    }
}

// MARK: - A plain image

private struct PictureTile: View {
    let model: LabModel
    let picture: InputImage
    let number: Int?
    let small: Bool
    @State private var hover = false

    private var rack: AppState { model.rack }
    private var goes: Bool { rack.isEffective(picture) }

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(nsImage: picture.shown.vignette).resizable().scaledToFill()
                .frame(width: small ? LabTile.small.width
                           : LabTile.width(aspect: Double(picture.shown.width) / Double(max(1, picture.shown.height))),
                       height: small ? LabTile.small.height : LabTile.height).clipped()
                .clipShape(RoundedRectangle(cornerRadius: Corner.control, style: .continuous))
                .overlay { LabTile.edge(goes: goes, main: picture.role == .edited || picture.role == .start || picture.role == .end) }
                .removalOnHover(hover, padding: 2, help: "Remove", label: "Remove") { model.remove(picture) }
                .accessibilityLabel(Text("An image of the line"))
                .overlay(alignment: .bottomLeading) { if picture.role != .neutral || model.offeredRoles.count > 1 { roleMenu.padding(small ? 3 : 5) } }
            if picture.role == .start, model.startIsImg2Img, !rack.holdsStart { StartStrength(model: model) }
        }
        .onHover { hover = $0 }
        .contextMenu { menu }
    }

    /// Why it does not go, when it has a role: the model lacks it.
    private var caption: String? {
        guard picture.role != .neutral, !goes, let name = rack.card?.name else { return nil }
        return String(localized: "“\(picture.role.label)”: no effect with \(name)")
    }

    private var roleMenu: some View {
        Menu {
            ForEach(model.offeredRoles, id: \.self) { role in
                // A toggle for its check, the symbols asked for: a menu leaves out a button's.
                Toggle(isOn: Binding(get: { role == picture.role }, set: { _ in model.setRole(role, of: picture) })) {
                    Label(title(role), systemImage: role.symbol)
                }
                .labelStyle(.titleAndIcon)
            }
            Divider()
            Button("Name…") { model.name(picture) }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: picture.role.symbol)
                if let number { Text(verbatim: "\(number)").monospacedDigit() }
            }
            .modifier(TilePill(goes: goes, small: small))
        }
        .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden).fixedSize()
        .help(said)
        .accessibilityLabel(Text(verbatim: (number.map { "\($0) · " } ?? "") + (caption ?? picture.role.label)))
    }

    /// The start and the end are gestures: they say what they do.
    private func title(_ role: LabInputs.Role) -> String {
        switch role {
        case .start where role != picture.role: String(localized: "Start From This Image")
        case .end where role != picture.role: String(localized: "End On This Image")
        default: role.label
        }
    }

    /// The role's name and what it does, or why it does nothing.
    private var said: String { caption ?? "\(picture.role.label)\n\(picture.role.explanation(img2img: model.startIsImg2Img))" }

    @ViewBuilder private var menu: some View {
        Button("Crop…") { rack.beginCrop(picture.shown) }
            .disabled(rack.cropRefusal(width: picture.shown.width, height: picture.shown.height) != nil)
        Button("Replace…") { rack.replaceReference(picture.shown.id) }
        Button("Name…") { model.name(picture) }
        DescribeButton(app: rack) { try rack.describe(picture) }
        Menu("Enlarge") { DetailedItems(app: rack, source: rack.enlargeable(picture.shown)) }
        if picture.role == .start, model.startIsImg2Img, !rack.holdsStart {
            Button("Reset to \(StartWords.percent(rack.defaultStartStrength))") { rack.setStartStrength(rack.defaultStartStrength) }
        }
        if let bytes = picture.bytes, AppState.isRecipe(bytes) {
            Button("Take This File’s Recipe") { _ = rack.restoreSettings(fromPNG: bytes, file: picture.shown.name) }
        }
        Divider()
        Button("Remove", role: .destructive) { model.remove(picture) }
    }
}

/// **The starting image's strength, on its tile** — its one place: the rack reads it in its port, it does not set it.
/// Orange, and said, when it is so high that the image is ignored.
private struct StartStrength: View {
    let model: LabModel

    var body: some View {
        let rack = model.rack
        VStack(alignment: .leading, spacing: 1) {
            HStack {
                Text("Strength").foregroundStyle(Palette.secondary)
                Spacer(minLength: 2)
                Text(verbatim: StartWords.percent(rack.startStrength)).monospacedDigit()
                    .onTapGesture(count: 2) { rack.setStartStrength(rack.defaultStartStrength) }
            }
            .font(.caption)
            Slider(value: Binding(get: { rack.startStrength }, set: { rack.setStartStrength($0) }), in: 0...1)
                .controlSize(.mini).tint(Palette.control)
                .accessibilityLabel(Text("Strength"))
                .accessibilityValue(Text(verbatim: StartWords.percent(rack.startStrength)))
            if rack.startIgnored {
                Text("Image ignored: lower the strength").font(.caption2).foregroundStyle(Palette.caution)
                    .lineLimit(2).fixedSize(horizontal: false, vertical: true)
                    .help(rack.startCaption)
            }
        }
        // The slider at the words' full width: alone it would take the little it asks.
        .frame(width: LabTile.strength)
        .help(StartWords.explanation(rack.startRedraws))
        .bracketable(rack, .startStrength, gutter: 18)
    }
}

extension LabInputs.Role {
    var symbol: String {
        switch self {
        case .edited: "pencil"
        case .reference: "eye"
        case .start: "flag"
        case .end: "flag.checkered"
        case .neutral: "circle.dashed"
        }
    }

    var label: String {
        switch self {
        case .edited: String(localized: "Image to Edit", comment: "The role of the image the model edits")
        case .reference: String(localized: "Reference", comment: "The role of an image the model sees as context")
        case .start: String(localized: "Starting image", comment: "The role of the image an img2img starts from")
        case .end: String(localized: "Last image", comment: "The role of the image a video ends on, its last frame")
        case .neutral: String(localized: "No Role", comment: "An image of the lab that does not go to the render")
        }
    }

    /// What the role does, for a model that starts from an image (img2img) or not.
    func explanation(img2img: Bool) -> String {
        if img2img, self == .start { return String(localized: "The image the render starts from: it keeps its composition; the size follows it.") }
        return explanation
    }

    var explanation: String {
        switch self {
        case .edited: String(localized: "The image the model edits: image 1, which gives the format.")
        case .reference: String(localized: "The model sees it as context, after the image to edit.")
        case .start: String(localized: "The image the render starts from: it keeps its composition; the size follows it.")
        case .end: String(localized: "The image the video ends on: its last frame, held at every step.")
        case .neutral: String(localized: "Stays in the line: it is not sent to the render.")
        }
    }
}

// MARK: - A subject

private struct SubjectTile: View {
    let model: LabModel
    let subject: NamedSubjects.Subject
    let numbers: [Int]
    let small: Bool
    @State private var hover = false

    var body: some View {
        ZStack {
            if let thumbnail = model.subjects.thumbnail(subject) {
                Image(nsImage: thumbnail).resizable().scaledToFill()
            } else {
                subject.kind.color.opacity(0.15).overlay(Image(systemName: subject.kind.symbol).foregroundStyle(subject.kind.color))
            }
        }
        .frame(width: small ? LabTile.small.width : LabTile.width(aspect: 0.75), height: small ? LabTile.small.height : LabTile.height).clipped()
        .clipShape(RoundedRectangle(cornerRadius: Corner.control, style: .continuous))
        .overlay { LabTile.edge(goes: !numbers.isEmpty, main: false) }
        .removalOnHover(hover, padding: 2, help: "Delete…", label: "Delete…") { model.confirmDeletion(subject) }
        .overlay(alignment: .bottomLeading) {
            Button { model.cite(subject) } label: {
                Text(verbatim: (numbers.isEmpty ? "" : numbers.map(String.init).joined(separator: "+") + " ") + "@" + (small ? "" : subject.name))
                    .modifier(TilePill(goes: !numbers.isEmpty, small: small))
            }
            .buttonStyle(.plain)
            .help(Text(verbatim: "@\(subject.name) · \(subject.kind.label)\n" + String(localized: "Cite in the Text")))
            .accessibilityLabel(Text(verbatim: "@\(subject.name)"))
            .draggable("@\(subject.name) ")
            .padding(small ? 3 : 5)
        }
        .onHover { hover = $0 }
        .contextMenu {
            Button("Cite in the Text") { model.cite(subject) }
            Button("Edit…") { model.edit(subject) }
            Divider()
            Button("Delete…", role: .destructive) { model.confirmDeletion(subject) }
        }
    }
}

/// What a wire carries: three types, three hues, the same everywhere in the app.
enum WireKind {
    case text, image, latent
    var color: Color {
        switch self {
        case .text: Palette.peach
        case .image: Palette.rose
        case .latent: Palette.sky
        }
    }
}
