// What `silicontrol` asks of the app for the window's other gestures — the history's (remove, undo, again, reuse, crop), the series'
// (its sheet, its removal, its settings reused, a knob's bubble), the models' (import, uninstall), Compute On, the library, the Prompt Lab's bar, the line's settings
// and the Settings window — kept here, pure, so that the tests read the
// arguments, the way a cell is named, a crop's frame and the `--yes` guard without an app.
//
// The gestures themselves are the app's (`AppState`, `MainWindow`): a command calls the function the button calls.

import Measurement

// MARK: - Naming a cell

/// **A cell of a grid**, as the answers name it: `g2c3` — the grid and the cell's rank in the sheet's reading order, from 0 (row by
/// row: `row · columns + column`, the same numbers the job's `column` and `row` give). Every cell is also an ordinary job, `t5`.
///
/// One letter and a number for each kind of thing (`t3` a job, `i7` an image, `g2` a grid), and a cell is a part of a grid: `g2`, then
/// `c` and its rank. A pair of coordinates (`g2:1,0`) would need quotes in some shells and a sheet's width to be read right.
package enum CellName {
    package static func name(grid: Int, cell: Int) -> String { "g\(grid)c\(cell)" }
}

// MARK: - A crop

/// **What `crop` is asked**: a frame in pixels of the image (`x,y,w,h`, the origin at the top left), or a proportion — the largest
/// frame of that proportion, centered, which is what the editor's proportion menu starts from.
package enum CropSpec: Equatable, Sendable {
    case box(Crop.Box)
    case ratio(Crop.Ratio)

    package enum Failure: Error, Equatable, Sendable {
        /// Smaller than the image can give: both sides at `Format.minimumSide` or more, one of them above it.
        case cannotCrop(minimum: Int)
        case outside
        case belowFloor(minimum: Int)
        /// The whole image is not a crop (`commitCrop` does nothing with it).
        case whole
        case unsupportedRatio
    }

    /// **The frame, or why not** — with the rules the editor's own frame follows (`Crop.Frame`).
    package func resolve(width: Int, height: Int) -> Result<Crop.Box, Failure> {
        let frame = Crop.Frame(width: width, height: height)
        guard frame.canCrop else { return .failure(.cannotCrop(minimum: frame.minimum)) }
        let box: Crop.Box
        switch self {
        case .box(let b):
            // Its size first: an empty or negative side is a frame too small, not one that leaves the image.
            guard b.width >= frame.minimum, b.height >= frame.minimum else { return .failure(.belowFloor(minimum: frame.minimum)) }
            guard b.x >= 0, b.y >= 0, b.maxX <= width, b.maxY <= height else { return .failure(.outside) }
            box = b
        case .ratio(let r):
            guard frame.supports(.fixed(r)), let fitted = frame.fit(frame.whole, to: r) else { return .failure(.unsupportedRatio) }
            box = fitted
        }
        return box == frame.whole ? .failure(.whole) : .success(box)
    }
}

// MARK: - The orders

/// **The arguments of the gestures that take few**, read. One parse for them all; the app resolves what the words name (an image of the
/// history, a job, a Mac) and applies the rules the window applies.
package enum GestureOrder: Equatable, Sendable {
    /// `remove i7 [i8 …]`: Remove from Gallery.
    case remove([String])
    /// `star i7 [i8 …] [--off]`: the images' star.
    case star([String], on: Bool)
    /// `star only|all`: the gallery's starred images alone, or every one.
    case filterStars(Bool)
    /// `remove g2`: a series' yellow line › « Remove Series from Gallery ».
    case removeSeries(grid: Int)
    /// `undo [--redo]`: ⌘Z, or ⇧⌘Z.
    case undo(redo: Bool)
    /// `again <i7|file.png>`: Render Again (Same Seed), from an image or from a Siliconed PNG.
    case again(String)
    /// `reuse <i7|t3|file.png>`: a new image begun with that one's recipe, without rendering; a waiting render's, to take its place.
    case reuse(String)
    /// `reuse g2`: a new series begun with that one's.
    case reuseSeries(grid: Int)
    /// `crop i7 --box X,Y,W,H | --ratio P:Q`.
    case crop(image: String, CropSpec)
    /// `sheet g2 <file.png|folder>`: Export Sheet — the series' images side by side, labelled, written there.
    case sheet(grid: Int, to: String)
    /// `uninstall …`: Uninstall, Remove (a model, a LoRA), Discard (the interrupted downloads). `confirmed`: `--yes`.
    case uninstall(Removal, confirmed: Bool)
    /// `macs`, `macs connect NAME`, `macs disconnect NAME`.
    case macs(MacsAction)
    /// `compute NAME|this`: Render › Compute On.
    case compute(ComputeTarget)
    /// `library …`.
    case library(LibraryAction, confirmed: Bool)
    /// `start-image …`: the rack's starting image (img2img) — an image of the Prompt Lab given the start's role, and its strength.
    case startImage(StartImageAction)
    /// `lab …`: the Prompt Lab, the window's first column — what it holds, folded or unfolded, an image in, a role, an image out.
    case lab(LabAction)
    /// `settings …`: Siliconed › Settings… (⌘,), on a pane.
    case settings(SettingsAction)
    /// `bracket KNOB` · `bracket close`: a knob's ± clicked (or right-click › « Bracket… »), its bubble open — or closed.
    case bracket(BracketAction)
    /// `line fold|unfold|write|new|resume|back|model|loras|steps|size|seed`: the panel of the line's settings shown or hidden, or one word's bubble open.
    case line(LinePart)
    /// `zoom in|out|fit`: View › Zoom In, Zoom Out, Zoom to Fit (⌘+ ⌘− ⌘0), on what the canvas shows — a series' cells, or the image.
    case zoom(ZoomStep)
    /// `preset …`: the line's presets.
    case preset(PresetAction)
    /// `information on|off`: how the image was computed, over it (⌘I).
    case information(Bool)
    /// `compare i7 i8 [i9 i10]`: these images beside each other on the canvas; `nil`, `compare off`, back to one.
    case compare([String]?)
    /// `gesture …`: a hand's own gesture on a window, as events.
    case hand(HandGesture, HandGesture.Held, window: String?)
    /// `snapshot FILE.png [--window WORD|N] [--appearance light|dark]`: one of the app's windows, drawn by the app into a PNG.
    case snapshot(file: String, window: String?, appearance: SnapshotAppearance?)

    package enum Removal: Equatable, Sendable {
        /// A model's id: its family is uninstalled — one of its stacks (`float`, `int8`, as typed) or all of it;
        /// an imported model's: its file alone.
        case model(String, stack: String?)
        case downloads
        /// The Models sheet's « Free… »: what version 0.21 left in the library and this one never reads.
        case legacy
    }
    package enum MacsAction: Equatable, Sendable { case list, connect(String), disconnect(String) }
    package enum ComputeTarget: Equatable, Sendable { case thisMac, mac(String) }
    package enum LibraryAction: Equatable, Sendable {
        case status
        /// Move Library…: the folder chosen (a `Siliconed` folder is made in it unless it is one).
        case move(String)
        /// Move Back to This Mac.
        case home
        /// Open Library…: a folder that already holds one.
        case open(String)
        /// Use This Mac's Library.
        case local
    }

    /// What `start-image` does: say what the rack holds, carry an image (a file, or `i7` of the history) with its strength or the
    /// rack's, set the strength of the one carried, or take it out.
    package enum StartImageAction: Equatable, Sendable {
        case status
        case carry(String, strength: Double?)
        case strength(Double)
        case remove
    }

    /// **Where a launch goes while another image renders**: behind all that waits, right after the image under way, or in its place —
    /// that render stopped.
    package enum Launch: String, CaseIterable, Sendable, Codable { case last, next, now }

    /// What `preset` does; a preset by its name.
    package enum PresetAction: Equatable, Sendable {
        case list, save(String), use(String), rename(String, to: String), remove(String), export(String, to: String), take(String)
    }

    /// What `lab` does. The images are numbered as the bar shows them, from 1.
    package enum LabAction: Equatable, Sendable {
        case status
        /// The text, as typed in the field: the rack's prompt.
        case text(String)
        /// « Generate » clicked, or an item of its menu: what the line holds goes to the queue, at the place said.
        case generate(Launch)
        /// « Rewrite » clicked, stopped, or « Back to Mine ».
        case rewrite(RewriteStep)
        /// « Describe » on an image: the line's by its number, or `i7` of the history.
        case describe(String)
        /// Files, or `i7` of the history: each takes the role a newcomer takes.
        case add([String])
        case role(image: Int, LabInputs.Role)
        case remove(image: Int)

        package enum RewriteStep: Equatable, Sendable { case write, stop, back }

        /// A role as the command names it: `edited`, `reference`, `start`, `end`, `none`.
        package static func role(named word: String) -> LabInputs.Role? {
            switch word.lowercased() {
            case "edited": .edited
            case "reference": .reference
            case "start": .start
            case "end": .end
            case "none": .neutral
            default: nil
            }
        }

        package static func name(_ role: LabInputs.Role) -> String { role == .neutral ? "none" : role.rawValue }
    }

    /// **A knob of the rack, as `bracket` names it** — the ± the bubble opens from. The text's groups have their own bubble, over
    /// the words (`Vary This Word…`), and no name here.
    package enum BracketKnob: Equatable, Sendable {
        case solver
        case guidance
        case seed
        /// The DiT's file.
        case weights
        /// The starting image's strength.
        case start
        /// The LoRA stack's ±: « Compare LoRAs… ».
        case compareLoRAs
        /// One LoRA's strength, by its name in the stack (as `lab` and `status` print it), or its path.
        case lora(String)

        package static func named(_ word: String) -> BracketKnob? {
            switch word.lowercased() {
            case "solver": .solver
            case "guidance": .guidance
            case "seed": .seed
            case "dit": .weights
            case "start", "strength": .start
            case "loras", "compare": .compareLoRAs
            default: nil
            }
        }
    }
    /// `values`: the knob bracketed without its bubble; `nil`, its axis taken away (`off`).
    package enum BracketAction: Equatable, Sendable { case open(BracketKnob), values(BracketKnob, [String]?), close }
    /// The settings the window's line says in words, each opening its own bubble.
    package enum LineWord: String, Equatable, Sendable, CaseIterable { case model, loras, steps, size, seed }
    package enum LinePart: Equatable, Sendable {
        case fold, unfold, write, new, resume, back, word(LineWord)
        package static let names = ["fold", "unfold", "write", "new", "resume", "back"] + LineWord.allCases.map(\.rawValue)
        package static func named(_ word: String) -> LinePart? {
            switch word.lowercased() {
            case "fold": .fold
            case "unfold": .unfold
            case "write": .write
            case "new": .new
            case "resume": .resume
            case "back": .back
            case let w: LineWord(rawValue: w).map(LinePart.word)
            }
        }
    }
    package enum ZoomStep: String, Equatable, Sendable, CaseIterable { case zoomIn = "in", zoomOut = "out", fit, gallery }
    package enum SnapshotAppearance: String, Equatable, Sendable, CaseIterable { case light, dark }

    /// What `settings` opens: a pane.
    package enum SettingsAction: Equatable, Sendable {
        /// `nil`: the pane last shown, as ⌘, opens it.
        case show(SettingsPane?)
    }

    package enum Failure: Error, Equatable, Sendable {
        /// Not the syntax; the associated value is the usage line.
        case usage(String)
        case unknownFlag(String)
        case flagWithoutValue(String)
        /// `(flag, value)`: a value that does not read.
        case badValue(String, String)
    }
}

// MARK: - The panes of Settings

/// **The Settings window's four panes**, in the order of its tabs, by the word `settings` takes — the window draws them
/// (`SettingsWindow.Pane`) from this one list.
package enum SettingsPane: String, CaseIterable, Sendable {
    case general, macs, writer, advanced
}

// MARK: - A Mac by name

/// **Which paired Mac a word names**: its name (case, diacritics and the kind of its spaces aside: macOS writes « Mac mini » with
/// a non-breaking one) or its id. `nil` when none, or when several carry the same
/// name — a name two Macs share is an order the command cannot guess.
package enum MacName {
    package static func match(_ word: String, among macs: [(id: String, name: String)]) -> (id: String, name: String)? {
        func plain(_ name: String) -> String {
            name.split(whereSeparator: \.isWhitespace).joined(separator: " ").folding(options: [.caseInsensitive, .diacriticInsensitive], locale: nil)
        }
        let key = plain(word)
        if let byID = macs.first(where: { $0.id == word }) { return byID }
        let named = macs.filter { plain($0.name) == key }
        return named.count == 1 ? named[0] : nil
    }
}
