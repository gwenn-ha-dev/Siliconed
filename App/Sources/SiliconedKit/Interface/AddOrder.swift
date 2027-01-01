// The arguments of `silicontrol add` and `grid`, read: here, pure, so that the tests read a command line as the app does
// (`silicontrol measure` sends its renders as `add` lines, and a prompt it was given must arrive whole). What the order
// names — a model, a LoRA, an image — is the app's to resolve and judge (`RemoteControl.add`).

import Measurement

/// **`add [flags] "<prompt>" [size] [seed]`**, and `grid`'s, read: the flags first or anywhere, then the prompt, then a size
/// and a seed in any order, each once. A prompt that begins with `--` is written after a lone `--` (`Flags`), the size and
/// the seed after it too.
///
/// **A bare number is a square's side before it is a seed** (`squareSide`): `2048` is 2048 × 2048, as `512` and `1024`
/// always were, and the number after it the seed (`… 2048 11`); a number no side can be (`42`) is the seed. A side seen as a
/// seed queued another render than the one asked, in silence — a video at the default size, for H3.
package struct AddOrder {
    /// `--model`, or the caller's default (`parse`): the app's is the window's model, the one a click would render.
    package var model = ModelCard.of(.default).id
    package var prompt: String?
    package var format: (width: Int, height: Int)?
    /// `21:9@1.5`: a proportion and its megapixels, whose sides wait for the model's multiple (`sized(for:)`).
    package var area: SizeArea?
    package var seed: UInt64?
    package var batch = 1
    package var steps: Int?
    /// `--guidance`: the rack's Guidance (`Request.guidance`); whether the model guides is the app's to judge.
    package var guidance: Double?
    /// `--video-format hevc|h264|prores`: the rack's Video (`Request.videoFormat`), on a model that makes videos.
    package var videoFormat = Movie.Format.hevc
    /// `--seconds N`: the rack's Length (`Request.videoFrames`); whether the model makes videos of it is the app's to judge.
    package var seconds: Int?
    /// `--solver NAME`: the rack's Solver (`Request.solver`); whether it is offered is the app's to judge.
    package var solver = Solver.euler
    /// `--workaround`: the family's (`Request.workaround`), its button's beside « Generate »; whether it is offered is the
    /// app's to judge.
    package var workaround = false
    package var loras: [(name: String, strength: Double)] = []
    /// `--text-encoder`, `--dit`, `--vae`: the file each component is read from, as typed; the library's choice without.
    package var weights: [Component: String] = [:]
    /// The `--ref`, in their order: the first is image 1, the one edited.
    package var references: [String] = []
    /// `--image IMAGE|i7`: the starting image of an img2img (a model with "start_image": true); `--strength`: its strength,
    /// diffusers' (the family's, `StartImage.defaultStrength`, when left out).
    package var image: String?
    package var strength: Double?
    /// `--last-image IMAGE|i7`: the last frame a video ends on (a model with "last_image": true), beside `--image` or alone.
    package var lastImage: String?
    /// `nil`: like the line's « Preview every step » switch.
    package var previews: Bool?
    package var wait = false
    /// `grid --no-sheet`: a series as « Generate » renders it — the cells, the sheet only on `sheet g2`.
    package var sheet = true
    package var folder: String?
    /// `grid`: the axes as typed (`RenderGrid.axis`), and whether `--batch` was given (refused).
    package var x: String?, y: String?
    package var batchGiven = false

    package init() {}

    /// What the command line got wrong; the app says each in its words (`RemoteControl.refusal`).
    package enum Failure: Error, Equatable, Sendable {
        case unknownFlag(String)
        case flagWithoutValue(String)
        /// A flag's value it cannot take: the flag, and the value as typed.
        case badValue(Valued, String)
        case promptMissing
        /// A `P:Q@1K` size: the proportion, or the resolution, it does not know; or one it cannot read at all.
        case unknownRatio(String)
        case unknownResolution(String)
        case unreadableScale(String)
        /// A `WxH` size it cannot read.
        case unreadableFormat(String)
        /// A word after the prompt that is neither a size nor a seed, or a second one of either.
        case extraArgument(String)
        /// A number that is not a seed: negative, or not whole, or past the largest.
        case badSeed(String)
    }

    /// The flags whose value is read here, not only carried: those a value can be refused for.
    package enum Valued: String, Sendable {
        case steps = "--steps", guidance = "--guidance", solver = "--solver", batch = "--batch", lora = "--lora", strength = "--strength"
        case videoFormat = "--video-format", seconds = "--seconds"
    }

    /// The flags of `add` and `grid`, by kind: those that take a value, and the switches.
    package static let valued: Set<String> = ["--model", "--steps", "--guidance", "--solver", "--batch", "--x", "--y", "--lora", "--ref",
                                              "--out", "--image", "--strength", "--last-image", "--video-format", "--seconds", "--text-encoder", "--dit", "--vae"]
    package static let switches: Set<String> = ["--preview", "--no-preview", "--wait", "--no-sheet", "--workaround"]

    /// `--batch`'s range: the line's « N images ».
    package static let batches = 1...8

    /// `--guidance`'s range: the rack's Guidance stepper's, A1111's CFG scale, 1 combining nothing (MOSS-Image's
    /// `u + g·(c − u)`, the only one guided today).
    package static let guidances: ClosedRange<Double> = 1...10

    /// `model`: the model without `--model` — the app passes the window's, so that a command and a click render with the
    /// same; a product's first family otherwise, which may not be installed.
    package static func parse(_ arguments: [String], model: String = ModelCard.of(.default).id) -> Result<AddOrder, Failure> {
        do { return .success(try read(arguments, model: model)) } catch { return .failure(error) }
    }

    private static func read(_ arguments: [String], model: String) throws(Failure) -> AddOrder {
        var d = AddOrder()
        d.model = model
        let flags: Flags
        switch Flags.scan(arguments, valued: valued, switches: switches) {
        case .success(let f): flags = f
        case .failure(.unknownFlag(let a)): throw .unknownFlag(a)
        case .failure(.flagWithoutValue(let a)): throw .flagWithoutValue(a)
        }
        // A flag given twice: its last value, except those that add up (`--lora`, `--ref`).
        if let model = flags.value("--model") { d.model = model }
        if let v = flags.value("--steps") {
            guard let n = Int(v), (1...Request.maximumSteps).contains(n) else { throw .badValue(.steps, v) }
            d.steps = n
        }
        if let v = flags.value("--guidance") {
            guard let g = Double(v.replacingOccurrences(of: ",", with: ".")), guidances.contains(g) else { throw .badValue(.guidance, v) }
            d.guidance = g
        }
        if let v = flags.value("--video-format") {
            guard let format = Movie.Format(rawValue: v.lowercased()) else { throw .badValue(.videoFormat, v) }
            d.videoFormat = format
        }
        if let v = flags.value("--seconds") {
            guard let n = Int(v), n > 0 else { throw .badValue(.seconds, v) }
            d.seconds = n
        }
        if let v = flags.value("--solver") {
            guard let rule = Solver(rawValue: v.lowercased()) else { throw .badValue(.solver, v) }
            d.solver = rule
        }
        if let v = flags.value("--batch") {
            guard let n = Int(v), batches.contains(n) else { throw .badValue(.batch, v) }
            d.batch = n
            d.batchGiven = true
        }
        d.x = flags.value("--x")
        d.y = flags.value("--y")
        for v in flags.values["--lora"] ?? [] {
            // `name:strength` — the last colon separates the strength (a path has none).
            if let colonIndex = v.lastIndex(of: ":"), let f = Double(v[v.index(after: colonIndex)...].replacingOccurrences(of: ",", with: ".")) {
                // `Double` reads « nan » and « inf »: a strength that would make every weight NaN.
                guard f.isFinite else { throw .badValue(.lora, v) }
                d.loras.append((String(v[..<colonIndex]), f))
            } else {
                d.loras.append((v, 1))
            }
        }
        d.weights = Component.named(in: flags)
        d.references = flags.values["--ref"] ?? []
        d.folder = flags.value("--out")
        if let last = flags.last(of: ["--preview", "--no-preview"]) { d.previews = last == "--preview" }
        if flags.has("--wait") { d.wait = true }
        if flags.has("--no-sheet") { d.sheet = false }
        if flags.has("--workaround") { d.workaround = true }
        d.image = flags.value("--image")
        d.lastImage = flags.value("--last-image")
        if let v = flags.value("--strength") {
            guard let s = StartImage.strength(v) else { throw .badValue(.strength, v) }
            d.strength = s
        }
        // A prompt that begins with `--` is written after a lone `--`: everything there is a word.
        let positional = flags.allWords
        guard let prompt = positional.first else { throw .promptMissing }
        d.prompt = prompt
        for p in positional.dropFirst() {
            let sized = d.format != nil || d.area != nil
            if !sized, SizeScales.looksLikeScale(p) {
                // `3:4@2K`: the pixels of the rack's two-scale Size (`SizeScales`), whether or not that Beta option is on;
                // `21:9@1.5`: a proportion and its megapixels. The model's own limits are the app's to judge, with `WxH`'s.
                do {
                    switch try SizeScales.parse(p) {
                    case .cell(let c): d.format = (c.width, c.height)
                    case .area(let a): d.area = a
                    }
                } catch {
                    switch error {
                    case .unknownRatio(let r): throw .unknownRatio(r)
                    case .unknownResolution(let r): throw .unknownResolution(r)
                    case .unreadable: throw .unreadableScale(p)
                    }
                }
            } else if !sized, p.lowercased().contains("x") || p.contains("×") {
                guard let f = Format.parse(p) else { throw .unreadableFormat(p) }
                d.format = (f.width, f.height)
            } else if !sized, let side = Int(p), squareSide(side) {
                d.format = (side, side)
            } else if d.seed == nil, let g = UInt64(p) {
                d.seed = g
            } else if d.seed == nil, Double(p.replacingOccurrences(of: ",", with: ".")) != nil {
                throw .badSeed(p)
            } else {
                throw .extraArgument(p)
            }
        }
        return d
    }

    /// **A number a square can have as its side**: a multiple of 16 the engine draws (`Format`), whatever the model —
    /// whether it draws it is the app's to judge, with every size.
    package static func squareSide(_ n: Int) -> Bool {
        n % 16 == 0 && (Format.minimumSide...Format.maximumSide).contains(n)
    }

    /// **The sides of a `21:9@1.5`, once the model is known**: its family's multiple (`SizeArea.sides`), before anything
    /// reads `format` — the app's size field takes the same sides.
    package mutating func sized(for family: Family) {
        guard let a = area else { return }
        format = a.sides(multiple: Format.multiple(for: family))
        area = nil
    }
}
