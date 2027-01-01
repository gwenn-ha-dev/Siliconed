// A gesture's command line read into its `GestureOrder`: the verbs, their usage lines, the `--yes` guard.

import Measurement

extension GestureOrder {
    /// **The words a value of the parser's `badValue` may be**, by what it names (`"pane"`, `"knob"`…): what its refusal
    /// lists instead of naming the value's kind in English. Empty for a value that is not a word of a list (a number, a box).
    package static func accepted(_ what: String) -> [String] {
        switch what {
        case "pane": SettingsPane.allCases.map(\.rawValue)
        case "knob": ["solver", "guidance", "seed", "dit", "start", "loras", "lora NAME"]
        case "place": LinePart.names
        case "information": ["on", "off"]
        case "launch": Launch.allCases.map(\.rawValue)
        case "rewrite": ["stop", "back"]
        case "step": ZoomStep.allCases.map(\.rawValue)
        case "role": ["edited", "reference", "start", "end", "none"]
        case "--appearance": SnapshotAppearance.allCases.map(\.rawValue)
        default: []
        }
    }

    package static let verbs: Set<String> = ["remove", "star", "undo", "again", "reuse", "crop", "sheet", "uninstall",
                                             "macs", "compute", "library", "start-image", "lab", "settings", "bracket", "line", "preset", "zoom", "information", "compare", "gesture", "snapshot"]

    package static func usage(_ command: String) -> String {
        switch command {
        case "remove": "remove <i7> [i8 …] · remove <g2>"
        case "star": "star <i7> [i8 …] [--off] · star only|all"
        case "undo": "undo [--redo]"
        case "again": "again <i7|file.png>"
        case "reuse": "reuse <i7|g2|t3|file.png>"
        case "crop": "crop <i7> --box X,Y,W,H | --ratio P:Q"
        case "sheet": "sheet <g2> <file.png|folder>"
        case "uninstall": "uninstall <model-id> [--stack float|int8] [--yes] · uninstall downloads|legacy [--yes]"
        case "macs": "macs [connect|disconnect NAME]"
        case "compute": "compute <NAME|this>"
        case "start-image": "start-image [<image|i7>] [--strength 0.65] · start-image --remove"
        case "lab": "lab text <text> · lab generate [last|next|now] · lab rewrite [stop|back] · lab describe <n|i7> · lab add <image|i7> … · lab role <n> edited|reference|start|end|none · lab remove <n>"
        case "settings": "settings [general|macs|writer|advanced]"
        case "bracket": "bracket solver|guidance|seed|dit|start|loras [VALUES|off] · bracket lora <name> [VALUES|off] · bracket close"
        case "line": "line fold|unfold|write|new|resume|back|model|loras|steps|size|seed"
        case "preset": "preset · preset save|use|remove NAME · preset rename NAME NEW · preset export NAME FILE · preset import FILE"
        case "zoom": "zoom in|out|fit|gallery"
        case "information": "information on|off"
        case "compare": "compare <i7> <i8> [i9 i10] · compare off"
        case "gesture": HandGesture.usage
        case "snapshot": "snapshot <file.png> [--window WORD|N] [--appearance light|dark]"
        default: "library [move DIR|home|open DIR|local] [--yes]"
        }
    }

    /// **The guard**: `--yes` is the only thing that makes a destructive command act; without it the app says what it would do.
    /// Only the commands that take it accept it — to the others it is an unknown flag, never silently ignored.
    package static func takesYes(_ command: String, _ arguments: [String]) -> Bool {
        switch command {
        case "uninstall": true
        case "library": ["move", "home"].contains(arguments.first { !$0.hasPrefix("--") })
        default: false
        }
    }

    package static func parse(_ command: String, _ arguments: [String]) -> Result<GestureOrder, Failure> {
        let line = usage(command)
        let valued: Set<String> = switch command {
        case "crop": ["--box", "--ratio"]
        case "start-image": ["--strength"]
        case "uninstall": ["--stack"]
        case "snapshot": ["--window", "--appearance"]
        case "gesture": ["--window"]
        default: []
        }
        var switches: Set<String> = switch command {
        case "undo": ["--redo"]
        case "star": ["--off"]
        case "start-image": ["--remove"]
        case "gesture": HandGesture.switches
        default: []
        }
        if takesYes(command, arguments) { switches.insert("--yes") }
        let flags: Flags
        switch Flags.scan(arguments, valued: valued, switches: switches) {
        case .success(let f): flags = f
        case .failure(.unknownFlag(let a)): return .failure(.unknownFlag(a))
        case .failure(.flagWithoutValue(let a)): return .failure(.flagWithoutValue(a))
        }
        // A valued flag is given once.
        guard flags.values.values.allSatisfy({ $0.count == 1 }) else { return .failure(.usage(line)) }
        let words = flags.allWords, yes = flags.has("--yes")
        var values = flags.values.compactMapValues(\.last)
        for s in flags.switches where s != "--yes" { values[s] = "" }
        func one() -> String? { words.count == 1 ? words[0] : nil }
        /// `g2`: a series of the session, as the answers name it.
        func grid(_ word: String) -> Int? { word.first == "g" ? Int(word.dropFirst()).flatMap { $0 >= 0 ? $0 : nil } : nil }

        switch command {
        case "remove":
            // A series is removed alone: its line's gesture, not a selection of images.
            if let n = words.lazy.compactMap(grid).first { return words.count == 1 ? .success(.removeSeries(grid: n)) : .failure(.usage(line)) }
            return words.isEmpty ? .failure(.usage(line)) : .success(.remove(words))
        case "star":
            let off = values["--off"] != nil
            if let word = one(), ["only", "all"].contains(word) { return off ? .failure(.usage(line)) : .success(.filterStars(word == "only")) }
            return words.isEmpty ? .failure(.usage(line)) : .success(.star(words, on: !off))
        case "undo":
            return words.isEmpty ? .success(.undo(redo: values["--redo"] != nil)) : .failure(.usage(line))
        case "again": return one().map { .success(.again($0)) } ?? .failure(.usage(line))
        case "reuse":
            guard let word = one() else { return .failure(.usage(line)) }
            return .success(grid(word).map { .reuseSeries(grid: $0) } ?? .reuse(word))
        case "crop":
            guard let image = one(), values.count == 1 else { return .failure(.usage(line)) }
            if let v = values["--box"] {
                let n = v.split(separator: ",", omittingEmptySubsequences: false).map { Int($0.trimmingCharacters(in: .whitespaces)) }
                guard n.count == 4, !n.contains(where: { $0 == nil }) else { return .failure(.badValue("--box", v)) }
                return .success(.crop(image: image, .box(Crop.Box(x: n[0]!, y: n[1]!, width: n[2]!, height: n[3]!))))
            }
            let v = values["--ratio"] ?? ""
            let sides = v.split(separator: ":", omittingEmptySubsequences: false).map { Int($0) }
            // Bounded as a side is: the crop's products of a side and a ratio trap on overflow.
            guard sides.count == 2, let w = sides[0], let h = sides[1], (1...Format.maximumSide).contains(w), (1...Format.maximumSide).contains(h)
            else { return .failure(.badValue("--ratio", v)) }
            return .success(.crop(image: image, .ratio(Crop.Ratio(w, h))))
        case "sheet":
            guard words.count == 2 else { return .failure(.usage(line)) }
            guard let n = grid(words[0]) else { return .failure(.badValue("grid", words[0])) }
            return .success(.sheet(grid: n, to: words[1]))
        case "uninstall":
            let stack = values["--stack"]
            if words == ["downloads"], stack == nil { return .success(.uninstall(.downloads, confirmed: yes)) }
            if words == ["legacy"], stack == nil { return .success(.uninstall(.legacy, confirmed: yes)) }
            if words.count == 1, !["downloads", "legacy"].contains(words[0]) { return .success(.uninstall(.model(words[0], stack: stack), confirmed: yes)) }
            return .failure(.usage(line))
        case "macs":
            if words.isEmpty { return .success(.macs(.list)) }
            guard words.count == 2, ["connect", "disconnect"].contains(words[0]) else { return .failure(.usage(line)) }
            return .success(.macs(words[0] == "connect" ? .connect(words[1]) : .disconnect(words[1])))
        case "compute":
            guard let word = one() else { return .failure(.usage(line)) }
            return .success(.compute(word.lowercased() == "this" ? .thisMac : .mac(word)))
        case "start-image":
            var strength: Double?
            if let v = values["--strength"] {
                guard let s = StartImage.strength(v) else { return .failure(.badValue("--strength", v)) }
                strength = s
            }
            if values["--remove"] != nil {
                return words.isEmpty && strength == nil ? .success(.startImage(.remove)) : .failure(.usage(line))
            }
            switch (words.count, strength) {
            case (0, nil): return .success(.startImage(.status))
            case (0, let s?): return .success(.startImage(.strength(s)))
            case (1, let s): return .success(.startImage(.carry(words[0], strength: s)))
            default: return .failure(.usage(line))
            }
        case "lab":
            let rest = Array(words.dropFirst())
            func number(_ word: String) -> Int? { Int(word).flatMap { $0 >= 1 ? $0 : nil } }
            switch words.first {
            case nil: return .success(.lab(.status))
            case "text"?: return rest.count == 1 ? .success(.lab(.text(rest[0]))) : .failure(.usage(line))
            case "generate"?: 
                guard rest.count <= 1 else { return .failure(.usage(line)) }
                guard let place = rest.first else { return .success(.lab(.generate(.last))) }
                return Launch(rawValue: place).map { .success(.lab(.generate($0))) } ?? .failure(.badValue("launch", place))
            case "rewrite"?:
                guard rest.count <= 1 else { return .failure(.usage(line)) }
                guard let step = rest.first else { return .success(.lab(.rewrite(.write))) }
                return step == "stop" ? .success(.lab(.rewrite(.stop))) : step == "back" ? .success(.lab(.rewrite(.back))) : .failure(.badValue("rewrite", step))
            case "describe"?:
                guard rest.count == 1 else { return .failure(.usage(line)) }
                guard number(rest[0]) != nil || rest[0].first == "i" && number(String(rest[0].dropFirst())) != nil else { return .failure(.badValue("image", rest[0])) }
                return .success(.lab(.describe(rest[0])))
            case "add"?: return rest.isEmpty ? .failure(.usage(line)) : .success(.lab(.add(rest)))
            case "role"?:
                guard rest.count == 2 else { return .failure(.usage(line)) }
                guard let n = number(rest[0]) else { return .failure(.badValue("image", rest[0])) }
                guard let role = LabAction.role(named: rest[1]) else { return .failure(.badValue("role", rest[1])) }
                return .success(.lab(.role(image: n, role)))
            case "remove"?:
                guard rest.count == 1 else { return .failure(.usage(line)) }
                return number(rest[0]).map { .success(.lab(.remove(image: $0))) } ?? .failure(.badValue("image", rest[0]))
            default: return .failure(.usage(line))
            }
        case "settings":
            guard words.count <= 1 else { return .failure(.usage(line)) }
            var pane: SettingsPane?
            if let word = words.first {
                guard let p = SettingsPane(rawValue: word.lowercased()) else { return .failure(.badValue("pane", word)) }
                pane = p
            }
            return .success(.settings(.show(pane)))
        case "bracket":
            switch words.first?.lowercased() {
            case "close"?: return words.count == 1 ? .success(.bracket(.close)) : .failure(.usage(line))
            case let w?:
                let named = w == "lora" ? 2 : 1
                guard words.count >= named, words.count <= named + 1 else { return .failure(.usage(line)) }
                guard let knob = w == "lora" ? .lora(words[1]) : BracketKnob.named(w) else { return .failure(.badValue("knob", words[0])) }
                guard words.count > named else { return .success(.bracket(.open(knob))) }
                let values = words[named].split(separator: ",", omittingEmptySubsequences: false).map(String.init)
                guard !values.contains("") else { return .failure(.usage(line)) }
                return .success(.bracket(.values(knob, values == ["off"] ? nil : values)))
            case nil: return .failure(.usage(line))
            }
        case "line":
            guard words.count == 1 else { return .failure(.usage(line)) }
            return LinePart.named(words[0]).map { .success(.line($0)) } ?? .failure(.badValue("place", words[0]))
        case "preset":
            let rest = Array(words.dropFirst())
            switch (words.first, rest.count) {
            case (nil, _): return .success(.preset(.list))
            case ("save"?, 1): return .success(.preset(.save(rest[0])))
            case ("use"?, 1): return .success(.preset(.use(rest[0])))
            case ("remove"?, 1): return .success(.preset(.remove(rest[0])))
            case ("rename"?, 2): return .success(.preset(.rename(rest[0], to: rest[1])))
            case ("export"?, 2): return .success(.preset(.export(rest[0], to: rest[1])))
            case ("import"?, 1): return .success(.preset(.take(rest[0])))
            default: return .failure(.usage(line))
            }
        case "zoom":
            guard words.count == 1 else { return .failure(.usage(line)) }
            return ZoomStep(rawValue: words[0].lowercased()).map { .success(.zoom($0)) } ?? .failure(.badValue("step", words[0]))
        case "compare":
            if words.count == 1, words[0].lowercased() == "off" { return .success(.compare(nil)) }
            return (2...4).contains(words.count) ? .success(.compare(words)) : .failure(.usage(line))
        case "information":
            guard words.count == 1 else { return .failure(.usage(line)) }
            switch words[0].lowercased() {
            case "on": return .success(.information(true))
            case "off": return .success(.information(false))
            default: return .failure(.badValue("information", words[0]))
            }
        case "gesture":
            guard let gesture = HandGesture.parse(words, double: values["--double"] != nil, right: values["--right"] != nil,
                                                  hold: values["--hold"] != nil) else { return .failure(.usage(line)) }
            let held = HandGesture.Held(command: values["--command"] != nil, shift: values["--shift"] != nil,
                                        option: values["--option"] != nil, control: values["--control"] != nil)
            return .success(.hand(gesture, held, window: values["--window"]))
        case "snapshot":
            guard let file = one() else { return .failure(.usage(line)) }
            var appearance: SnapshotAppearance?
            if let word = values["--appearance"] {
                guard let a = SnapshotAppearance(rawValue: word.lowercased()) else { return .failure(.badValue("--appearance", word)) }
                appearance = a
            }
            return .success(.snapshot(file: file, window: values["--window"], appearance: appearance))
        default:
            switch words.first {
            case nil: return .success(.library(.status, confirmed: false))
            case "move"?: return words.count == 2 ? .success(.library(.move(words[1]), confirmed: yes)) : .failure(.usage(line))
            case "home"?: return words.count == 1 ? .success(.library(.home, confirmed: yes)) : .failure(.usage(line))
            case "open"?: return words.count == 2 ? .success(.library(.open(words[1]), confirmed: false)) : .failure(.usage(line))
            case "local"?: return words.count == 1 ? .success(.library(.local, confirmed: false)) : .failure(.usage(line))
            default: return .failure(.usage(line))
            }
        }
    }
}
