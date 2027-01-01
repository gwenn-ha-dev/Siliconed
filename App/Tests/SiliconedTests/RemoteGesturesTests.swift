import XCTest
@testable import SiliconedKit

/// **The decisions behind the gestures `silicontrol` takes from the window**, without an app: the arguments, the name of a cell, a crop's frame,
/// the `--yes` guard, and which paired Mac a word names.
final class RemoteGesturesTests: XCTestCase {
    private func parse(_ command: String, _ arguments: [String]) -> GestureOrder? {
        if case .success(let order) = GestureOrder.parse(command, arguments) { return order }
        return nil
    }

    // ── The Prompt Lab ─────────────────────────────────────────────────────────────────────

    /// `lab`: what it holds, images in, a role by its word, an image out — numbered from 1.
    func testTheLabReadsItsGesturesAndItsRoles() {
        XCTAssertEqual(parse("lab", []), .lab(.status))
        // The settings unfold by `line`, not `lab`.
        XCTAssertNil(parse("lab", ["open"]))
        XCTAssertEqual(parse("lab", ["text", "a red fox"]), .lab(.text("a red fox")))
        XCTAssertEqual(parse("lab", ["generate"]), .lab(.generate(.last)))
        XCTAssertEqual(parse("lab", ["generate", "next"]), .lab(.generate(.next)))
        XCTAssertEqual(parse("lab", ["generate", "now"]), .lab(.generate(.now)))
        XCTAssertEqual(GestureOrder.parse("lab", ["generate", "later"]), .failure(.badValue("launch", "later")))
        // A word refused is answered with those that are taken.
        for what in ["pane", "knob", "place", "information", "launch", "step", "role"] { XCTAssertFalse(GestureOrder.accepted(what).isEmpty, what) }
        XCTAssertEqual(parse("lab", ["rewrite"]), .lab(.rewrite(.write)))
        XCTAssertEqual(parse("lab", ["rewrite", "stop"]), .lab(.rewrite(.stop)))
        XCTAssertEqual(parse("lab", ["rewrite", "back"]), .lab(.rewrite(.back)))
        XCTAssertEqual(GestureOrder.parse("lab", ["rewrite", "write"]), .failure(.badValue("rewrite", "write")))
        XCTAssertEqual(parse("lab", ["describe", "2"]), .lab(.describe("2")))
        XCTAssertEqual(parse("lab", ["describe", "i7"]), .lab(.describe("i7")))
        XCTAssertEqual(GestureOrder.parse("lab", ["describe", "a.jpg"]), .failure(.badValue("image", "a.jpg")))
        XCTAssertEqual(parse("lab", ["add", "a.jpg", "i7"]), .lab(.add(["a.jpg", "i7"])))
        XCTAssertEqual(parse("lab", ["role", "2", "reference"]), .lab(.role(image: 2, .reference)))
        XCTAssertEqual(parse("lab", ["role", "1", "none"]), .lab(.role(image: 1, .neutral)))
        XCTAssertEqual(parse("lab", ["role", "1", "Start"]), .lab(.role(image: 1, .start)))
        XCTAssertEqual(parse("lab", ["remove", "3"]), .lab(.remove(image: 3)))
        // Each role's word reads back as itself.
        for role in LabInputs.Role.allCases {
            XCTAssertEqual(GestureOrder.LabAction.role(named: GestureOrder.LabAction.name(role)), role)
        }
        XCTAssertEqual(GestureOrder.parse("lab", ["role", "0", "edited"]), .failure(.badValue("image", "0")))
        XCTAssertEqual(GestureOrder.parse("lab", ["role", "1", "neutral"]), .failure(.badValue("role", "neutral")))
        XCTAssertEqual(GestureOrder.parse("lab", ["remove", "x"]), .failure(.badValue("image", "x")))
        for arguments in [["add"], ["open", "now"], ["role", "1"], ["remove"], ["fold"]] {
            XCTAssertEqual(GestureOrder.parse("lab", arguments), .failure(.usage(GestureOrder.usage("lab"))), "\(arguments)")
        }
        XCTAssertEqual(GestureOrder.parse("lab", ["--yes"]), .failure(.unknownFlag("--yes")))
    }

    // ── The Settings window ────────────────────────────────────────────────────────────────

    /// `settings [PANE]`: Settings on a pane, the one last shown without it.
    func testSettingsOpensOnAPane() {
        XCTAssertEqual(parse("settings", []), .settings(.show(nil)))
        for pane in SettingsPane.allCases { XCTAssertEqual(parse("settings", [pane.rawValue]), .settings(.show(pane))) }
        XCTAssertEqual(parse("settings", ["Macs"]), .settings(.show(.macs)))
        XCTAssertEqual(SettingsPane.allCases.map(\.rawValue), ["general", "macs", "writer", "advanced"])
        XCTAssertEqual(GestureOrder.parse("settings", ["prompt-lab"]), .failure(.badValue("pane", "prompt-lab")))
        XCTAssertEqual(GestureOrder.parse("settings", ["lab"]), .failure(.badValue("pane", "lab")))
        let line = GestureOrder.usage("settings")
        for arguments in [["general", "rewrite"], ["macs", "advanced"]] {
            XCTAssertEqual(GestureOrder.parse("settings", arguments), .failure(.usage(line)), "\(arguments)")
        }
        XCTAssertEqual(GestureOrder.parse("settings", ["--for", "krea2"]), .failure(.unknownFlag("--for")))
        XCTAssertEqual(GestureOrder.parse("settings", ["--wait"]), .failure(.unknownFlag("--wait")))
        XCTAssertTrue(GestureOrder.verbs.contains("settings"))
    }

    // ── A knob's bubble, the rack's scroll ─────────────────────────────────────────────────

    /// `bracket KNOB` opens a knob's bubble by its word, `bracket lora NAME` one LoRA's, `bracket close` closes it; `line` its settings.
    func testBracketNamesAKnobAndRackAPlace() {
        for (word, knob) in [("Solver", GestureOrder.BracketKnob.solver), ("guidance", .guidance), ("dit", .weights), ("start", .start),
                             ("loras", .compareLoRAs)] {
            XCTAssertEqual(parse("bracket", [word]), .bracket(.open(knob)), word)
        }
        XCTAssertEqual(parse("bracket", ["lora", "incase"]), .bracket(.open(.lora("incase"))))
        XCTAssertEqual(parse("bracket", ["close"]), .bracket(.close))
        XCTAssertEqual(parse("bracket", ["guidance", "2,3,4"]), .bracket(.values(.guidance, ["2", "3", "4"])))
        XCTAssertEqual(parse("bracket", ["lora", "ink", "0.4,0.8"]), .bracket(.values(.lora("ink"), ["0.4", "0.8"])))
        XCTAssertEqual(parse("bracket", ["solver", "off"]), .bracket(.values(.solver, nil)))
        XCTAssertEqual(GestureOrder.parse("bracket", ["steps"]), .failure(.badValue("knob", "steps")))
        XCTAssertEqual(parse("bracket", ["seed", "7,8,42"]), .bracket(.values(.seed, ["7", "8", "42"])))
        XCTAssertEqual(GestureOrder.parse("bracket", ["detail"]), .failure(.badValue("knob", "detail")), "Detail is retired")
        let line = GestureOrder.usage("bracket")
        for arguments in [[], ["lora"], ["guidance", "2", "3"], ["solver", "euler,"], ["close", "now"], ["lora", "a", "0.4", "0.8"]] {
            XCTAssertEqual(GestureOrder.parse("bracket", arguments), .failure(.usage(line)), "\(arguments)")
        }
        XCTAssertEqual(parse("line", ["fold"]), .line(.fold))
        XCTAssertEqual(parse("line", ["Unfold"]), .line(.unfold))
        for word in GestureOrder.LineWord.allCases { XCTAssertEqual(parse("line", [word.rawValue]), .line(.word(word))) }
        XCTAssertEqual(GestureOrder.parse("line", ["vae"]), .failure(.badValue("place", "vae")))
        XCTAssertEqual(GestureOrder.parse("line", []), .failure(.usage(GestureOrder.usage("line"))))
        // View › Zoom In, Zoom Out, Zoom to Fit.
        XCTAssertEqual(parse("gesture", ["click", "10", "20", "--double", "--command"]),
                       .hand(.click(.init(10, 20), count: 2, right: false), .init(command: true), window: nil))
        XCTAssertEqual(parse("gesture", ["scroll", "10", "20", "0", "-300", "--window", "2"]), .hand(.scroll(.init(10, 20), dx: 0, dy: -300), .init(), window: "2"))
        XCTAssertEqual(parse("gesture", ["pinch", "10", "20", "0.5"]), .hand(.pinch(.init(10, 20), scale: 0.5, held: false), .init(), window: nil))
        XCTAssertEqual(parse("gesture", ["key", "Escape"]), .hand(.key("escape"), .init(), window: nil))
        for bad in [[], ["click", "10"], ["pinch", "1", "2", "0"], ["key", "nokey"], ["drag", "1", "2", "3", "x"], ["watch", "61"], ["scroll", "1", "2", "3", "4", "--double"],
                    ["scroll", "1", "2", "0", "3e9"], ["scroll", "1", "2", "-1e300", "0"], ["click", "1e300", "2"]] {
            XCTAssertEqual(GestureOrder.parse("gesture", bad), .failure(.usage(GestureOrder.usage("gesture"))), "\(bad)")
        }
        XCTAssertEqual(parse("zoom", ["in"]), .zoom(.zoomIn))
        XCTAssertEqual(parse("information", ["on"]), .information(true))
        XCTAssertEqual(parse("compare", ["i7", "i8"]), .compare(["i7", "i8"]))
        XCTAssertEqual(parse("compare", ["Off"]), .compare(nil))
        for bad in [[], ["i7"], ["i1", "i2", "i3", "i4", "i5"]] {
            XCTAssertEqual(GestureOrder.parse("compare", bad), .failure(.usage(GestureOrder.usage("compare"))), "\(bad)")
        }
        XCTAssertEqual(parse("preset", []), .preset(.list))
        XCTAssertEqual(parse("preset", ["save", "Night sky"]), .preset(.save("Night sky")))
        XCTAssertEqual(parse("preset", ["rename", "Night", "Day"]), .preset(.rename("Night", to: "Day")))
        XCTAssertEqual(parse("preset", ["export", "Night", "n.siliconedpreset"]), .preset(.export("Night", to: "n.siliconedpreset")))
        XCTAssertEqual(parse("preset", ["import", "n.siliconedpreset"]), .preset(.take("n.siliconedpreset")))
        XCTAssertNil(parse("preset", ["save"]))
        XCTAssertNil(parse("preset", ["Night"]))
        XCTAssertEqual(parse("information", ["Off"]), .information(false))
        XCTAssertEqual(GestureOrder.parse("information", ["over"]), .failure(.badValue("information", "over")))
        XCTAssertEqual(parse("zoom", ["Out"]), .zoom(.zoomOut))
        XCTAssertEqual(parse("zoom", ["fit"]), .zoom(.fit))
        XCTAssertEqual(parse("zoom", ["gallery"]), .zoom(.gallery))
        XCTAssertEqual(GestureOrder.parse("zoom", ["100"]), .failure(.badValue("step", "100")))
        for arguments in [[], ["in", "in"]] {
            XCTAssertEqual(GestureOrder.parse("zoom", arguments), .failure(.usage(GestureOrder.usage("zoom"))), "\(arguments)")
        }
        XCTAssertTrue(GestureOrder.verbs.isSuperset(of: ["bracket", "line"]))
    }

    /// `snapshot FILE.png` draws the main window; `--window` names another, `--appearance` the appearance it is drawn in.
    func testSnapshotTakesAFileAWindowAndAnAppearance() {
        XCTAssertEqual(parse("snapshot", ["w.png"]), .snapshot(file: "w.png", window: nil, appearance: nil))
        XCTAssertEqual(parse("snapshot", ["--window", "Prompt Lab", "w.png", "--appearance", "Light"]),
                       .snapshot(file: "w.png", window: "Prompt Lab", appearance: .light))
        XCTAssertEqual(parse("snapshot", ["w.png", "--window", "3"]), .snapshot(file: "w.png", window: "3", appearance: nil))
        XCTAssertEqual(GestureOrder.parse("snapshot", ["w.png", "--appearance", "sepia"]), .failure(.badValue("--appearance", "sepia")))
        for arguments in [[], ["a.png", "b.png"]] {
            XCTAssertEqual(GestureOrder.parse("snapshot", arguments), .failure(.usage(GestureOrder.usage("snapshot"))), "\(arguments)")
        }
        XCTAssertEqual(GestureOrder.parse("snapshot", ["w.png", "--window"]), .failure(.flagWithoutValue("--window")))
        XCTAssertTrue(GestureOrder.verbs.contains("snapshot"))
    }

    // ── Naming a cell ──────────────────────────────────────────────────────────────────────

    func testACellIsAGridAndARank() {
        XCTAssertEqual(CellName.name(grid: 2, cell: 3), "g2c3")
        XCTAssertFalse(GestureOrder.verbs.contains("finish"), "a cell is a finished image: nothing left to finish")
        XCTAssertEqual(parse("sheet", ["g2", "out"]), .sheet(grid: 2, to: "out"))
        XCTAssertEqual(GestureOrder.parse("sheet", ["t2", "out"]), .failure(.badValue("grid", "t2")))
        XCTAssertNil(parse("sheet", ["g2"]))
    }

    // ── A crop ─────────────────────────────────────────────────────────────────────────────

    func testCropArguments() {
        XCTAssertEqual(parse("crop", ["i7", "--box", "10,20,600,700"]), .crop(image: "i7", .box(Crop.Box(x: 10, y: 20, width: 600, height: 700))))
        XCTAssertEqual(parse("crop", ["--ratio", "4:5", "i7"]), .crop(image: "i7", .ratio(Crop.Ratio(4, 5))))
        XCTAssertEqual(GestureOrder.parse("crop", ["i7", "--box", "1,2,3"]), .failure(.badValue("--box", "1,2,3")))
        XCTAssertEqual(GestureOrder.parse("crop", ["i7", "--ratio", "4x5"]), .failure(.badValue("--ratio", "4x5")))
        XCTAssertEqual(GestureOrder.parse("crop", ["i7", "--ratio"]), .failure(.flagWithoutValue("--ratio")))
        // One frame, one image.
        for arguments in [["i7"], ["--box", "0,0,512,512"], ["i7", "--box", "0,0,512,512", "--ratio", "1:1"], ["i7", "i8", "--ratio", "1:1"]] {
            guard case .failure(.usage) = GestureOrder.parse("crop", arguments) else { return XCTFail("\(arguments)") }
        }
    }

    /// A value of a list refused by the words it may be: every word the parser reads for it, named in its refusal.
    func testABadWordIsRefusedWithTheWordsAccepted() {
        for (what, word) in [("pane", "general"), ("place", "fold"), ("step", "in"), ("role", "edited"),
                             ("--appearance", "dark")] {
            XCTAssertTrue(GestureOrder.accepted(what).contains(word), what)
        }
        XCTAssertTrue(GestureOrder.accepted("knob").allSatisfy { GestureOrder.BracketKnob.named($0) != nil || $0.hasPrefix("lora ") })
        XCTAssertTrue(GestureOrder.accepted("role").allSatisfy { GestureOrder.LabAction.role(named: $0) != nil })
        XCTAssertEqual(GestureOrder.accepted("--box"), [])
    }

    func testACropFollowsTheEditorsFrame() {
        let box = CropSpec.box(Crop.Box(x: 100, y: 0, width: 1024, height: 1024))
        XCTAssertEqual(try box.resolve(width: 1216, height: 1024).get(), Crop.Box(x: 100, y: 0, width: 1024, height: 1024))
        // Outside the image, under the floor, the whole image: the editor offers none of them.
        XCTAssertEqual(CropSpec.box(Crop.Box(x: 300, y: 0, width: 1024, height: 1024)).resolve(width: 1216, height: 1024), .failure(.outside))
        XCTAssertEqual(CropSpec.box(Crop.Box(x: -1, y: 0, width: 600, height: 600)).resolve(width: 1216, height: 1024), .failure(.outside))
        XCTAssertEqual(CropSpec.box(Crop.Box(x: 0, y: 0, width: 511, height: 600)).resolve(width: 1216, height: 1024),
                       .failure(.belowFloor(minimum: Format.minimumSide)))
        // An empty or negative frame is too small, wherever it sits — not a frame that leaves the image.
        for empty in [Crop.Box(x: 0, y: 0, width: 0, height: 0), Crop.Box(x: 900, y: 900, width: -5, height: 600)] {
            XCTAssertEqual(CropSpec.box(empty).resolve(width: 1216, height: 1024), .failure(.belowFloor(minimum: Format.minimumSide)))
        }
        XCTAssertEqual(CropSpec.box(Crop.Box(x: 0, y: 0, width: 1216, height: 1024)).resolve(width: 1216, height: 1024), .failure(.whole))
        // A 512² image has nothing to give.
        XCTAssertEqual(CropSpec.box(Crop.Box(x: 0, y: 0, width: 512, height: 512)).resolve(width: 512, height: 512),
                       .failure(.cannotCrop(minimum: Format.minimumSide)))
    }

    func testAProportionIsTheLargestCenteredFrame() throws {
        // A 1216 × 1024 image holds a square of 1024 in its middle, and a 4:5 as high as the grain of 4:5 allows: exact, so 816 × 1020.
        let square = try CropSpec.ratio(Crop.Ratio(1, 1)).resolve(width: 1216, height: 1024).get()
        XCTAssertEqual(square, Crop.Box(x: 96, y: 0, width: 1024, height: 1024))
        let portrait = try CropSpec.ratio(Crop.Ratio(4, 5)).resolve(width: 1216, height: 1024).get()
        XCTAssertEqual(portrait.height, 1020)
        XCTAssertEqual(portrait.width * 5, portrait.height * 4)
        XCTAssertEqual(portrait.x, (1216 - portrait.width) / 2)
        // The image's own proportion is no crop; one the image cannot hold at 512 is refused.
        XCTAssertEqual(CropSpec.ratio(Crop.Ratio(1216, 1024)).resolve(width: 1216, height: 1024), .failure(.whole))
        XCTAssertEqual(CropSpec.ratio(Crop.Ratio(16, 1)).resolve(width: 1216, height: 1024), .failure(.unsupportedRatio))
    }

    // ── The history ────────────────────────────────────────────────────────────────────────

    func testHistoryOrders() {
        XCTAssertEqual(parse("remove", ["i7", "i8"]), .remove(["i7", "i8"]))
        XCTAssertEqual(GestureOrder.parse("remove", []), .failure(.usage("remove <i7> [i8 …] · remove <g2>")))
        XCTAssertEqual(parse("star", ["i7", "i8"]), .star(["i7", "i8"], on: true))
        XCTAssertEqual(parse("star", ["i7", "--off"]), .star(["i7"], on: false))
        XCTAssertEqual(parse("star", ["only"]), .filterStars(true))
        XCTAssertEqual(parse("star", ["all"]), .filterStars(false))
        for wrong in [[], ["only", "--off"]] { XCTAssertEqual(GestureOrder.parse("star", wrong), .failure(.usage("star <i7> [i8 …] [--off] · star only|all"))) }
        XCTAssertEqual(parse("undo", []), .undo(redo: false))
        XCTAssertEqual(parse("undo", ["--redo"]), .undo(redo: true))
        XCTAssertEqual(GestureOrder.parse("undo", ["i7"]), .failure(.usage("undo [--redo]")))
        XCTAssertEqual(parse("again", ["i7"]), .again("i7"))
        XCTAssertEqual(parse("again", ["~/out/a.png"]), .again("~/out/a.png"))
        XCTAssertEqual(parse("reuse", ["i7"]), .reuse("i7"))
        XCTAssertEqual(GestureOrder.parse("again", ["i7", "i8"]), .failure(.usage("again <i7|file.png>")))
        XCTAssertEqual(GestureOrder.parse("again", ["--hard", "i7"]), .failure(.unknownFlag("--hard")))
        // A word of two dashes is a flag, wherever it is and whatever follows; a path that begins with them goes after `--`.
        XCTAssertEqual(GestureOrder.parse("reuse", ["--my file.png"]), .failure(.unknownFlag("--my file.png")))
        XCTAssertEqual(parse("reuse", ["--", "--my file.png"]), .reuse("--my file.png"))
    }

    /// A series' tile from the terminal: `remove g2` is « Remove Series from History », `reuse g2` begins a new series with its recipe. A series is
    /// removed alone, never beside images; a cell (`g2c3`) is not a series, and an image's name or a file stays what it was.
    func testASeriesIsRemovedOrReusedByItsName() {
        XCTAssertEqual(parse("remove", ["g2"]), .removeSeries(grid: 2))
        XCTAssertEqual(parse("reuse", ["g0"]), .reuseSeries(grid: 0))
        let line = GestureOrder.usage("remove")
        XCTAssertEqual(GestureOrder.parse("remove", ["g2", "i7"]), .failure(.usage(line)))
        XCTAssertEqual(GestureOrder.parse("remove", ["i7", "g2"]), .failure(.usage(line)))
        XCTAssertEqual(GestureOrder.parse("remove", ["g2", "g3"]), .failure(.usage(line)))
        XCTAssertEqual(parse("remove", ["g2c3"]), .remove(["g2c3"]))
        XCTAssertEqual(parse("reuse", ["g-1"]), .reuse("g-1"))
        XCTAssertEqual(parse("reuse", ["grid.png"]), .reuse("grid.png"))
        XCTAssertEqual(GestureOrder.parse("reuse", ["g2", "g3"]), .failure(.usage(GestureOrder.usage("reuse"))))
        XCTAssertEqual(GestureOrder.parse("remove", ["g2", "--yes"]), .failure(.unknownFlag("--yes")))
    }

    // ── What destroys: --yes ───────────────────────────────────────────────────────────────

    func testOnlyYesMakesAnUninstallAct() {
        XCTAssertEqual(parse("uninstall", ["z-image"]), .uninstall(.model("z-image", stack: nil), confirmed: false))
        XCTAssertEqual(parse("uninstall", ["z-image", "--yes"]), .uninstall(.model("z-image", stack: nil), confirmed: true))
        // One version of the family: named as typed, judged by the app against what is installed.
        XCTAssertEqual(parse("uninstall", ["z-image", "--stack", "int8"]), .uninstall(.model("z-image", stack: "int8"), confirmed: false))
        XCTAssertEqual(parse("uninstall", ["--yes", "--stack", "float", "anima"]), .uninstall(.model("anima", stack: "float"), confirmed: true))
        XCTAssertEqual(parse("uninstall", ["downloads"]), .uninstall(.downloads, confirmed: false))
        XCTAssertEqual(parse("uninstall", ["downloads", "--yes"]), .uninstall(.downloads, confirmed: true))
        // « Free… »: the files of version 0.21, guarded the same way.
        XCTAssertEqual(parse("uninstall", ["legacy"]), .uninstall(.legacy, confirmed: false))
        XCTAssertEqual(parse("uninstall", ["--yes", "legacy"]), .uninstall(.legacy, confirmed: true))
        for arguments in [[], ["a", "b"], ["downloads", "--stack", "int8"], ["legacy", "--stack", "float"], ["legacy", "downloads"]] {
            guard case .failure(.usage) = GestureOrder.parse("uninstall", arguments) else { return XCTFail("\(arguments)") }
        }
        XCTAssertEqual(GestureOrder.parse("uninstall", ["z-image", "--stack"]), .failure(.flagWithoutValue("--stack")))
    }

    func testTheLibraryMovesOnlyWithYes() {
        XCTAssertEqual(parse("library", []), .library(.status, confirmed: false))
        XCTAssertEqual(parse("library", ["move", "/Volumes/Disk"]), .library(.move("/Volumes/Disk"), confirmed: false))
        XCTAssertEqual(parse("library", ["move", "/Volumes/Disk", "--yes"]), .library(.move("/Volumes/Disk"), confirmed: true))
        XCTAssertEqual(parse("library", ["home"]), .library(.home, confirmed: false))
        XCTAssertEqual(parse("library", ["--yes", "home"]), .library(.home, confirmed: true))
        XCTAssertEqual(parse("library", ["open", "/Volumes/Disk/Siliconed"]), .library(.open("/Volumes/Disk/Siliconed"), confirmed: false))
        XCTAssertEqual(parse("library", ["local"]), .library(.local, confirmed: false))
        // Nothing moves in `open` and `local`: `--yes` is not theirs, and nothing is silently ignored.
        XCTAssertEqual(GestureOrder.parse("library", ["local", "--yes"]), .failure(.unknownFlag("--yes")))
        XCTAssertEqual(GestureOrder.parse("library", ["open", "/x", "--yes"]), .failure(.unknownFlag("--yes")))
        XCTAssertEqual(GestureOrder.parse("library", ["move"]), .failure(.usage(GestureOrder.usage("library"))))
        XCTAssertEqual(GestureOrder.parse("remove", ["i7", "--yes"]), .failure(.unknownFlag("--yes")))
        XCTAssertTrue(GestureOrder.takesYes("uninstall", ["x"]))
        XCTAssertFalse(GestureOrder.takesYes("library", ["status"]))
    }

    // ── Models, Macs ───────────────────────────────────────────────────────────────────────

    func testComputeAndMacs() {
        XCTAssertEqual(parse("compute", ["This"]), .compute(.thisMac))
        XCTAssertEqual(parse("compute", ["Mac mini"]), .compute(.mac("Mac mini")))
        XCTAssertEqual(parse("macs", []), .macs(.list))
        XCTAssertEqual(parse("macs", ["connect", "mini"]), .macs(.connect("mini")))
        XCTAssertEqual(parse("macs", ["disconnect", "mini"]), .macs(.disconnect("mini")))
        XCTAssertEqual(GestureOrder.parse("macs", ["pair", "mini"]), .failure(.usage(GestureOrder.usage("macs"))))
        // Every verb the parser knows has a usage line of its own.
        for verb in GestureOrder.verbs { XCTAssertTrue(GestureOrder.usage(verb).hasPrefix(verb), verb) }
    }

    func testAMacIsNamedByItsNameOrItsID() {
        let macs = [(id: "A1", name: "Mac mini"), (id: "B2", name: "Mac Studio de Léa"), (id: "C3", name: "Mac mini 2"), (id: "D4", name: "Dup"), (id: "E5", name: "dup")]
        XCTAssertEqual(MacName.match("mac mini", among: macs)?.id, "A1")
        XCTAssertEqual(MacName.match("mac studio de lea", among: macs)?.id, "B2")
        XCTAssertEqual(MacName.match("C3", among: macs)?.id, "C3")
        XCTAssertNil(MacName.match("mini", among: macs))
        // The name macOS gives, typed with the keyboard's space.
        XCTAssertEqual(MacName.match("Mac mini de Lea", among: [(id: "F6", name: "Mac\u{a0}mini de Léa")])?.id, "F6")
        // Two Macs of one name: the command cannot guess; the id names one.
        XCTAssertNil(MacName.match("dup", among: macs))
        XCTAssertEqual(MacName.match("E5", among: macs)?.id, "E5")
    }
}
