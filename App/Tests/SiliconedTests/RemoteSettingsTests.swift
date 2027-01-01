import XCTest
@testable import SiliconedKit

/// **The decisions behind `silicontrol set`**, without an app: its arguments, and the Beta options' names.
final class RemoteSettingsTests: XCTestCase {
    // ── set ────────────────────────────────────────────────────────────────────────────────

    func testSetRefusesWhatItDoesNotKnow() {
        for bad in [["volume", "on"], ["volume"], []] {
            guard case .failure(.usage) = SetOrder.parse(bad) else { return XCTFail("\(bad)") }
        }
    }

    func testSetReadsTheBetaOptions() throws {
        XCTAssertEqual(try SetOrder.parse(["beta"]).get(), .betaList)
        XCTAssertEqual(try SetOrder.parse(["beta", "size-scales", "on"]).get(), .beta(.sizeScales, on: true))
        XCTAssertEqual(try SetOrder.parse(["beta", "size-in-two-scales", "off"]).get(), .beta(.sizeScales, on: false), "the setting's own name")
        XCTAssertEqual(try SetOrder.parse(["beta", "Negative-LoRA-Strengths", "on"]).get(), .beta(.negativeLoRA, on: true))
        XCTAssertEqual(SetOrder.parse(["beta", "dark-mode", "on"]), .failure(.unknownBeta("dark-mode")))
        guard case .failure(.usage) = SetOrder.parse(["beta", "size-scales"]) else { return XCTFail() }
        guard case .failure(.usage) = SetOrder.parse(["beta", "size-scales", "1"]) else { return XCTFail() }
    }

    func testSetReadsSaveEveryImage() throws {
        // Save Every Image To…: a folder turns it on, `off` turns it off, alone it is read; `./off` is a folder.
        XCTAssertEqual(try SetOrder.parse(["save-images"]).get(), .saveImagesState)
        XCTAssertEqual(try SetOrder.parse(["save-images", "off"]).get(), .saveImages(folder: nil))
        XCTAssertEqual(try SetOrder.parse(["save-images", "~/Pictures/Siliconed"]).get(), .saveImages(folder: "~/Pictures/Siliconed"))
        XCTAssertEqual(try SetOrder.parse(["save-images", "./off"]).get(), .saveImages(folder: "./off"))
        guard case .failure(.usage) = SetOrder.parse(["save-images", "on", "~/Pictures"]) else { return XCTFail() }
    }

    /// **`set` takes no flag**: a word of two dashes is refused by name, never read as a folder; a folder whose name begins with
    /// `--` goes after a lone `--`.
    func testSetRefusesAFlagAndTakesAFolderAfterTheSeparator() throws {
        XCTAssertEqual(SetOrder.parse(["save-images", "--x"]), .failure(.unknownFlag("--x")))
        XCTAssertEqual(SetOrder.parse(["--updates"]), .failure(.unknownFlag("--updates")))
        XCTAssertEqual(SetOrder.parse(["updates", "on", "--now"]), .failure(.unknownFlag("--now")))
        XCTAssertEqual(try SetOrder.parse(["save-images", "--", "--x"]).get(), .saveImages(folder: "--x"))
        XCTAssertEqual(try SetOrder.parse(["--", "updates", "off"]).get(), .toggle(.updates, on: false))
    }

    /// Every subcommand of `set` is read here, its own usage on a mistake, all of them for an unknown one.
    func testSetReadsTheSwitchesAndTheMemory() throws {
        for toggle in SetOrder.Toggle.allCases {
            XCTAssertEqual(try SetOrder.parse([toggle.rawValue]).get(), .toggle(toggle, on: nil))
            XCTAssertEqual(try SetOrder.parse([toggle.rawValue, "on"]).get(), .toggle(toggle, on: true))
            XCTAssertEqual(try SetOrder.parse([toggle.rawValue, "off"]).get(), .toggle(toggle, on: false))
            XCTAssertEqual(SetOrder.parse([toggle.rawValue, "yes"]), .failure(.usage("set \(toggle.rawValue) [on|off]")))
        }
        XCTAssertEqual(try SetOrder.parse(["memory"]).get(), .memory(nil))
        XCTAssertEqual(try SetOrder.parse(["memory", "default"]).get(), .memory(.standard))
        XCTAssertEqual(try SetOrder.parse(["memory", "12.5"]).get(), .memory(.gigabytes(12.5)))
        for bad in [["memory", "nan"], ["memory", "-4"], ["memory", "12", "GB"]] {
            XCTAssertEqual(SetOrder.parse(bad), .failure(.usage("set memory [GB|default]")), "\(bad)")
        }
        for c in Component.allCases {
            XCTAssertEqual(try SetOrder.parse([c.argument]).get(), .weights(c, file: nil))
            XCTAssertEqual(try SetOrder.parse([c.argument, "int8"]).get(), .weights(c, file: "int8"))
            XCTAssertEqual(SetOrder.parse([c.argument, "a", "b"]), .failure(.usage("set \(c.argument) [FILE]")))
        }
        XCTAssertEqual(try AddOrder.parse(["--vae", "my_vae", "--text-encoder", "bf16", "a cat"]).get().weights, [.vae: "my_vae", .text: "bf16"])
        XCTAssertEqual(SetOrder.parse(["volume"]), .failure(.usage(SetOrder.usage)))
        XCTAssertEqual(SetOrder.usages.map(\.name), ["beta", "neural-engine", "save-images", "updates", "memory", "preview", "debug-live", "short-prompts", "assistant", "text-encoder", "dit", "vae",
                                                      "model", "steps", "guidance", "size", "seed", "images", "solver", "lora"])
        for k in SetOrder.Knob.allCases { XCTAssertEqual(try SetOrder.parse([k.rawValue]).get(), .knob(k, nil)) }
    }

    /// The line's settings: each value within its control's bounds, the usage otherwise.
    func testSetReadsTheLine() throws {
        for (words, order) in [(["model", "anima"], SetOrder.knob(.model, .word("anima"))), (["steps", "12"], .knob(.steps, .count(12))),
                               (["steps", "default"], .knob(.steps, .standard)), (["guidance", "2,5"], .knob(.guidance, .scale(2.5))),
                               (["size", "3:4@2K"], .knob(.size, .word("3:4@2K"))), (["seed", "7"], .knob(.seed, .seed(7))),
                               (["seed", "random"], .knob(.seed, .next(.random))), (["seed", "same"], .knob(.seed, .next(.same))),
                               (["images", "4"], .knob(.images, .count(4))),
                               (["solver", "UniPC"], .knob(.solver, .solver(.unipc))), (["lora"], .lora(nil, nil)),
                               (["lora", "ink", "0.8"], .lora("ink", .strength(0.8))), (["lora", "ink", "off"], .lora("ink", .on(false))),
                               (["lora", "ink", "remove"], .lora("ink", .remove))] {
            XCTAssertEqual(try SetOrder.parse(words).get(), order, "\(words)")
        }
        for bad in [["steps", "0"], ["steps", "random"], ["guidance", "0.5"], ["guidance", "nan"], ["seed", "-1"], ["seed", "default"],
                    ["images", "9"], ["solver", "heun"], ["size", "1024", "1024"], ["lora", "ink"], ["lora", "ink", "inf"]] {
            XCTAssertEqual(SetOrder.parse(bad), .failure(.usage(SetOrder.usage(of: bad[0]))), "\(bad)")
        }
    }

    /// The four options of Settings › Advanced › Beta, no more: a fifth has to be added here, in the app's `AppState.beta`
    /// (a `switch` the compiler checks) and in the help.
    func testTheBetaOptionsAreTheSettings() {
        XCTAssertEqual(BetaOption.allCases.map(\.rawValue), ["size-scales", "negative-lora"])
        XCTAssertEqual(BetaOption.allCases.map(\.key), ["size_scales", "negative_lora"])
        XCTAssertEqual(BetaOption.names, "size-scales, negative-lora")
        XCTAssertNil(BetaOption(argument: "more-solvers"), "the solvers and the steps are the line's, always")
    }

}
