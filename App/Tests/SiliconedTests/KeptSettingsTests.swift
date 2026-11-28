import XCTest
@testable import Siliconed

/// **The rack's settings kept per model** (`KeptSettings`, issue 21), on a temporary library: kept and read back whole, then
/// each way a file can have changed between two sessions — the model, a LoRA, the solver, the size — read again without a
/// word; and what a Beta switched off hides, kept as it was.
final class KeptSettingsTests: XCTestCase {
    private var root: URL!
    private var library: Library!
    private let krea2 = ModelCard.of(.krea2)

    override func setUp() {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-kept-\(UUID())")
        library = Library(root: root)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: root) }

    private func lora(_ name: String) -> LoRACard {
        LoRACard(path: library.loraFolder(.krea2) + "/\(name).safetensors", rawName: name, target: krea2.id, rank: 16, smallestRank: 16)
    }

    /// Krea 2, a step-distilled LoRA at 4 steps and another switched off, at 1344 × 768: what the rack held is what comes back.
    private var rack: RackSettings {
        RackSettings(loras: [.init(path: lora("turbo4").path, strength: 1, on: true), .init(path: lora("ink").path, strength: 0.6, on: false)],
                     steps: 4, solver: .dpmpp2m, width: 1344, height: 768)
    }

    private func restored(_ kept: KeptSettings, available: [LoRACard]? = nil, offered: [Solver] = Solver.allCases,
                          chooseSteps: Bool = true, negative: Bool = true, card: ModelCard? = nil) -> RackSettings {
        kept.restored(on: card ?? krea2, available: available ?? [lora("turbo4"), lora("ink")], offered: offered,
                      chooseSteps: chooseSteps, negativeStrengths: negative, accepts: { $0 >= 1 })
    }

    func testKeptAndReadBack() throws {
        XCTAssertEqual(library.keptForm(), KeptForm(), "nothing kept yet: the defaults")
        let kept = KeptSettings(rack, keeping: nil, chooseSteps: true, negativeStrengths: false)
        // The LoRAs by their file's name: a library moved to another disk keeps them.
        XCTAssertEqual(kept.loras.map(\.file), ["turbo4.safetensors", "ink.safetensors"])
        try library.keep(KeptForm(model: krea2.id, models: [krea2.id: kept]))
        let back = library.keptForm()
        XCTAssertEqual(back.model, krea2.id)
        XCTAssertEqual(back.models[krea2.id].map { restored($0) }, rack)
        // A file that no longer reads: the defaults, without a word.
        try Data("{".utf8).write(to: URL(fileURLWithPath: library.keptSettingsFile))
        XCTAssertEqual(library.keptForm(), KeptForm())
    }

    /// The last model reopens only if it renders: all its files there, and its license accepted.
    func testAModelGoneOrNotReady() {
        let form = KeptForm(model: krea2.id)
        XCTAssertEqual(form.reopened(ready: [krea2.id], accepted: { _ in true }), krea2.id)
        XCTAssertNil(form.reopened(ready: [], accepted: { _ in true }), "uninstalled")
        XCTAssertNil(form.reopened(ready: [krea2.id], accepted: { _ in false }), "its license not accepted")
        XCTAssertNil(KeptForm().reopened(ready: [krea2.id], accepted: { _ in true }), "nothing kept")
    }

    /// A LoRA gone is left out; the others stay, in their order.
    func testALoRAGone() {
        let kept = KeptSettings(rack, keeping: nil, chooseSteps: true, negativeStrengths: false)
        let r = restored(kept, available: [lora("ink")])
        XCTAssertEqual(r.loras, [.init(path: lora("ink").path, strength: 0.6, on: false)])
        XCTAssertEqual(r.steps, 4)
        XCTAssertEqual(restored(kept, available: []).loras, [])
    }

    /// A solver no longer offered (More Solvers off): Euler.
    func testASolverNoLongerOffered() {
        let kept = KeptSettings(rack, keeping: nil, chooseSteps: true, negativeStrengths: false)
        XCTAssertEqual(restored(kept).solver, .dpmpp2m)
        XCTAssertEqual(restored(kept, offered: [.euler]).solver, .euler)
    }

    /// A size the model refuses, or a cell of the table it is not made for: its first size.
    func testASizeRefused() {
        var big = rack; big.width = 4096; big.height = 4096
        let first = krea2.formats[0]
        let r = restored(KeptSettings(big, keeping: nil, chooseSteps: true, negativeStrengths: false))
        XCTAssertEqual([r.width, r.height], [first.width, first.height], "4K is H3-Image's, not Krea 2's")
        // 1920 × 816 (21:9 at 1.5 MP in multiples of 16) is no multiple of 32: Qwen-Image 2.1 refuses it.
        let qwen = ModelCard.of(.qwenImage21)
        var wide = rack; wide.width = 1920; wide.height = 816
        let q = restored(KeptSettings(wide, keeping: nil, chooseSteps: true, negativeStrengths: false), card: qwen)
        XCTAssertEqual([q.width, q.height], [qwen.formats[0].width, qwen.formats[0].height])
        XCTAssertEqual(restored(KeptSettings(wide, keeping: nil, chooseSteps: true, negativeStrengths: false)).width, 1920, "Krea 2 takes it")
    }

    /// **What a Beta switched off hides is kept as it was**: the steps without Choose Steps (the rack shows the recipe's), a
    /// negative strength without Negative LoRA Strengths (the rack shows it at 0); they come back once the switch is on.
    func testWhatABetaHidesIsKept() {
        var slider = rack; slider.loras[1].strength = -0.8
        let before = KeptSettings(slider, keeping: nil, chooseSteps: true, negativeStrengths: true)
        // Both switches off: the rack shows the recipe's steps and a strength of 0.
        var shown = restored(before, chooseSteps: false, negative: false)
        XCTAssertEqual(shown.steps, krea2.defaultSteps)
        XCTAssertEqual(shown.loras[1].strength, 0)
        let after = KeptSettings(shown, keeping: before, chooseSteps: false, negativeStrengths: false)
        XCTAssertEqual(after.steps, 4)
        XCTAssertEqual(after.loras[1].strength, -0.8)
        // On again: they come back.
        shown = restored(after)
        XCTAssertEqual(shown.steps, 4)
        XCTAssertEqual(shown.loras[1].strength, -0.8)
        // Steps the model has no schedule for: its recipe's.
        XCTAssertEqual(after.restored(on: krea2, available: [], offered: [.euler], chooseSteps: true, negativeStrengths: true,
                                      accepts: { $0 == 8 }).steps, krea2.defaultSteps)
    }
}
