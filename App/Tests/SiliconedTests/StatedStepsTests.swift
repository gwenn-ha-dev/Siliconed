import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **A distilled LoRA switched on brings its steps**, whatever count the line held; off, the model's come back unless one was chosen since.
@MainActor struct StatedStepsTests {
    private static let turbo = "loras/h3/minimax_h3_fl2v_turbo_4step_v1.2_768p.safetensors"

    private func onH3() -> AppState {
        let app = AppState(library: MirrorStateTests.library())
        app.identifier = "h3"
        #expect(app.card?.defaultSteps == 49)
        return app
    }

    @Test func aCountLeftFromBeforeGivesWayToTheTurbo() {
        let app = onH3()
        app.steps = 8
        app.loras = [LoRASlot(path: Self.turbo)]
        #expect(app.steps == 4)
        app.loras[0].on = false
        #expect(app.steps == 49)
    }

    @Test func aCountChosenUnderTheTurboStays() {
        let app = onH3()
        app.loras = [LoRASlot(path: Self.turbo)]
        app.steps = 6
        app.loras[0].strength = 0.8
        #expect(app.steps == 6)
        app.loras = []
        #expect(app.steps == 6)
    }
}
