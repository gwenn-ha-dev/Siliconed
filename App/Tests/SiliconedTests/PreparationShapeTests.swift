import SiliconedKit
import Testing

@Suite struct PreparationShapeTests {
    private let form = PreparationShape(model: "anima", width: 1024, height: 1024, loras: ["a"], neuralEngine: true, start: false,
                                        end: false, references: [], budget: nil, catalog: 1, file: "int8")

    /// A longer film is another preparation: its functions are its frames'.
    @Test func aLongerVideoIsAnotherShape() {
        var longer = form
        longer.frames = 243
        #expect(longer != form && longer.series(comparedLoRAs: ["b"], files: []).allSatisfy { $0.frames == 243 })
    }

    @Test func aSeriesPreparesEachLoRAItCompares() {
        let shapes = form.series(comparedLoRAs: ["", "b", "a", "c", "b"], files: [])
        #expect(shapes.map(\.loras) == [["a"], ["a", "b"], ["a", "c"]])
        #expect(shapes.first == form)
    }

    @Test func aSeriesCrossesLoRAsAndFiles() {
        let shapes = form.series(comparedLoRAs: ["b"], files: ["int8", "bf16"])
        #expect(shapes.map { $0.loras.count } == [1, 1, 2, 2])
        #expect(shapes.map(\.file) == ["int8", "bf16", "int8", "bf16"])
        #expect(form.series(comparedLoRAs: [], files: []) == [form])
    }

    @Test func aChoiceMadeDuringARenderWaitsForIt() {
        var other = form
        other.width = 2048
        let known: Set = [form]
        #expect(PreparationWait.of([other], known: known, rendering: true, queued: 0) == .image)
        #expect(PreparationWait.of([other], known: known, rendering: true, queued: 2) == .queue)
        // Nothing renders: it is being prepared now, and the light says it.
        #expect(PreparationWait.of([other], known: known, rendering: false, queued: 0) == nil)
        // Back to a shape already asked for: nothing waits.
        #expect(PreparationWait.of([form], known: known, rendering: true, queued: 0) == nil)
    }
}
