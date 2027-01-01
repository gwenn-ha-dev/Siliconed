import XCTest
@testable import SiliconedKit

/// **A scheduler that shifts its σ by the picture's size**: the pipeline's input σ and its shift, against the values the
/// reading tools' Python gives for them (`shift_mu` in float64, `shifted` in float32), to the bit.
final class ShiftedScheduleTests: XCTestCase {
    private static let inputs: [Int: [Float]] = [1: [1], 3: [1, 0.75, 0.25], 8: [1, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125]]

    private static func shift(_ type: String, terminal: String, maxSeq: Int, maxShift: Double, multiple: Int, rounding: String) -> String {
        #"{"type": "\#(type)", "terminal": \#(terminal), "base_seq": 256, "max_seq": \#(maxSeq), "base_shift": 0.5, "#
            + #""max_shift": \#(maxShift), "pixels": 16, "multiple": \#(multiple), "rounding": "\#(rounding)"}"#
    }
    private static let exponential = shift("exponential", terminal: "null", maxSeq: 6400, maxShift: 1.15, multiple: 16, rounding: "up")
    private static let stretched = shift("exponential", terminal: "0.02", maxSeq: 8192, maxShift: 0.9, multiple: 32, rounding: "down")
    private static let linear = shift("linear", terminal: "0.1", maxSeq: 4096, maxShift: 1.15, multiple: 16, rounding: "down")

    /// FLUX.2's law, `mu` by the picture's tokens and the number of steps.
    private static let bySteps = #"{"type": "exponential", "terminal": null, "few_steps": 10, "few_slope": 8.73809524e-05, "few_base": 1.89833333, "#
        + #""many_steps": 200, "many_slope": 0.00016927, "many_base": 0.45666666, "beyond": 4300, "pixels": 16, "multiple": 16, "rounding": "down"}"#

    private static func pipeline(_ scheduler: String) throws -> PublishedPipeline {
        let none = #"{"combination": "none", "negated": false, "passes": "none", "order": ["conditional"], "skipped": []}"#
        let json = #"{"repo": "test/shifted", "revision": "0", "timesteps": "sigma*train", "train_timesteps": 1000, "time": "t", "#
            + scheduler + #", "streams": {}, "given": {}, "guidance": {"without": \#(none), "with": \#(none)}, "#
            + #""template": {"prefix": "", "suffix": "", "appended": "", "dropped": 0, "empty": ""}, "defaults": {}}"#
        return try JSONDecoder().decode(PublishedPipeline.self, from: Data(json.utf8))
    }

    private static func shifted(_ law: String) throws -> PublishedPipeline {
        // A single σ has no terminal stretch (0 / 0): such a count has no table.
        let held = law.contains(#""terminal": null"#) ? inputs : inputs.filter { $0.key > 1 }
        let tables = held.map { "\"\($0.key)\": \($0.value)" }.joined(separator: ", ")
        return try pipeline(#""sigmas_in": {\#(tables)}, "shift": \#(law)"#)
    }

    func testTheWalkIsThePythonsToTheBit() throws {
        let cases: [(String, Int, Int, Int, [UInt32])] = [
            (Self.exponential, 1, 1024, 1024, [0x3f800000, 0x00000000]),
            (Self.exponential, 3, 512, 768, [0x3f800000, 0x3f5994d2, 0x3ec5bfad, 0x00000000]),
            (Self.exponential, 8, 1000, 1400, [0x3f800000, 0x3f73ebb2, 0x3f657bb5, 0x3f53ec1b, 0x3f3e19f4, 0x3f2241a4, 0x3efafc93, 0x3e956be6, 0x00000000]),
            (Self.exponential, 8, 1024, 1024, [0x3f800000, 0x3f7207b8, 0x3f619d4f, 0x3f4e0c97, 0x3f3654d9, 0x3f18fb84, 0x3ee7740a, 0x3e85be0d, 0x00000000]),
            (Self.stretched, 3, 1328, 1328, [0x3f800000, 0x3f47b9b8, 0x3ca3d700, 0x00000000]),
            (Self.stretched, 8, 520, 776, [0x3f800000, 0x3f686a7a, 0x3f4dfb2a, 0x3f302536, 0x3f0e3512, 0x3ece844e, 0x3e6866d4, 0x3ca3d700, 0x00000000]),
            (Self.stretched, 8, 1024, 1024, [0x3f800000, 0x3f6a808c, 0x3f51ee85, 0x3f359454, 0x3f147fc9, 0x3edacd38, 0x3e79e944, 0x3ca3d700, 0x00000000]),
            (Self.linear, 3, 512, 512, [0x3f800000, 0x3f1f88f2, 0x3dccccd0, 0x00000000]),
            (Self.linear, 8, 2048, 2048, [0x3f800000, 0x3f71bd11, 0x3f608084, 0x3f4b4050, 0x3f306616, 0x3f0d64ce, 0x3ebbb7ba, 0x3dccccd0, 0x00000000]),
        ]
        for (law, steps, height, width, bits) in cases {
            let walk = try Self.shifted(law).walk(steps: steps, height: height, width: width)
            XCTAssertEqual(walk.map(\.bitPattern), bits, "\(steps) steps, \(height)×\(width), \(law)")
        }
    }

    /// The same table at another number of steps is another shift; past `beyond` tokens (1000 × 1400, 1536²), the line of
    /// `many` alone.
    func testTheLawByStepsIsThePythonsToTheBit() throws {
        let four: [Float] = [1, 0.75, 0.5, 0.25]
        let p = try Self.pipeline(#""sigmas_in": {"4": \#(four), "8": \#(Self.inputs[8]!)}, "shift": \#(Self.bySteps)"#)
        let cases: [(Int, Int, Int, [UInt32])] = [
            (4, 512, 768, [0x3f800000, 0x3f75b519, 0x3f636b9b, 0x3f39e917, 0x00000000]),
            (4, 1024, 1024, [0x3f800000, 0x3f77a67b, 0x3f687c1f, 0x3f446737, 0x00000000]),
            (4, 1000, 1400, [0x3f800000, 0x3f6c010c, 0x3f4c1e06, 0x3f113ea5, 0x00000000]),
            (4, 1536, 1536, [0x3f800000, 0x3f751feb, 0x3f61edd1, 0x3f36f2e7, 0x00000000]),
            (8, 1024, 1024, [0x3f800000, 0x3f7c44d8, 0x3f7775cb, 0x3f71071c, 0x3f67fb95, 0x3f5a53d5, 0x3f4354eb, 0x3f146e37, 0x00000000]),
        ]
        for (steps, height, width, bits) in cases {
            XCTAssertEqual(try p.walk(steps: steps, height: height, width: width).map(\.bitPattern), bits, "\(steps) steps, \(height)×\(width)")
        }
        let mixed = String(Self.bySteps.dropLast()) + #", "base_seq": 256}"#
        XCTAssertThrowsError(try Self.pipeline(#""sigmas_in": {"4": \#(four)}, "shift": \#(mixed)"#), "two laws at once")
    }

    func testItsStepsAreItsInputsAndItHasNoTable() throws {
        let p = try Self.shifted(Self.exponential)
        XCTAssertEqual(p.asked(steps: 8), 8)
        XCTAssertNil(p.asked(steps: 2))
        XCTAssertNil(p.sigmas(steps: 2, height: 1024, width: 1024))
        XCTAssertTrue(p.startsAtNoise(steps: 8))
        XCTAssertThrowsError(try p.tabled(steps: 8), "its σ depend on the size")
    }

    /// What is not one table, or one table and one shift of that form, is refused: an operation skipped would be another walk.
    func testAnythingElseIsRefused() {
        let table = #""sigmas": {"1": [1.0, 0.0]}"#, inputs = #""sigmas_in": {"1": [1.0]}"#
        let extra = String(Self.exponential.dropLast()) + #", "karras": true}"#
        let refused = [
            inputs,
            #""shift": \#(Self.exponential)"#,
            table + #", "shift": \#(Self.exponential)"#,
            table + ", " + inputs + #", "shift": \#(Self.exponential)"#,
            inputs + #", "shift": \#(extra)"#,
            inputs + #", "shift": \#(Self.shift("cubic", terminal: "null", maxSeq: 6400, maxShift: 1.15, multiple: 16, rounding: "up"))"#,
            inputs + #", "shift": \#(Self.shift("linear", terminal: "null", maxSeq: 256, maxShift: 1.15, multiple: 16, rounding: "up"))"#,
            inputs + #", "shift": \#(Self.stretched)"#,  // a single σ has no terminal stretch
            #""sigmas_in": {"2": [1.0, 0.0]}, "shift": \#(Self.exponential)"#,
        ]
        for scheduler in refused { XCTAssertThrowsError(try Self.pipeline(scheduler), scheduler) }
        XCTAssertNoThrow(try Self.pipeline(table))
    }

    /// The pipelines shipped read a table: one walk at every size.
    /// **A logit-normal schedule's σ** (Ideogram 4.6), against the reading tools' Python in float64, rounded once: between its two
    /// bounds, neither 1 nor 0; the time told is `1 − σ`, in bf16.
    func testTheLogitNormalWalkIsThePythons() throws {
        let p = try PublishedPipeline.named("ideogram-ai/Ideogram-4.6-dev")
        for (steps, height, width, head, tail) in [
            (12, 1024, 1024, [0.9998766, 0.9910606, 0.9775393], [0.18017487, 0.00055277866]),
            (4, 768, 1344, [0.9998766, 0.9573131, 0.83098674], [0.51874983, 0.00055277866]),
            (50, 2048, 2048, [0.9998766, 0.99859184, 0.9972191], [0.064296834, 0.00055277866]),
        ] as [(Int, Int, Int, [Float], [Float])] {
            let walk = try p.walk(steps: steps, height: height, width: width)
            XCTAssertEqual(walk.count, steps + 1)
            XCTAssertEqual(Array(walk.prefix(3)), head)
            XCTAssertEqual(Array(walk.suffix(2)), tail)
            XCTAssertEqual(walk, walk.sorted(by: >))
        }
        XCTAssertEqual(p.asked(steps: 12), 12)
        XCTAssertTrue(p.startsAtNoise(steps: 12), "a hair under 1, and the pipeline's own noise")
        XCTAssertThrowsError(try p.tabled(steps: 12), "its σ depend on the size")
    }

    func testAShippedPipelineWalksItsTableAtEverySize() throws {
        for family in Family.allCases where family.drawnPipeline.shipsATable {
            let module = family.drawnDenoiser, p = module.pipeline
            for steps in module.scheduledSteps {
                let table = try p.tabled(steps: steps)
                for (height, width) in [(256, 256), (512, 768), (2048, 2048)] {
                    XCTAssertEqual(p.sigmas(steps: steps, height: height, width: width)?.map(\.bitPattern), table.map(\.bitPattern), module.model)
                }
            }
        }
    }
}

private extension PublishedPipeline {
    /// Its σ are the same at every size (`tabled`).
    var shipsATable: Bool { (try? tabled(steps: schedule.steps.keys.sorted().last ?? 0)) != nil }
}
