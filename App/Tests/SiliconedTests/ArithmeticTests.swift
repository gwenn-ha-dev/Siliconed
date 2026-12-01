import Foundation
import SiliCore
import XCTest
@testable import Siliconed

/// **What a DiT written in Flow computes in** (`Arithmetic.planned`): the format the engine fixes, whatever the switch,
/// which gives the ANE its share alone.
final class ArithmeticTests: XCTestCase {
    /// The switch off: no share, the format the engine's (f16 on a Mac whose GPU runs it faster, the file's elsewhere); on,
    /// a share in f16, none in the file's format yet (`ane-unite-a-bords`).
    func testTheSwitchGivesTheShareNeverTheFormat() {
        for codes in [false, true] {
            let file: Arithmetic = codes ? .compact : .standard
            XCTAssertEqual(Arithmetic.planned(codes: codes, neuralEngine: false, format: .file), file)
            XCTAssertEqual(Arithmetic.planned(codes: codes, neuralEngine: true, format: .file), file)
            XCTAssertEqual(Arithmetic.planned(codes: codes, neuralEngine: false, format: .f16), .shared(codes ? .codes : .half, .gpu))
            XCTAssertNotEqual(Arithmetic.planned(codes: codes, neuralEngine: true, format: .f16).share, .gpu)
            for format: Block.Format in [.file, .f16] {
                XCTAssertEqual(Arithmetic.planned(codes: codes, neuralEngine: false, format: format).format, format)
                XCTAssertEqual(Arithmetic.planned(codes: codes, neuralEngine: true, format: format).format, format)
            }
        }
    }
}
