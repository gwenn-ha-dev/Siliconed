import Foundation
import SiliCore
import XCTest
@testable import SiliconedKit

/// **What a DiT written in Flow computes in** (`Arithmetic.planned`): the format the engine fixes, whatever the switch,
/// which gives the ANE its share alone.
final class ArithmeticTests: XCTestCase {
    /// The switch off: no share, the format the engine's (f16 on a Mac whose GPU runs it faster, the file's elsewhere); on,
    /// a share in either format (in the file's, the ANE beside the GPU: `Block.Declaration.beside`).
    func testTheSwitchGivesTheShareNeverTheFormat() {
        for codes in [false, true] {
            XCTAssertEqual(Arithmetic.planned(codes: codes, neuralEngine: false, format: .file), .file(codes: codes, .gpu))
            XCTAssertNotEqual(Arithmetic.planned(codes: codes, neuralEngine: true, format: .file).share, .gpu)
            XCTAssertEqual(Arithmetic.planned(codes: codes, neuralEngine: false, format: .f16), .shared(codes ? .codes : .half, .gpu))
            XCTAssertNotEqual(Arithmetic.planned(codes: codes, neuralEngine: true, format: .f16).share, .gpu)
            for format: Block.Format in [.file, .f16] {
                XCTAssertEqual(Arithmetic.planned(codes: codes, neuralEngine: false, format: format).format, format)
                XCTAssertEqual(Arithmetic.planned(codes: codes, neuralEngine: true, format: format).format, format)
            }
        }
    }
}
