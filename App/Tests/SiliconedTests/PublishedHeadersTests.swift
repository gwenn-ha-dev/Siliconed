@testable import SiliCore
import XCTest
@testable import SiliconedKit

/// **What the import makes of published files, on their headers alone**: each file of the folder `SILICONED_HEADERS` (a
/// header, then a hole up to the file's size: its values are zeros) recognized, and what its family reads opened as a
/// render opens it. Told line by line, nothing asserted but that a file recognized opens whole; skipped without the folder.
final class PublishedHeadersTests: XCTestCase {
    func testWhatPublishedFilesAreTakenFor() async throws {
        guard let folder = ProcessInfo.processInfo.environment["SILICONED_HEADERS"] else { throw XCTSkip("SILICONED_HEADERS: no folder") }
        for name in try FileManager.default.contentsOfDirectory(atPath: folder).sorted() where WeightsFile.isWeights(name) {
            let path = folder + "/" + name
            do {
                let (kind, family) = try await ModelImport.recognize(path, sha256: "")
                var said = "\(kind) of \(family.rawValue), \(WeightFormat.read(at: path)?.label ?? "no format")"
                if kind == .model || kind == .text {
                    let file = kind == .text ? try SafeTensors.coded(path)
                        : try MapWeights.dit(path, marker: XCTUnwrap(family.traits.manifest.dit?.codes), of: XCTUnwrap(family.traits.manifest.dit?.graph))
                    let read = ModelImport.tensors(of: family, kind == .text ? .text : .dit)
                    let missing = read.filter { file.tensors[$0.key].map { ["I8", "F32", "BF16"].contains($0.dtype) } != true }.keys.sorted()
                    XCTAssertEqual(missing, [], name)
                    said += ", \(read.keys.filter { file.tensors[$0]?.dtype == "I8" }.count) of \(read.count) in int8"
                }
                print("HEADER \(name): \(said)")
            } catch { print("HEADER \(name): REFUSED \(error)") }
        }
    }
}
