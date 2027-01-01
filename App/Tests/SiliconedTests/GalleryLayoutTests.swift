import XCTest
@testable import SiliconedKit

final class GalleryLayoutTests: XCTestCase {
    private let shapes = (0..<100).map { CGSize(width: [832.0, 1216, 1024][$0 % 3], height: [1216.0, 832, 1024][$0 % 3]) }

    func testRowsKeepOneHeightAndStayInside() {
        let layout = GalleryLayout(shapes: shapes, width: 1000, side: 190)
        XCTAssertEqual(layout.frames.count, 100)
        for (a, b) in zip(layout.frames, layout.frames.dropFirst()) {
            XCTAssertEqual(a.height, 190)
            XCTAssertLessThanOrEqual(b.maxX, 976)
            XCTAssertTrue(b.minY == a.minY ? b.minX >= a.maxX : b.minX == 24 && b.minY == a.maxY + 12)
        }
        XCTAssertEqual(layout.height, layout.frames.last?.maxY)
        // One wider than the window still stands, alone on its row.
        XCTAssertEqual(GalleryLayout(shapes: [CGSize(width: 9, height: 1), CGSize(width: 1, height: 1)], width: 200, side: 190).frames[1].minX, 24)
    }

    func testWhatIsInSightIsFoundAsByLookingAtAll() {
        let layout = GalleryLayout(shapes: shapes, width: 1000, side: 190)
        for (top, bottom) in [(0.0, 100.0), (195, 201), (300, 900), (-50, 0), (99_999, 100_000), (0, 100_000)] {
            let all = layout.frames.indices.filter { layout.frames[$0].maxY > top && layout.frames[$0].minY < bottom }
            XCTAssertEqual(Array(layout.shown(from: top, to: bottom)), all, "\(top) \(bottom)")
        }
        XCTAssertEqual(layout.tile(at: CGPoint(x: layout.frames[40].midX, y: layout.frames[40].midY)), 40)
        XCTAssertNil(layout.tile(at: CGPoint(x: 5, y: 50)))
    }

    /// Squares of 100, three to a row: 0 1 2 | 3 4 5 | 6.
    private func squares(_ series: [Int?]) -> GalleryLayout {
        GalleryLayout(shapes: Array(repeating: CGSize(width: 1, height: 1), count: series.count), series: series, width: 24 + 3 * 112 + 24, side: 100)
    }

    func testASeriesHasItsLineOnEachPieceOfARow() {
        let layout = squares([nil, 1, 1, 1, nil, 1, nil])
        XCTAssertEqual(layout.rules.map(\.tiles), [1..<3, 3..<4, 5..<6], "cut by the end of the row, then by another image")
        XCTAssertEqual(layout.rules[0].frame, CGRect(x: 136, y: 100, width: 212, height: GalleryLayout.ruleHeight))
        // Only a row that has a line makes room for it.
        XCTAssertEqual(layout.frames[3].minY, 100 + GalleryLayout.ruleHeight + 12)
        XCTAssertEqual(layout.frames[6].minY, layout.frames[3].maxY + GalleryLayout.ruleHeight + 12)
        XCTAssertEqual(layout.height, layout.frames[6].maxY)
        XCTAssertEqual(squares([nil, 2]).height, 100 + GalleryLayout.ruleHeight)
        XCTAssertEqual(layout.rule(at: CGPoint(x: 140, y: 110))?.series, 1)
        XCTAssertNil(layout.rule(at: CGPoint(x: 30, y: 110)))
        XCTAssertNil(layout.tile(at: CGPoint(x: 140, y: 110)))
    }

    func testTwoSeriesSideBySideHaveALineEach() {
        XCTAssertEqual(squares([1, 2, 2]).rules.map(\.series), [1, 2])
        XCTAssertTrue(squares([nil, nil]).rules.isEmpty)
    }

    func testUpAndDownPassWhatIsNoImage() {
        let layout = squares([nil, nil, nil, nil, nil, nil, nil])
        XCTAssertEqual(layout.beside(1, up: false, where: { $0 != 4 }), 3)
        XCTAssertNil(layout.beside(4, up: false, where: { $0 != 6 }))
    }

    func testUpAndDownGoToTheNearestTileOfTheNextRow() {
        // Three rows of three squares of 100, then one alone.
        let layout = GalleryLayout(shapes: Array(repeating: CGSize(width: 1, height: 1), count: 10), width: 24 + 3 * 112 + 24, side: 100)
        XCTAssertEqual(layout.beside(4, up: true), 1)
        XCTAssertEqual(layout.beside(4, up: false), 7)
        XCTAssertEqual(layout.beside(8, up: false), 9, "the last row is shorter")
        XCTAssertNil(layout.beside(1, up: true))
        XCTAssertNil(layout.beside(9, up: false))
    }

    func testTheTileCoversTheImageThenRests() {
        let r = Recession(image: CGRect(x: 200, y: 60, width: 600, height: 600), tile: CGRect(x: 24, y: 400, width: 190, height: 190))
        let covered = r.tile.applying(r.transform(0))
        XCTAssertEqual(covered.minX, 200, accuracy: 1e-6); XCTAssertEqual(covered.minY, 60, accuracy: 1e-6); XCTAssertEqual(covered.width, 600, accuracy: 1e-6)
        XCTAssertEqual(r.transform(1), .identity)
        // The fingers at two thirds of their gap: the image at two thirds of its size.
        let p = r.progress(magnification: 2.0 / 3, fromGallery: false)
        XCTAssertEqual(r.tile.applying(r.transform(p)).width, 400, accuracy: 1e-6)
        XCTAssertEqual(r.progress(magnification: 3, fromGallery: false), 0)
        XCTAssertEqual(r.progress(magnification: 1, fromGallery: true), 1)
        XCTAssertEqual(r.progress(magnification: 100, fromGallery: true), 0)
    }
}
