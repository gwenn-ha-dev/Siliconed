// Where the panel of every setting opens, beside the window (`SettingsPanel.place`).

import AppKit
import XCTest
@testable import SiliconedApp

@MainActor
final class SettingsPanelTests: XCTestCase {
    private let screen = NSRect(x: 0, y: 60, width: 1728, height: 1030)

    func testBesideTheWindowWhereTheScreenHasTheRoom() {
        XCTAssertEqual(SettingsPanel.place(width: 384, beside: NSRect(x: 100, y: 200, width: 1100, height: 800), in: screen), NSPoint(x: 1212, y: 1000))
        XCTAssertEqual(SettingsPanel.place(width: 384, beside: NSRect(x: 600, y: 200, width: 1100, height: 800), in: screen), NSPoint(x: 204, y: 1000))
    }

    func testAgainstTheScreensEdgeOtherwiseNeverOverGenerate() {
        XCTAssertEqual(SettingsPanel.place(width: 384, beside: screen, in: screen), NSPoint(x: 1336, y: 1030))
        XCTAssertEqual(SettingsPanel.place(width: 384, beside: NSRect(x: 300, y: 100, width: 1200, height: 900), in: screen), NSPoint(x: 8, y: 940))
        // The smallest window, in the middle of a 14-inch screen.
        XCTAssertEqual(SettingsPanel.place(width: 384, beside: NSRect(x: 300, y: 100, width: 960, height: 672), in: NSRect(x: 0, y: 0, width: 1512, height: 948)),
                       NSPoint(x: 8, y: 712))
        // A window whose right edge is off the screen: the panel is not.
        let p = SettingsPanel.place(width: 384, beside: NSRect(x: 300, y: 100, width: 1500, height: 900), in: screen)
        XCTAssertGreaterThanOrEqual(p.x, screen.minX)
        XCTAssertLessThanOrEqual(p.x + 384, screen.maxX)
    }
}
