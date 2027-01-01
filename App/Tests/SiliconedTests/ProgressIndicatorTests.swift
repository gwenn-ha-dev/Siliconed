import AppKit
@testable import SiliconedKit
import SwiftUI
import Testing
@testable import SiliconedApp

/// The progress under the image, whatever the model is called.
@MainActor @Suite struct ProgressIndicatorTests {
    /// Its height while a model of that name renders, the time left known.
    private func height(_ name: String) async throws -> CGFloat {
        let w = LineRecipeTests.Window(), app = w.app
        var job = LineRecipeTests.job(1, "a quay")
        job.settings.modelName = name
        app.currentJob = job
        (app.stage, app.currentStep, app.totalSteps) = (.denoising, 3, 8)
        (app.estimatedRemaining, app.remainingInstant) = (75, Date())
        let host = NSHostingView(rootView: ProgressIndicator(app: app))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 600, height: 600), styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        for _ in 0..<5 { host.layoutSubtreeIfNeeded(); try await Task.sleep(for: .milliseconds(50)) }
        if let folder = ProcessInfo.processInfo.environment["SILICONED_DRAWN"], let map = host.bitmapImageRepForCachingDisplay(in: host.bounds) {
            host.cacheDisplay(in: host.bounds, to: map)
            try map.representation(using: .png, properties: [:])?.write(to: URL(filePath: folder).appending(path: "\(name.count).png"))
        }
        return host.fittingSize.height
    }

    /// An imported file's name is as long as its author made it: the time left, squeezed beside it, broke letter by letter and
    /// stretched the bar over the image (29/12).
    @Test func aLongNameKeepsTheBarsHeight() async throws {
        let short = try await height("Krea 2"), long = try await height("Realism by Stable Yogi Krea2 V2.0 Civ fp8-scaled C80")
        #expect(short > 40 && short < 90, "\(short)")
        #expect(long == short, "\(long) against \(short)")
    }
}
