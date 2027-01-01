import Foundation
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **What the Machine window says and draws of a render** (`MachineTimeline`, `Curve`).
@MainActor struct MachineTimelineTests {
    private let gib = 1 << 30

    /// 10 s: a text of 1 s on the GPU, a DiT on both units, a spike of one bucket at 5 s.
    private func series() -> Engine.MachineSeries {
        Engine.MachineSeries(memory: (0..<500).map { .init(index: $0, low: gib, high: $0 == 250 ? 7 * gib : 4 * gib) },
                             compute: (0..<500).map { .init(index: $0, ane: $0 < 50 ? 0 : 0.02e12, gpu: ($0 % 2 == 0 ? 0.08e12 : 0)) },
                             marks: [.init(stage: .text, at: 0), .init(stage: .denoising, at: 1)],
                             levels: [.init(at: 0, floor: gib, weights: 2 * gib)])
    }

    private func held() -> [Engine.Held] {
        var h = Engine.Held(stage: .denoising)
        h.budget = 10 * gib
        return [h]
    }

    @Test func theFiguresOfARenderUnderWayAreNowAndWhatIsLeft() {
        let t = MachineTimeline(series: series(), held: held(), live: true, remaining: 30)
        let f = t.figures(at: nil, remaining: 30)
        #expect(f.map(\.value) == [Figures.memory(4 * gib), Figures.tflops(3), Figures.duration(30)])
        #expect(f[0].words.contains(Figures.memory(10 * gib)))
        // What is still to come has its room on the axis, and nothing is drawn there.
        #expect(t.duration == 10 && t.whole == 40)
        #expect(t.crests.allSatisfy { $0.at < 10.5 } && t.rates.allSatisfy { $0.at < 10.5 })
    }

    @Test func theFiguresOfARenderOverAreItsMostAndItsTime() {
        let t = MachineTimeline(series: series(), held: held())
        let f = t.figures(at: nil, remaining: nil)
        #expect(f[0].value == Figures.memory(7 * gib) && f[2].value == Figures.duration(10))
        #expect(t.whole == t.duration)
    }

    /// The rate said is what the denoising held, not its best quarter of a second.
    @Test func theRateOfARenderOverIsItsDenoisingsMean() {
        var h = held()
        h[0].work = [.init(tflops: 20, seconds: 3), .init(tflops: 40, seconds: 1)]
        let t = MachineTimeline(series: series(), held: h)
        #expect(t.mean == 25 && t.figures(at: nil, remaining: nil)[1].value == Figures.tflops(25))
        #expect(MachineTimeline(series: series(), held: held()).mean == nil)
    }

    /// The curve is smoothed, the figure under the pointer is not.
    @Test func underThePointerTheFiguresAreTheReadings() {
        let t = MachineTimeline(series: series(), held: held())
        #expect(t.figures(at: 5.01, remaining: nil)[0].value == Figures.memory(7 * gib))
        #expect(t.figures(at: 5.05, remaining: nil)[0].value == Figures.memory(4 * gib))
        #expect(t.crests.map(\.high).max() == 7 * gib)
        #expect(t.detail(at: 5).contains(Figures.memory(2 * gib)))
    }

    /// Two calls that alternate every 20 ms are one level, not hatching.
    @Test func theThroughputIsDrawnAtTheMeanOfEachStep() {
        let t = MachineTimeline(series: series(), held: held())
        #expect(t.rates.filter { $0.at > 1 }.allSatisfy { abs($0.gpu - 2) < 0.2 && abs($0.ane - 1) < 0.05 }, "\(t.rates)")
    }

    /// A limit no stage said is the one set.
    @Test func theLimitIsTheRendersOrTheOneSet() {
        #expect(MachineTimeline(series: series(), held: held(), ceiling: 12 * gib).limit == 10 * gib)
        #expect(MachineTimeline(series: series(), held: [], ceiling: 12 * gib).limit == 12 * gib)
    }

    /// The line reaches every point and passes none.
    @Test func theCurveKeepsItsCrests() {
        let p = [CGPoint(x: 0, y: 50), CGPoint(x: 10, y: 5), CGPoint(x: 20, y: 50), CGPoint(x: 30, y: 48)]
        let box = Curve.line(p, from: 0, to: 40).boundingRect
        #expect(abs(box.minY - 5) < 0.01 && abs(box.maxY - 50) < 0.01 && box.maxX == 40)
    }

    @Test func theStagesNamesNeverOverlapNorLeaveTheAxis() {
        #expect(StageAxis.places([0, 10, 395], widths: [30, 22, 26], in: 400) == [0, 38, 374])
        #expect(StageAxis.places([0, 380, 390], widths: [30, 22, 26], in: 400) == [0, 344, 374])
    }

    /// **A color per role, by day and by night**: each role is on the graphs in its own, the yellow of a series nowhere.
    /// `SILICONED_DRAWN=<folder>` keeps what was drawn, to look at.
    @Test(arguments: [NSAppearance.Name.darkAqua, .aqua]) func everyRoleIsDrawnInItsColor(_ name: NSAppearance.Name) throws {
        let t = MachineTimeline(series: series(), held: held(), live: true, remaining: 4)
        let appearance = try #require(NSAppearance(named: name))
        // `ImageRenderer`: a view cached into a bitmap leaves its Canvases out.
        let renderer = ImageRenderer(content: RenderTimeline(timeline: t, remaining: 4).padding(20).frame(width: 456).background(Palette.column)
            .environment(\.colorScheme, name == .aqua ? .light : .dark))
        var image: CGImage?
        appearance.performAsCurrentDrawingAppearance { image = renderer.cgImage }
        // Redrawn in sRGB, eight bits a component: the colors' own space, whatever the renderer's.
        let source = try #require(image), w = source.width, h = source.height
        var pixels = [UInt8](repeating: 0, count: w * h * 4)
        let context = try #require(CGContext(data: &pixels, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                             space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.draw(source, in: CGRect(x: 0, y: 0, width: w, height: h))
        if let folder = ProcessInfo.processInfo.environment["SILICONED_DRAWN"] {
            try NSBitmapImageRep(cgImage: source).representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: folder).appendingPathComponent("machine-\(name.rawValue).png"))
        }
        var roles: [(String, Color)] = [("weights", Palette.weights), ("calculation", Palette.calculation), ("app", Palette.resting),
                                        ("GPU", Palette.gpu), ("Neural Engine", Palette.neuralEngine), ("series", Palette.bracket)]
        var counts = [Int](repeating: 0, count: roles.count)
        var inks: [NSColor] = []
        appearance.performAsCurrentDrawingAppearance { inks = roles.compactMap { NSColor($0.1).usingColorSpace(.sRGB) } }
        for p in stride(from: 0, to: pixels.count, by: 4) {
            for (n, i) in inks.enumerated() {
                let off = zip([i.redComponent, i.greenComponent, i.blueComponent], pixels[p..<p + 3]).map { abs($0 * 255 - CGFloat($1)) }.max()!
                if off < 4 { counts[n] += 1 }
            }
        }
        roles.removeLast()
        // The swatches alone are a hundred of these points each.
        for (n, role) in roles.enumerated() { #expect(counts[n] > 1_000, "\(role.0): \(counts)") }
        #expect(counts.last == 0, "a series' yellow")
    }
}
