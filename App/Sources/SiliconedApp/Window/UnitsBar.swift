// **Who computes the DiT**: the Neural Engine's share of it against the GPU's, in figures and as one bar in the Machine window's
// two colours. The same in the information of an image, in the progress of a render and in the Machine window: one share, one look.

import SiliconedKit
import SwiftUI

struct UnitsBar: View {
    /// The Neural Engine's share, 0 to 1 (`Engine.Held.neuralShare`); `nil` before a step told it.
    let share: Double?
    /// The figures alone, in small: under the steps of a progress.
    var small = false

    var body: some View {
        VStack(spacing: 7) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                unit(Text("Neural Engine"), percent, Palette.neuralEngine)
                Spacer(minLength: 0)
                unit(Text(verbatim: "GPU"), percent.map { 100 - $0 }, Palette.gpu)
            }
            if !small {
                GeometryReader { g in
                    // Nothing known yet: an empty bar, never the GPU alone.
                    HStack(spacing: 2) {
                        if let percent {
                            if percent > 0 { Palette.neuralEngine.frame(width: max(4, g.size.width * CGFloat(percent) / 100)) }
                            if percent < 100 { Palette.gpu }
                        } else {
                            Palette.well
                        }
                    }
                    .clipShape(Capsule())
                }
                .frame(height: 10)
                .accessibilityHidden(true)
            }
        }
        .help("The part of the DiT each computes: the rows of its blocks, of those the two can share")
        .accessibilityElement(children: .combine)
    }

    private var percent: Int? { share.map { Int(($0 * 100).rounded()) } }

    private func unit(_ name: Text, _ percent: Int?, _ color: Color) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Circle().fill(color).frame(width: 8, height: 8)
            name.font(small ? .callout : .system(size: 15)).foregroundStyle(small ? Palette.secondary : Color.primary)
            Text(verbatim: percent.map(Figures.percent) ?? "—").font(small ? .callout.weight(.semibold) : .system(size: 20, weight: .semibold))
        }
        .monospacedDigit().lineLimit(1)
    }
}
