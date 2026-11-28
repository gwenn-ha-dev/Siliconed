// Views laid out in rows, wrapping at the width given.

import SwiftUI

/// **Views laid out in rows, wrapping at the width given**: a bubble's pills, the Prompt Lab's images (`LabImages`), the
/// welcome's cards (`Welcome`).
struct FlowRow: Layout {
    var spacing: CGFloat = 6
    /// Each row centred in the width, rather than from its leading edge.
    var centered = false
    /// **Rows shared evenly, each as tall as its tallest**: the fewest rows the width allows, the views dealt evenly among
    /// them (seven where five fit: four and three, not five and two; where three fit: three, two and two), each proposed
    /// its row's height — cards that grow with their words stay level.
    var even = false

    private struct Row { var items: [Int]; var width: CGFloat; var height: CGFloat }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let rows = arrange(proposal.width ?? 320, subviews)
        let height = rows.map(\.height).reduce(0, +) + spacing * CGFloat(max(0, rows.count - 1))
        return CGSize(width: proposal.width ?? rows.map(\.width).max() ?? 0, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var y = bounds.minY
        for row in arrange(bounds.width, subviews) {
            var x = bounds.minX + (centered ? max(0, bounds.width - row.width) / 2 : 0)
            for i in row.items {
                let size = subviews[i].sizeThatFits(.unspecified)
                if even {
                    subviews[i].place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(width: size.width, height: row.height))
                } else {
                    subviews[i].place(at: CGPoint(x: x, y: y + (row.height - size.height) / 2), proposal: .unspecified)
                }
                x += size.width + spacing
            }
            y += row.height + spacing
        }
    }

    private func arrange(_ width: CGFloat, _ subviews: Subviews) -> [Row] {
        let sizes = subviews.map { $0.sizeThatFits(.unspecified) }
        func row(_ items: [Int]) -> Row {
            let w = items.map { sizes[$0].width }.reduce(0, +) + spacing * CGFloat(max(0, items.count - 1))
            // A view whose height follows its width is measured at the width it is placed at.
            let h = items.map { even ? subviews[$0].sizeThatFits(ProposedViewSize(width: sizes[$0].width, height: nil)).height
                                     : sizes[$0].height }.max() ?? 0
            return Row(items: items, width: w, height: h)
        }
        var greedy: [[Int]] = [], current: [Int] = [], x: CGFloat = 0
        for i in subviews.indices {
            if !current.isEmpty, x + sizes[i].width > width {
                greedy.append(current)
                current = []; x = 0
            }
            current.append(i); x += sizes[i].width + spacing
        }
        if !current.isEmpty { greedy.append(current) }
        guard even, greedy.count > 1 else { return greedy.map(row) }
        // The first rows take one more when the count does not divide: never a row shorter by more than one.
        let base = subviews.count / greedy.count, longer = subviews.count % greedy.count
        var start = 0
        let dealt = (0..<greedy.count).map { r -> Row in
            let n = base + (r < longer ? 1 : 0)
            defer { start += n }
            return row(Array(start..<start + n))
        }
        // Views of unequal widths may not deal evenly within the width: the greedy rows then stand.
        return dealt.count == greedy.count && dealt.allSatisfy({ $0.width <= width }) ? dealt : greedy.map(row)
    }
}
