// Views laid out in rows, wrapping at the width given.

import SwiftUI

/// **Views laid out in rows, wrapping at the width given**: a bubble's pills, the Prompt Lab's images (`LabImages`).
struct FlowRow: Layout {
    var spacing: CGFloat = 6

    private struct Row { var items: [Int]; var width: CGFloat; var height: CGFloat }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let rows = arrange(proposal.width ?? 320, subviews)
        let height = rows.map(\.height).reduce(0, +) + spacing * CGFloat(max(0, rows.count - 1))
        return CGSize(width: proposal.width ?? rows.map(\.width).max() ?? 0, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var y = bounds.minY
        for row in arrange(bounds.width, subviews) {
            var x = bounds.minX
            for i in row.items {
                let size = subviews[i].sizeThatFits(.unspecified)
                subviews[i].place(at: CGPoint(x: x, y: y + (row.height - size.height) / 2), proposal: .unspecified)
                x += size.width + spacing
            }
            y += row.height + spacing
        }
    }

    private func arrange(_ width: CGFloat, _ subviews: Subviews) -> [Row] {
        let sizes = subviews.map { $0.sizeThatFits(.unspecified) }
        func row(_ items: [Int]) -> Row {
            let w = items.map { sizes[$0].width }.reduce(0, +) + spacing * CGFloat(max(0, items.count - 1))
            let h = items.map { sizes[$0].height }.max() ?? 0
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
        return greedy.map(row)
    }
}
