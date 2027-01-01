// **Layouts that choose their form by measuring their views once.** `ViewThatFits` builds each of its forms and measures
// them in turn, and one inside another multiplies: the line's settings, whole or scrolled, in one column or two, each row
// on one line or two, held the main thread 2 to 3 s at their first opening on an M1 Pro. These have one form
// of each view, and only place it.

import SwiftUI

/// **A scroll view as tall as its content, or as the room there is**: one subview, the `ScrollView`, whose ideal height is
/// its content's.
struct ScrollFit: Layout {
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let scroll = subviews.first else { return .zero }
        let ideal = scroll.sizeThatFits(ProposedViewSize(width: proposal.width, height: nil))
        return CGSize(width: proposal.width.map { $0.isFinite ? $0 : ideal.width } ?? ideal.width, height: min(ideal.height, proposal.height ?? ideal.height))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        subviews.first?.place(at: bounds.origin, proposal: ProposedViewSize(bounds.size))
    }
}

/// **A title and its controls**: on one line, the controls at the right edge, or the controls under the title where both do
/// not hold. Two subviews.
struct TitledRow: Layout {
    var spacing: CGFloat = 8
    var rowSpacing: CGFloat = 4

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let (title, controls) = (subviews[0].sizeThatFits(.unspecified), subviews[1].sizeThatFits(.unspecified))
        let line = title.width + spacing + controls.width
        guard let width = proposal.width, width.isFinite else { return CGSize(width: line, height: max(title.height, controls.height)) }
        guard line > width else { return CGSize(width: width, height: max(title.height, controls.height)) }
        return CGSize(width: width, height: title.height + rowSpacing + subviews[1].sizeThatFits(ProposedViewSize(width: width, height: nil)).height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let (title, controls) = (subviews[0].sizeThatFits(.unspecified), subviews[1].sizeThatFits(.unspecified))
        if title.width + spacing + controls.width <= bounds.width + 0.5 {
            subviews[0].place(at: CGPoint(x: bounds.minX, y: bounds.midY), anchor: .leading, proposal: .unspecified)
            subviews[1].place(at: CGPoint(x: bounds.maxX, y: bounds.midY), anchor: .trailing, proposal: .unspecified)
        } else {
            subviews[0].place(at: bounds.origin, proposal: .unspecified)
            subviews[1].place(at: CGPoint(x: bounds.minX, y: bounds.minY + title.height + rowSpacing), proposal: ProposedViewSize(width: bounds.width, height: nil))
        }
    }
}
