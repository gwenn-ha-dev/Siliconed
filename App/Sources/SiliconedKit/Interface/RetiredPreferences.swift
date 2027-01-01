import Foundation

/// **What an older version left in the preferences**: carried, once, into what this one reads, then deleted — at launch,
/// before the state reads them.
///
/// - 0.30's Precision (`precision`) and the Neural Engine switch that replaced it (`neuralEngine`): the engine alone
///   chooses its arithmetic now, so a choice of « off » goes with them — no forbidding stays hidden.
/// - 0.30's height of the Prompt Lab's image box (`labImagesBoxHeight`): the box now keeps a number of rows
///   (`labImagesRows`), and a height has none to give.
/// - The chain's column, before the line: its fold, its width, its own window, the text's height.
/// - More Solvers and Choose Steps, two Beta switches: the line always offers both.
/// - Glass: the line wears the system's, and its Reduce Transparency.
package enum RetiredPreferences {
    static let arithmetic = ["precision", "neuralEngine"]
    static let labImagesBoxHeight = "labImagesBoxHeight"
    static let switches = ["developerMode", "stepsBeta", "glass"]
    static let column = ["rackFolded", "rackWidth", "rackDetached", "promptHeight", "NSWindow Frame RackPanel"]

    package static func migrate(_ defaults: UserDefaults) {
        for key in arithmetic + [labImagesBoxHeight] + column + switches { defaults.removeObject(forKey: key) }
    }
}
