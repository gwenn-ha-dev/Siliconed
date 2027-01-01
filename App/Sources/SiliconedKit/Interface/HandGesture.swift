// **A hand's gesture on a window, as `silicontrol gesture` reads it**: where, in points from the window's top left, and what. Pure, so
// that the tests read the arguments without an app; `RemoteControl+Hand.swift` sends the events.

package enum HandGesture: Equatable, Sendable {
    package struct Point: Equatable, Sendable {
        package var x, y: Double
        package init(_ x: Double, _ y: Double) { self.x = x; self.y = y }
    }
    case move(Point)
    case click(Point, count: Int, right: Bool)
    case drag(Point, Point)
    /// Pixels of a trackpad's scroll: a negative `dy` goes down the page.
    case scroll(Point, dx: Double, dy: Double)
    /// 2 spreads the fingers to twice their gap, 0.5 pinches them to half; `held`, they stay down until the next pinch.
    case pinch(Point, scale: Double, held: Bool)
    /// A key by its name (`Keys`) or its character.
    case key(String)
    case type(String)
    /// Nothing sent: the main thread watched for that long, while a hand or another command acts.
    case watch(seconds: Double)

    package struct Held: Equatable, Sendable {
        package var command = false, shift = false, option = false, control = false
        package init(command: Bool = false, shift: Bool = false, option: Bool = false, control: Bool = false) {
            self.command = command; self.shift = shift; self.option = option; self.control = control
        }
    }

    /// The keys that have a name rather than a character, with their codes.
    package static let keys: [String: UInt16] = ["space": 49, "return": 36, "escape": 53, "tab": 48, "delete": 51, "left": 123, "right": 124,
                                                 "down": 125, "up": 126, "home": 115, "end": 119, "pageup": 116, "pagedown": 121]

    package static let usage = "gesture click|move X Y · gesture drag X Y X2 Y2 · gesture scroll X Y DX DY · gesture pinch X Y SCALE [--hold] · "
        + "gesture key NAME · gesture type TEXT · gesture watch SECONDS"
    /// The farthest a number goes, in points or in a scroll's pixels: past any screen and any gallery, within the 32 bits of
    /// the event that carries it.
    static let farthest = 1_000_000.0
    static let switches: Set<String> = ["--double", "--right", "--hold", "--command", "--shift", "--option", "--control"]

    static func parse(_ words: [String], double: Bool, right: Bool, hold: Bool = false) -> HandGesture? {
        guard let verb = words.first?.lowercased() else { return nil }
        let rest = Array(words.dropFirst())
        guard verb == "click" || !(double || right), verb == "pinch" || !hold else { return nil }
        if verb == "key" { return rest.count == 1 && (keys[rest[0].lowercased()] != nil || rest[0].count == 1) ? .key(rest[0].lowercased()) : nil }
        if verb == "type" { return rest.count == 1 && !rest[0].isEmpty ? .type(rest[0]) : nil }
        let n = rest.compactMap(Double.init).filter { abs($0) <= farthest }
        guard n.count == rest.count else { return nil }
        switch (verb, n.count) {
        case ("move", 2): return .move(Point(n[0], n[1]))
        case ("click", 2): return .click(Point(n[0], n[1]), count: double ? 2 : 1, right: right)
        case ("drag", 4): return .drag(Point(n[0], n[1]), Point(n[2], n[3]))
        case ("scroll", 4): return .scroll(Point(n[0], n[1]), dx: n[2], dy: n[3])
        case ("pinch", 3) where n[2] > 0: return .pinch(Point(n[0], n[1]), scale: n[2], held: hold)
        case ("watch", 1) where n[0] > 0 && n[0] <= 60: return .watch(seconds: n[0])
        default: return nil
        }
    }
}
