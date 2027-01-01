// **Which recipe the line holds**: that of what the canvas shows, or the one new image begun from it.
//
//     look(at: A)          the line is A's recipe               nothing begun
//     move(to: …)          the line differs: an image is begun  from A, which does not change
//     look(at: B)          the line is B's recipe               the image begun waits
//     move(to: …)          another is begun, from B             it replaces the one that waited (`replaced`), kept for ⌘Z
//     back()               the line is B's recipe again         the one replaced waits again, and holds the one it had replaced
//     resume()             the line is the image begun
//     leave(…)             it entered the queue: nothing is begun any more
//
// - **One image begun at a time**, in memory only.
// - **Putting the recipe back as it was is not a change**: the image begun from it is no more.
// - **The canvas that moves by itself** — a render that starts or ends — never takes from the line what is being written there
//   (`drift`); the hand that opens another image does (`look`).
//
// Pure: it knows neither what a recipe is made of nor what a place of the canvas is. `AppState+Recipe` puts recipes in the line
// and says what the canvas shows.

package struct RecipeDesk<Recipe: Equatable, Place: Equatable> {
    /// **A new image begun**: what it will be, and what it was begun from.
    package struct Begun: Equatable {
        package let id: Int
        package fileprivate(set) var place: Place
        /// The recipe of that place, as the line held it then.
        package let base: Recipe
        package fileprivate(set) var recipe: Recipe
        /// The one it took the place of, if one waited, which holds its own: each ⌘Z gives the one before. An array, for a
        /// struct cannot hold itself.
        fileprivate var replaced: [Begun] = []

        fileprivate mutating func rename(_ old: Place, _ new: Place) {
            if place == old { place = new }
            for i in replaced.indices { replaced[i].rename(old, new) }
        }
    }

    /// What a change of the line did.
    package enum Move: Equatable {
        /// Nothing: the line still is the recipe shown.
        case same
        /// An image is begun, in the place of the one that waited, if one did.
        case began(replacing: Begun?)
        /// The image begun, changed again.
        case goesOn
        /// The recipe is back as it was: nothing is begun from it any more.
        case returned
    }

    /// What the canvas shows, and its recipe as it was put in the line.
    package private(set) var place: Place
    package private(set) var recipe: Recipe
    /// The new image, in the line (`showsBegun`) or waiting.
    package private(set) var begun: Begun?
    package private(set) var showsBegun = false
    private var count = 0

    package init(at place: Place, recipe: Recipe) { self.place = place; self.recipe = recipe }

    /// The line is the recipe of `place`; an image begun waits.
    package mutating func look(at place: Place, recipe: Recipe) {
        self.place = place
        self.recipe = recipe
        showsBegun = false
    }

    /// The canvas moved by itself: what is begun in the line stays there.
    package mutating func drift(to place: Place) { self.place = place }

    /// The line holds `recipe` now.
    package mutating func move(to recipe: Recipe) -> Move {
        guard showsBegun else { return recipe == self.recipe ? .same : begin(recipe) }
        if let b = begun, b.place == place, b.base == recipe {
            back()
            self.recipe = recipe
            return .returned
        }
        begun?.recipe = recipe
        return .goesOn
    }

    /// An image begun from what is shown, even with nothing changed yet.
    package mutating func begin(_ recipe: Recipe? = nil) -> Move {
        guard !showsBegun else { return .goesOn }
        count += 1
        let replaced = begun
        begun = Begun(id: count, place: place, base: self.recipe, recipe: recipe ?? self.recipe, replaced: replaced.map { [$0] } ?? [])
        showsBegun = true
        return .began(replacing: replaced)
    }

    /// The image begun is given up, the one it replaced waits again. The line is for the caller to put back.
    package mutating func back() {
        begun = begun?.replaced.first
        showsBegun = false
    }

    /// The image begun is in the line again: what to put there.
    package mutating func resume() -> Begun? {
        guard let begun else { return nil }
        showsBegun = true
        return begun
    }

    /// **`begun` waits again** — ⌘Z, whatever became of the one that replaced it.
    package mutating func restore(_ begun: Begun) {
        self.begun = begun
        showsBegun = false
    }

    /// ⇧⌘Z: `begun` waits again, in the place of `other`, the one that waits now.
    package mutating func restore(_ begun: Begun, replacing other: Begun?) {
        var begun = begun
        begun.replaced = other.map { [$0] } ?? []
        restore(begun)
    }

    /// **The image begun `id` entered the queue as `recipe`**: it is no more. `false`: it is not that one, or it changed since, and
    /// is the next one.
    package mutating func leave(_ id: Int, as recipe: Recipe) -> Bool {
        guard let b = begun, b.id == id, b.recipe == recipe else { return false }
        begun = nil
        showsBegun = false
        return true
    }

    /// What was at `old` is at `new`: a render became its image. The canvas itself says where it goes (`look`, `drift`).
    package mutating func rename(_ old: Place, _ new: Place) {
        begun?.rename(old, new)
    }
}
