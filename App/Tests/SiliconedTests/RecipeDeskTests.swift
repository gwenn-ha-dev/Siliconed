import Testing
@testable import SiliconedKit

/// **Which recipe the line holds** (`RecipeDesk`): recipes are words here, and places letters.
struct RecipeDeskTests {
    typealias Desk = RecipeDesk<String, Character>

    @Test func openingAnImagePutsItsRecipeAndBeginsNothing() {
        var desk = Desk(at: "0", recipe: "")
        desk.look(at: "A", recipe: "a quay")
        let move4 = desk.move(to: "a quay")
        #expect(move4 == .same)
        desk.look(at: "B", recipe: "a dune")
        #expect(desk.begun == nil && !desk.showsBegun && desk.recipe == "a dune")
    }

    @Test func aChangeBeginsTheOneNewImage() throws {
        var desk = Desk(at: "A", recipe: "a quay")
        let move5 = desk.move(to: "a quay at night")
        #expect(move5 == .began(replacing: nil))
        let move6 = desk.move(to: "a quay at dawn")
        #expect(move6 == .goesOn)
        let b = try #require(desk.begun)
        #expect(b.place == "A" && b.base == "a quay" && b.recipe == "a quay at dawn" && desk.showsBegun)
    }

    @Test func theRecipeAsItWasIsNoNewImage() {
        var desk = Desk(at: "A", recipe: "a quay")
        _ = desk.move(to: "a quay at night")
        let move7 = desk.move(to: "a quay")
        #expect(move7 == .returned)
        #expect(desk.begun == nil && !desk.showsBegun)
    }

    @Test func anImageBegunWaitsWhileAnotherIsLookedAt() {
        var desk = Desk(at: "A", recipe: "a quay")
        _ = desk.move(to: "a quay at night")
        desk.look(at: "B", recipe: "a dune")
        #expect(!desk.showsBegun && desk.begun?.recipe == "a quay at night")
        let again = desk.resume()
        #expect(again?.recipe == "a quay at night")
        #expect(desk.showsBegun)
    }

    @Test func anotherReplacesItAndGivesItBack() throws {
        var desk = Desk(at: "A", recipe: "a quay")
        _ = desk.move(to: "a quay at night")
        let first = try #require(desk.begun)
        desk.look(at: "B", recipe: "a dune")
        let move8 = desk.move(to: "a dune in snow")
        #expect(move8 == .began(replacing: first))
        let second = try #require(desk.begun)
        desk.back()
        #expect(desk.begun == first && !desk.showsBegun)
        // Undone after the second was launched, or done again.
        desk.restore(second, replacing: first)
        desk.back()
        #expect(desk.begun == first)
        // The same by hand: the recipe written back as it was.
        _ = desk.move(to: "a dune in snow")
        let move9 = desk.move(to: "a dune")
        #expect(move9 == .returned)
        #expect(desk.begun == first)
    }

    @Test func threeBegunInTurnComeBackOneByOne() throws {
        var desk = Desk(at: "A", recipe: "a quay")
        _ = desk.move(to: "a quay at night")
        let first = try #require(desk.begun)
        desk.look(at: "B", recipe: "a dune")
        _ = desk.move(to: "a dune in snow")
        let second = try #require(desk.begun)
        desk.look(at: "C", recipe: "a cliff")
        _ = desk.move(to: "a cliff in fog")
        let third = try #require(desk.begun)
        desk.back()
        #expect(desk.begun == second)
        desk.back()
        #expect(desk.begun == first)
        // Done again, each over the one that waits.
        desk.restore(second, replacing: desk.begun)
        desk.restore(third, replacing: desk.begun)
        desk.back()
        desk.back()
        #expect(desk.begun == first)
        // The third launched: the second comes back with the first behind it.
        let left = desk.leave(first.id, as: first.recipe)
        #expect(left && desk.begun == nil)
        desk.restore(second)
        desk.back()
        #expect(desk.begun == first)
        // Done again with nothing waiting: nothing behind it.
        desk.back()
        desk.restore(second, replacing: desk.begun)
        desk.back()
        #expect(desk.begun == nil)
    }

    @Test func aRenderThatEndsTakesNothingFromTheLine() {
        var desk = Desk(at: "r", recipe: "a quay")
        _ = desk.move(to: "a quay at night")
        desk.rename("r", "A")
        desk.drift(to: "A")
        #expect(desk.showsBegun && desk.begun?.place == "A" && desk.place == "A")
        let move10 = desk.move(to: "a quay")
        #expect(move10 == .returned, "begun from the render, it is begun from its image")
    }

    @Test func launchedItIsNoMoreUnlessItChangedSince() throws {
        var desk = Desk(at: "A", recipe: "a quay")
        _ = desk.move(to: "a quay at night")
        let id = try #require(desk.begun?.id)
        _ = desk.move(to: "a quay at dawn")
        let left1 = desk.leave(id, as: "a quay at night")
        #expect(!left1)
        #expect(desk.begun != nil)
        let left2 = desk.leave(id, as: "a quay at dawn")
        #expect(left2)
        #expect(desk.begun == nil && !desk.showsBegun)
        let left3 = desk.leave(id, as: "a quay at dawn")
        #expect(!left3)
    }

    @Test func oneCanBeBegunWithNothingChanged() {
        var desk = Desk(at: "A", recipe: "a quay")
        let move11 = desk.begin()
        #expect(move11 == .began(replacing: nil))
        #expect(desk.begun?.recipe == "a quay" && desk.showsBegun)
        let move12 = desk.begin()
        #expect(move12 == .goesOn)
    }
}
