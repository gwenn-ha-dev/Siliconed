import XCTest
@testable import SiliconedKit

/// **The render's inputs** (`LabInputs`): roles, numbering, refusals, the mentions kept through a rewrite — and the
/// proof that what the render receives is what the rack's former Subjects mode made at the click.
final class LabInputsTests: XCTestCase {
    private typealias L = LabInputs
    private typealias N = NamedSubjects

    private func subject(_ name: String, _ kind: N.Kind, pictures: Int = 1) -> N.Subject {
        N.Subject(name: name, kind: kind, pictures: (1...pictures).map { N.Picture(file: "\($0).jpg") })
    }

    private lazy var library = [subject("alice", .person), subject("red-coat", .garment), subject("the-beach", .place),
                                subject("Bob", .person, pictures: 2), subject("lamp", .object)]

    private func slots(_ roles: L.Role...) -> [L.Slot<Int>] { roles.enumerated().map { L.Slot(id: $0.offset, role: $0.element) } }

    private func carried(_ text: String, _ slots: [L.Slot<Int>] = [], reads: Bool = true) throws -> L.Carry<Int> {
        try L.carry(text: text, slots: slots, subjects: library, reads: reads).get()
    }

    private func refusal(_ text: String, _ slots: [L.Slot<Int>] = [], reads: Bool = true) -> L.Refusal? {
        if case .failure(let r) = L.carry(text: text, slots: slots, subjects: library, reads: reads) { return r }
        return nil
    }

    // ── the roles ──

    func testADroppedImageTakesTheNextPlaceUnderAModelThatReadsImages() {
        var zone: [L.Slot<Int>] = []
        var roles: [L.Role] = []
        for id in 0..<5 {
            let role = L.defaultRole(adding: zone, reads: true)
            zone.append(L.Slot(id: id, role: role))
            roles.append(role)
        }
        XCTAssertEqual(roles, [.edited, .reference, .reference, .reference, .reference], "no count: every newcomer has a place")
        // The edited place is filled first when it is free.
        XCTAssertEqual(L.defaultRole(adding: slots(.reference, .neutral), reads: true), .edited)
        // A model that reads no image, img2img included: a newcomer is neutral, its start is a gesture.
        XCTAssertEqual(L.defaultRole(adding: [] as [L.Slot<Int>], reads: false), .neutral)
        XCTAssertEqual(L.roles(reads: false), [.neutral])
        XCTAssertEqual(L.roles(reads: false, startsFromImage: true), [.start, .neutral])
        XCTAssertEqual(L.roles(reads: true), [.edited, .reference, .neutral])
        XCTAssertEqual(L.roles(reads: true, startsFromImage: true), [.edited, .reference, .neutral], "an edit model offers no start")
    }

    func testTheEditedImageAndTheStartAreUnique() {
        let zone = L.assigning(.edited, to: 2, in: slots(.edited, .reference, .reference))
        XCTAssertEqual(zone.map(\.role), [.reference, .reference, .edited])
        // A new start sends the previous one back to neutral, never to another role.
        XCTAssertEqual(L.assigning(.start, to: 1, in: slots(.start, .neutral)).map(\.role), [.neutral, .start])
        // Another role leaves the others alone.
        XCTAssertEqual(L.assigning(.neutral, to: 1, in: slots(.edited, .reference)).map(\.role), [.edited, .neutral])
        // An unknown id changes nothing.
        XCTAssertEqual(L.assigning(.edited, to: 9, in: slots(.edited)).map(\.role), [.edited])
    }

    func testAChangeOfModelNeverGivesNorConvertsARole() {
        // Qwen-Image-2.1 → Z-Image: the edited image does not become the start of an img2img nobody asked for — it keeps
        // its role, without effect, and nothing goes.
        let z = L.conforming(slots(.edited, .reference, .neutral))
        XCTAssertEqual(z.map(\.role), [.edited, .reference, .neutral])
        XCTAssertEqual(try L.carry(text: "a quay", slots: z, subjects: [], reads: false, startsFromImage: true).get().images, [])
        XCTAssertEqual(L.unused(z, reads: false, startsFromImage: true), 3)
        // Back to Qwen-Image-2.1: they work again.
        XCTAssertEqual(L.conforming(z).map(\.role), [.edited, .reference, .neutral])
        XCTAssertEqual(L.unused(z, reads: true), 1)
        // Z-Image → Qwen-Image-2.1: the start does not become the edited image, and a neutral image stays neutral.
        let qwen = L.conforming(slots(.start, .neutral))
        XCTAssertEqual(qwen.map(\.role), [.start, .neutral])
        XCTAssertEqual(try L.carry(text: "a quay", slots: qwen, subjects: [], reads: true).get().images, [])
        XCTAssertFalse(L.isEffective(.start, reads: true))
        // A newcomer under Qwen takes image 1: the start without effect holds no place.
        XCTAssertEqual(L.defaultRole(adding: qwen, reads: true), .edited)
        // Between two models that start from an image, the start stays.
        XCTAssertEqual(L.conforming(slots(.neutral, .start)).map(\.role), [.neutral, .start])
        // A model that reads nothing and starts from nothing: nothing goes.
        XCTAssertEqual(L.unused(slots(.start, .edited), reads: false), 2)
        // Between two edit models, the roles stay; a second edited image becomes a reference.
        XCTAssertEqual(L.conforming(slots(.edited, .reference)).map(\.role), [.edited, .reference])
        XCTAssertEqual(L.conforming(slots(.edited, .edited)).map(\.role), [.edited, .reference])
    }

    // ── the numbering ──

    func testTheEditedImageIsImageOneWhateverTheOrderOfTheImagesAndOfTheWords() throws {
        // The reference sits first, the edited image after it: the edited image still takes place 1.
        let r = try carried("@alice beside the dog", slots(.reference, .edited))
        XCTAssertEqual(r.images, [.plain(1, .edited), .plain(0, .reference), .subject(N.Placed(subject: library[0], picture: library[0].pictures[0], number: 3))])
        XCTAssertTrue(r.prompt.hasPrefix("the person in \(N.Phrasing.reference(3)) beside the dog"), r.prompt)
    }

    func testTheCitedSubjectsTakeThePlacesThatFollowInTheOrderOfTheText() throws {
        let r = try carried("@red-coat on @alice", slots(.edited))
        let placed = r.images.compactMap { image -> N.Placed? in if case .subject(let p) = image { p } else { nil } }
        XCTAssertEqual(placed.map(\.number), [2, 3])
        XCTAssertEqual(placed.map(\.subject.name), ["red-coat", "alice"])
        XCTAssertEqual(r.images.first, .plain(0, .edited))
        XCTAssertEqual(r.cited.map(\.name), ["red-coat", "alice"])
        // The same rule, called as the queue calls it (`AppState.namedJob`).
        let direct = try N.rewrite("@red-coat on @alice", subjects: library, reads: true, first: 2)
        XCTAssertEqual(r.prompt, direct.prompt)
    }

    func testWithoutAnEditedImageTheSubjectsTakeOneTwoThree() throws {
        let r = try carried("@alice in @red-coat on @the-beach")
        XCTAssertEqual(r.images.count, 3)
        XCTAssertEqual(r.images.compactMap { if case .subject(let p) = $0 { p.number } else { nil } }, [1, 2, 3])
        // Neutral images are not sent.
        let described = try carried("@alice", slots(.neutral, .neutral))
        XCTAssertEqual(described.images.count, 1)
    }

    func testASubjectWithTwoPicturesTakesTwoPlaces() throws {
        let r = try carried("@Bob with a dog", slots(.edited))
        XCTAssertEqual(r.images.count, 3)
        XCTAssertEqual(r.images.compactMap { if case .subject(let p) = $0 { p.number } else { nil } }, [2, 3])
    }

    func testAPromptThatCitesNobodySendsTheImagesAlone() throws {
        let r = try carried("a dog in a library", slots(.edited, .reference, .neutral))
        XCTAssertEqual(r.prompt, "a dog in a library")
        XCTAssertEqual(r.images, [.plain(0, .edited), .plain(1, .reference)])
        XCTAssertTrue(try carried("a dog", slots(.neutral)).images.isEmpty)
    }

    // ── the refusals ──

    /// No count of images: the edit's and the subjects' all go, numbered in order — a subject with two pictures takes two.
    func testNoCountOfImages() throws {
        let r = try carried("@Bob @lamp", slots(.edited, .reference, .reference, .reference))
        XCTAssertEqual(r.images.count, 7)
        XCTAssertEqual(Array(r.images.prefix(4)), [.plain(0, .edited), .plain(1, .reference), .plain(2, .reference), .plain(3, .reference)])
    }

    func testAnUnknownSubjectIsRefusedNeverPassedAsText() {
        XCTAssertEqual(refusal("@nobody on a quay"), .subject(.unknownSubject(name: "nobody")))
    }

    func testAMentionInsideAGroupIsRefused() throws {
        XCTAssertEqual(refusal("a {@alice|dog} on a quay"), .mentionInGroup(name: "alice"))
        XCTAssertEqual(refusal("@lamp and a {red|@alice}"), .mentionInGroup(name: "alice"))
        // A group without `@` goes through as it is; the mention outside it is translated.
        let r = try carried("@alice in a {library|greenhouse}")
        XCTAssertTrue(r.prompt.contains("{library|greenhouse}"), r.prompt)
        XCTAssertEqual(try PromptAlternatives(r.prompt).count, 2, "the legend adds no group")
        // An escaped brace opens nothing; a mention after a closed group is outside.
        XCTAssertNil(refusal("a \\{ and @alice"))
        // A backslash takes the one after it, as the parser reads it: `\\{` keeps a backslash and opens a group.
        XCTAssertEqual(try PromptAlternatives("a \\\\{@alice|dog}").count, 2)
        XCTAssertEqual(refusal("a \\\\{@alice|dog}"), .mentionInGroup(name: "alice"))
        XCTAssertNil(refusal("a {red|blue} @alice"))
        // Unbalanced: the rack's to refuse, with its own sentence.
        XCTAssertNil(refusal("a {red @alice"))
    }

    // ── what is greyed does not go ──

    private func sent(_ text: String, reads: Bool, carried: Int) -> String {
        L.sent(text, leaving: L.inert(in: text, known: Set(library.map(\.id)), reads: reads, carried: carried))
    }

    func testUnderAModelThatReadsNoImageASubjectIsGreyedAndLeftOutAnotherAtStays() {
        let text = "@alice posing in a library, @incase style"
        let inert = L.inert(in: text, known: Set(library.map(\.id)), reads: false, carried: 0)
        XCTAssertEqual(inert.map(\.why), [.subject])
        XCTAssertEqual(String(text[inert[0].range]), "@alice")
        // Anima's artist is the model's own word; the subject takes the space after it, at the start.
        XCTAssertEqual(sent(text, reads: false, carried: 0), "posing in a library, @incase style")
        XCTAssertEqual(sent("a girl with @Alice", reads: false, carried: 0), "a girl with")
        // Under a model that reads images, a subject goes (translated by the rewrite).
        XCTAssertEqual(sent(text, reads: true, carried: 1), text)
    }

    /// MiniMax's tag goes whole, its angle brackets with it.
    func testAPictureTagTheRenderDoesNotCarryIsLeftOutWhole() {
        let text = "the dog of <Picture 3> beside <Picture 1>"
        let inert = L.inert(in: text, known: [], reads: true, carried: 2)
        XCTAssertEqual(inert.map { String(text[$0.range]) }, ["<Picture 3>"])
        XCTAssertEqual(sent(text, reads: true, carried: 2), "the dog of beside <Picture 1>")
    }

    func testAReferenceToAnImageTheRenderDoesNotCarryIsLeftOut() {
        XCTAssertEqual(sent("put the dog of <image3> next to the woman in <image1>", reads: true, carried: 2),
                       "put the dog of next to the woman in <image1>")
        XCTAssertEqual(sent("Picture 2 and image 1, then IMAGE 4", reads: true, carried: 1), "and image 1, then")
        XCTAssertEqual(L.inert(in: "<image 3>", known: [], reads: true, carried: 2).map(\.why), [.image(3)])
        // Under a model that reads none, no image is carried: every reference is left out.
        XCTAssertEqual(sent("image 1 of a cat", reads: false, carried: 0), "of a cat")
        // Not a reference: a number glued to the word, or zero.
        XCTAssertEqual(sent("image2 and image 0", reads: true, carried: 0), "image2 and image 0")
    }

    func testNothingGreyedLeavesTheTextToTheByte() {
        let text = "a  quay,   at night\n\n<image1> stays"
        XCTAssertTrue(L.inert(in: text, known: Set(library.map(\.id)), reads: true, carried: 1).isEmpty)
        XCTAssertEqual(sent(text, reads: true, carried: 1), text)
    }

    func testAModelThatReadsNoImageKeepsTheTextAndTheAtSign() throws {
        // Anima's artists: `@incase` is the model's own word, whatever the library holds.
        let r = try carried("a girl, @incase, @alice", slots(.neutral), reads: false)
        XCTAssertEqual(r.prompt, "a girl, @incase, @alice")
        XCTAssertTrue(r.images.isEmpty)
        XCTAssertNil(refusal("a {@incase|b}", reads: false))
        // An img2img receives its start alone, wherever it sits.
        let start = try L.carry(text: "a dog", slots: slots(.neutral, .start), subjects: library, reads: false, startsFromImage: true).get()
        XCTAssertEqual(start.images, [.plain(1, .start)])
        XCTAssertEqual(start.prompt, "a dog")
    }

    // ── what the rack received before, and receives now ──

    /// **The former Subjects mode, as the rack made it at the click** (`AppState.rewrite`, then `namedJob`): the edit's
    /// images were put aside in that mode (`first` = 1), the model read images, the prompt that of the form's
    /// expansion, and the render read the model's prompt with the subjects' pictures in the order of the rewrite.
    private func formerRack(_ typed: String, reads: Bool) throws -> Request {
        let expanded = try PromptAlternatives(typed).prompts[0]
        let r = try N.rewrite(expanded, subjects: library, reads: reads, first: 1)
        var request = Request(r.prompt, width: 512, height: 512, seed: 42)
        request.references = r.placed.map(picture)
        return request
    }

    /// Now: carry, then what the render reads.
    private func lab(_ typed: String, reads: Bool) throws -> Request {
        let carry = try L.carry(text: typed, slots: [L.Slot<Int>](), subjects: library, reads: reads).get()
        var request = Request(carry.prompt, width: 512, height: 512, seed: 42)
        request.references = carry.images.map { image in
            guard case .subject(let p) = image else { fatalError("a lab without plain image") }
            return picture(p)
        }
        return request
    }

    /// A picture stands for itself by its colour: the subject, the picture and the number are all in it.
    private func picture(_ p: N.Placed) -> ImageRGB {
        let letters = (p.subject.name + p.picture.file).unicodeScalars.reduce(0) { $0 + Int($1.value) }
        let value = Float(letters % 251) / 255 + Float(p.number) / 10
        return ImageRGB(pixels: [Float](repeating: value, count: 12), height: 2, width: 2)
    }

    func testTheLabCarriesExactlyWhatTheFormerSubjectsModeSent() throws {
        for scene in ["@alice in @red-coat on @the-beach",     // three subjects, one picture each
                      "@Bob with a dog at the door",           // one subject with two pictures
                      "a portrait of @alice, then @alice again"] {
            let former = try formerRack(scene, reads: true)
            let carried = try lab(scene, reads: true)
            XCTAssertEqual(carried, former, scene)
            XCTAssertEqual(carried.prompt, former.prompt)
            XCTAssertEqual(carried.references.count, former.references.count)
        }
        XCTAssertEqual(try lab("@Bob with a dog at the door", reads: true).references.count, 2, "one subject, two images")
        XCTAssertEqual(try lab("@alice in @red-coat on @the-beach", reads: true).references.count, 3)
    }

    func testTheSceneWithAGroupIsTheFormerRacksOnceExpanded() throws {
        // The rack expands the group of the prompt the lab carried: each expansion is what the former mode rewrote.
        let typed = "@alice in a {library|greenhouse}"
        let carry = try L.carry(text: typed, slots: [L.Slot<Int>](), subjects: library, reads: true).get()
        let expansions = try PromptAlternatives(carry.prompt).prompts
        XCTAssertEqual(expansions.count, 2)
        for (carried, former) in zip(expansions, try PromptAlternatives(typed).prompts) {
            XCTAssertEqual(carried, try N.rewrite(former, subjects: library, reads: true).prompt)
        }
    }
}
