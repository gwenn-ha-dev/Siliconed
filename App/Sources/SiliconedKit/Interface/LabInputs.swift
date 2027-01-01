import Foundation

// **The render's inputs: one text, one set of images with their roles, and what the model receives** — the rules,
// without a window.
//
//     the images (AppState.inputs)        the text (AppState.prompt)        the model chosen
//     ┌ 1 edited ┐ ┌ 2 reference ┐ ┌ neutral ┐   "@alice on a quay, at night"     reads images (Qwen-Image-2.1, H3-Image)
//     └──────────┘ └─────────────┘ └─────────┘          │                         reads none (the others)
//          │ the gesture decides, never the words        │ cited, in the order of the text
//          ▼                                             ▼
//     LabInputs.carry ─▶ prompt  "the person in <image3> on a quay, at night\n\nTake only their identity from <image3>: …"
//                        images  1 edited · 2 reference · 3 @alice        ◀ what the render reads, made when it is queued
//
// What the render receives is **exactly what the rack's former Subjects mode made at the click**
// (`NamedSubjects.rewrite`, then the subjects' pictures after the edit's own). The translation is made when the render is
// queued (`AppState.namedJob`), never written back into the text: the text keeps its `@names`. Only the rules are here —
// the rack (`AppState+Inputs.swift`) holds the images.
//
// - **A role is chosen by a gesture, never by the order of the words.** The edited image is image 1 — the one the
//   model edits, whose proportions give the format —, the references come next, and the subjects the text cites
//   take the following places in the order they are first named (`first:` of `NamedSubjects.rewrite`).
// - **Two roles that look alike and are not**: the image Qwen-Image-2.1 *edits* and the image an img2img
//   (Z-Image, Anima, Krea 2, MOSS) *starts from* are two intentions. A change of model never turns one into the other:
//   it would start an img2img nobody asked for. **A change of model never gives a role either**: an image keeps its
//   role, which has no effect where the new model lacks it (`isEffective`) — the window says so, and counts it with the
//   images that do not go (`unused`); back on a model that has it, it works again (`conforming`).
// - **Where an image lands**: under a model that reads images, a newcomer takes the next place (edited, then references)
//   — no count bounds them, the render is refused past its encoder's longest sequence or memmax —; elsewhere it is
//   neutral: dropping a picture to describe it must not turn the next render into an img2img (`defaultRole`).
// - **A model that reads no images** (`reads` false) keeps the text as typed — `@` is then its own character (Anima's
//   artists) — and receives, at most, its starting image; only the `@names` of the library's subjects are left out.
// - **What is greyed does not go** (`inert`, `sent`): a subject's `@name` under a model that reads no image, a reference to
//   an image the render does not carry (`<image3>`, `image 3`, `Picture 3` with two images). The field greys them, the
//   model's prompt leaves them out with the space before them; the typed text keeps them, for when they are read again.
// - **A `@` inside a `{a|b}` group is refused**: the rack expands the group, and each expansion would need its own
//   translation. A group without `@` goes through as it is.
package enum LabInputs {
    // MARK: Roles

    /// What the render makes of an image.
    package enum Role: String, CaseIterable, Sendable {
        /// The image the model edits (Qwen-Image-2.1): image 1, one only, and it gives the format.
        case edited
        /// Context the model sees: the images after the edited one.
        case reference
        /// The image an img2img re-noises and denoises (Z-Image, Anima, Krea 2, MOSS): one only, its proportions choose the
        /// format among the model's. Under a model that holds its frames, a video's first frame.
        case start
        /// The last frame a video ends on, under a model that holds its frames (`endsOnImage`): one only, after the start.
        case end
        /// Nothing: the image waits — to be described, or given a role.
        case neutral

        /// Whether the render receives it.
        package var isSent: Bool { self != .neutral }
    }

    /// **Whether a role does something under a model**: offered by it, and not neutral.
    package static func isEffective(_ role: Role, reads: Bool, startsFromImage: Bool = false, endsOnImage: Bool = false) -> Bool {
        role.isSent && roles(reads: reads, startsFromImage: startsFromImage, endsOnImage: endsOnImage).contains(role)
    }

    /// **The images that do not go to the render**: neutral, or with a role the model lacks.
    package static func unused<ID>(_ slots: [Slot<ID>], reads: Bool, startsFromImage: Bool = false, endsOnImage: Bool = false) -> Int {
        slots.filter { !isEffective($0.role, reads: reads, startsFromImage: startsFromImage, endsOnImage: endsOnImage) }.count
    }

    /// An image, by whatever names it in the window.
    package struct Slot<ID: Hashable & Sendable>: Sendable {
        package var id: ID
        package var role: Role
        package init(id: ID, role: Role) { self.id = id; self.role = role }
    }

    /// **The roles a model offers**: edited, reference, neutral when it reads images (`reads`); the start and
    /// neutral when it reads none but starts from an image (`startsFromImage`, img2img), the end too when it holds its
    /// frames (`endsOnImage`, a video's first and last); neutral otherwise.
    package static func roles(reads: Bool, startsFromImage: Bool = false, endsOnImage: Bool = false) -> [Role] {
        if reads { return [.edited, .reference, .neutral] }
        guard startsFromImage else { return [.neutral] }
        return endsOnImage ? [.start, .end, .neutral] : [.start, .neutral]
    }

    /// **The role of an image just dropped**: under a model that reads images, the edited place if it is free, a
    /// reference otherwise; with a model that reads no image, neutral — an img2img model's included: its start is a
    /// gesture, never a default.
    package static func defaultRole<ID>(adding slots: [Slot<ID>], reads: Bool) -> Role {
        guard reads else { return .neutral }
        return slots.contains { $0.role == .edited } ? .reference : .edited
    }

    /// **Gives `id` a role.** The edited image, the start and the end are unique: choosing one for an image makes the
    /// previous edited image a reference, the previous start or end neutral.
    package static func assigning<ID>(_ role: Role, to id: ID, in slots: [Slot<ID>]) -> [Slot<ID>] {
        var out = slots
        guard let i = out.firstIndex(where: { $0.id == id }) else { return out }
        if role == .edited { for j in out.indices where out[j].role == .edited { out[j].role = .reference } }
        if role == .start || role == .end { for j in out.indices where out[j].role == role { out[j].role = .neutral } }
        out[i].role = role
        return out
    }

    /// **After a change of model**: each image keeps its role — never another one, even where the new model lacks it
    /// (it then has no effect: `isEffective`); a second edited image (never made by the window) becomes a reference, a
    /// second start or end neutral.
    package static func conforming<ID>(_ slots: [Slot<ID>]) -> [Slot<ID>] {
        var out = slots
        var edited = false, started = false, ended = false
        for i in out.indices {
            if out[i].role == .edited {
                if edited { out[i].role = .reference }
                edited = true
            }
            if out[i].role == .start {
                if started { out[i].role = .neutral }
                started = true
            }
            if out[i].role == .end {
                if ended { out[i].role = .neutral }
                ended = true
            }
        }
        return out
    }

    // MARK: What the render receives

    /// What stops a render from being queued, each said in one sentence by the rack.
    package enum Refusal: Error, Equatable, Sendable {
        /// A `@name` the library does not know, or a subject without a picture.
        case subject(NamedSubjects.Failure)
        /// `@name` inside a `{a|b}` group.
        case mentionInGroup(name: String)
    }

    /// One image of the render, numbered by its place in `Carry.images` (from 1).
    package enum Image<ID: Hashable & Sendable>: Equatable, Sendable {
        case plain(ID, Role)
        case subject(NamedSubjects.Placed)
    }

    /// **What the render receives**: made when it is queued, never shown as text in the rack.
    package struct Carry<ID: Hashable & Sendable>: Equatable, Sendable {
        /// The prompt the model reads: the text, its `@names` translated (`image 2`, a legend after) — before the greyed
        /// words leave it, when the render is queued (`sent`).
        package let prompt: String
        /// The images in the order of their numbers, the first one giving the format.
        package let images: [Image<ID>]
        /// The subjects cited, in order of first appearance.
        package let cited: [NamedSubjects.Subject]
    }

    /// **Translates the text and numbers the images.** `reads`: the model aimed at reads images; `subjects` the
    /// library. The edited image goes first, then the references in their order,
    /// then the subjects the text cites. A model that reads none but starts from an image (`startsFromImage`) receives the
    /// text as typed and its start alone — then its end, where it holds its frames (`endsOnImage`): a video's
    /// `<Picture 1>` and `<Picture 2>`, or `<Picture 1>` for an end alone.
    package static func carry<ID>(text: String, slots: [Slot<ID>], subjects: [NamedSubjects.Subject],
                                  reads: Bool, citation: ImageCitation = .tag, startsFromImage: Bool = false,
                                  endsOnImage: Bool = false) -> Result<Carry<ID>, Refusal> {
        guard reads else {
            let held: [Role] = !startsFromImage ? [] : endsOnImage ? [.start, .end] : [.start]
            let images = held.compactMap { role in slots.first { $0.role == role }.map { Image<ID>.plain($0.id, role) } }
            return .success(Carry(prompt: text, images: images, cited: []))
        }
        let edited = slots.filter { $0.role == .edited }
        let references = slots.filter { $0.role == .reference }
        let plain = (edited + references).map { Image<ID>.plain($0.id, $0.role) }

        let found = NamedSubjects.mentions(in: text)
        if let inGroup = found.first(where: { isInsideGroup($0, in: text) }) {
            return .failure(.mentionInGroup(name: inGroup.name))
        }
        let rewritten: NamedSubjects.Rewritten
        do {
            rewritten = try NamedSubjects.rewrite(text, subjects: subjects, reads: reads, first: plain.count + 1, citation: citation)
        } catch {
            return .failure(.subject(error))
        }
        return .success(Carry(prompt: rewritten.prompt, images: plain + rewritten.placed.map { .subject($0) },
                              cited: rewritten.cited))
    }

    /// Whether the mention sits between an unescaped `{` and its `}`, read as `PromptAlternatives` reads them: a
    /// backslash takes the character after it, whatever it is (`\{` is a literal brace, `\\{` a backslash kept and a
    /// group opened). An unbalanced prompt is the rack's to refuse: nothing is inside a group then.
    private static func isInsideGroup(_ mention: NamedSubjects.Mention, in text: String) -> Bool {
        guard (try? PromptAlternatives(text, limit: .max)) != nil else { return false }
        var open = false
        var i = text.startIndex
        while i < mention.range.lowerBound {
            let c = text[i]
            if c == "\\" {
                let next = text.index(after: i)
                i = next < text.endIndex ? text.index(after: next) : next
                continue
            } else if c == "{" {
                open = true
            } else if c == "}" {
                open = false
            }
            i = text.index(after: i)
        }
        return open
    }

    // MARK: What is greyed does not go

    /// **A word of the text the render does not send**, and why.
    package struct Inert: Equatable, Sendable {
        package enum Why: Equatable, Sendable {
            /// A subject of the library, under a model that reads no image.
            case subject
            /// A reference to image N, past those the render carries.
            case image(Int)
        }
        package let range: Range<String.Index>
        package let why: Why
    }

    /// `<image3>`, `<Picture 3>` (the two `ImageCitation`s), `image 3`, `Picture 3` (prose), in any case: a tag whole, its
    /// angle brackets with it.
    private static let imageReference = try! NSRegularExpression(
        pattern: "<(?:image|picture)\\s*([0-9]+)>|\\b(?:image|picture)\\s+([0-9]+)\\b", options: [.caseInsensitive])

    /// **The words the model does not read**, in the order of the text: under a model that reads no image (`reads` false),
    /// every `@name` the library knows (`known`: the subjects' keys, `NamedSubjects.key`); under any model, a reference to an
    /// image past the `carried` ones (the edit's images and the subjects' pictures). Another `@` is the model's own text.
    package static func inert(in text: String, known: Set<String>, reads: Bool, carried: Int) -> [Inert] {
        var found: [Inert] = []
        if !reads {
            for m in NamedSubjects.mentions(in: text) where known.contains(NamedSubjects.key(m.name)) {
                found.append(Inert(range: m.range, why: .subject))
            }
        }
        let all = NSRange(text.startIndex..., in: text)
        for match in imageReference.matches(in: text, range: all) {
            let group = match.range(at: 1).location != NSNotFound ? match.range(at: 1) : match.range(at: 2)
            guard let digits = Range(group, in: text), let n = Int(text[digits]), n >= 1, n > carried,
                  let range = Range(match.range, in: text), !found.contains(where: { $0.range.overlaps(range) }) else { continue }
            found.append(Inert(range: range, why: .image(n)))
        }
        return found.sorted { $0.range.lowerBound < $1.range.lowerBound }
    }

    /// **The text the model reads**: `text` without its inert words, each taking the space before it (or after it, at the
    /// start of a line). Nothing inert: `text` itself, to the byte.
    package static func sent(_ text: String, leaving inert: [Inert]) -> String {
        guard !inert.isEmpty else { return text }
        // In UTF-16 offsets, from the end: the indices of `text` are not read in a string being cut.
        let out = NSMutableString(string: text)
        for word in inert.sorted(by: { $0.range.lowerBound > $1.range.lowerBound }) {
            var r = NSRange(word.range, in: text)
            if r.location > 0, out.character(at: r.location - 1) == 0x20 {
                r.location -= 1; r.length += 1
            } else if r.location + r.length < out.length, out.character(at: r.location + r.length) == 0x20 {
                r.length += 1
            }
            out.deleteCharacters(in: r)
        }
        return out as String
    }
}
