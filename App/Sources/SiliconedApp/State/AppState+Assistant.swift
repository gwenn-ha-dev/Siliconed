// **What the assistant writes for a request** (`Assistant`), whoever makes it: its prompt over the image (`AssistantPrompt`), once the request is
// sorted into the app's skills (`sort`), and `silicontrol ask`. Its plan, then each step's prompt by its family's « Rewrite », then the first step set in the line.
//
// - **The line changes once all is written, or not at all**: a plan refused, a writing stopped leave it as it was. The first step's prompt
//   is seen coming in the line meanwhile, as « Rewrite »'s is: nothing is launched from it, and a prompt or a model changed there stops it.
// - **What is on the screen is changed** (`AssistantChange`) over the image and not from a terminal, which does not see it: « the same at
//   night » changes the line's recipe and nothing else in it, « take the hat off » is the plan of a picture attached.
// - **Nothing is launched here**: `Prepared.starts` says the user asked for it, whoever asked does it.
// - **Incognito**: the request and the texts are in memory only.

import Foundation
import SiliconedKit

/// A picture that comes with a request, and the word the terminal gave for it.
struct AssistantPicture { let word: String, image: ReferenceImage, bytes: Data? }

/// What the assistant made of a request: `steps` is empty where there is nothing to make, `say` tells why.
struct Prepared {
    struct Step { let plan: Assistant.Step, card: ModelCard, prompt: String }
    let say: String; var starts: Bool; let steps: [Step], picture: AssistantPicture?
    /// What was on the screen as it was asked.
    let asked: AskedOn
    /// The recipe on the screen, changed: there is no step then.
    var changed: Changed?

    struct Changed {
        let change: Assistant.Change
        /// `nil`: as it is.
        let prompt: String?
        /// The image chosen in the gallery, to open first.
        let entry: Entry?
    }
}

/// **What a request is made on**: what the screen showed, its recipe, and the new image begun, in the line or waiting.
struct AskedOn {
    let place: CanvasPlace, entry: Entry?, recipe: LineRecipe?
    /// What « this one » is: the marked images, or the one shown. None under a render, until it is done.
    let targets: [Entry]
    /// Chosen in the gallery: the recipe is that image's, not the line's.
    let inGallery: Bool
    let begun: RecipeDesk<LineRecipe, CanvasPlace>.Begun?
}

/// What it is doing, as it goes.
enum AssistantNews {
    case wrote(PromptWriter.Event)
    /// The plan is there: its first prompt comes.
    case planned(steps: Int)
    case prompted(Prepared.Step)
}

extension AppState {
    /// The assistant is there: switched on in the settings, with a writer to run it, on this Mac.
    var offersAssistant: Bool { assistantOn && hasWriter && mirror == nil }

    /// What it is told is installed.
    var assistantModels: [Assistant.Model] {
        visibleReady.map { card in
            let loras = library.loras(for: card.id)
            return Assistant.Model(card, loras: loras.map(\.name), notes: WriterGesture.shared.notes(of: loras))
        }
    }

    /// What a request made now is made on.
    var askedOn: AskedOn {
        let place = galleryOpen ? chosenEntry.map { .image($0.id) } ?? .nothing : canvasPlace
        // Under a render, the image chosen before it is not what is seen.
        let entry: Entry? = if case .image = place { chosenEntry } else { nil }
        var on = targets
        if case .render = place { on = [] }
        return AskedOn(place: place, entry: entry, recipe: galleryOpen ? entry.map { recipe(of: $0) } : line, targets: on, inGallery: galleryOpen,
                       begun: desk.begun)
    }

    /// Asked while an image rendered, now done: a render that was on the screen is its image; anything else is what it was.
    func onceRendered(_ asked: AskedOn) -> AskedOn {
        guard case .render = asked.place, let r = asked.recipe, r.model == line.model, r.prompt == line.prompt else { return asked }
        return askedOn
    }

    /// **Why what was prepared is no longer for the line**; `nil` when it is. A recipe changed is that of what it was asked on, still there
    /// and as it was; and neither it nor a plan takes the place of a new image begun since.
    func outdated(_ prepared: Prepared) -> WriterRefusal? {
        let now = askedOn, was = prepared.asked
        let begunSince = now.begun.map { $0.id != was.begun?.id || $0.recipe != was.begun?.recipe } ?? false
        let moved = prepared.changed != nil && (now.place != was.place || !was.inGallery && line != was.recipe)
        guard begunSince || moved else { return nil }
        return .init("line_changed", Self.changedSince)
    }
    static var changedSince: String { String(localized: "What was on the screen has changed since: ask again.") }

    /// What it is told is on the screen, with the recipe that is read from, and its prompt as the model reads it (`nil`: a series'). `nil`: nothing is.
    private func assistantShown(_ asked: AskedOn) -> (shown: Assistant.Shown, recipe: LineRecipe, single: String?)? {
        guard let recipe = asked.recipe, asked.entry != nil || !recipe.prompt.isEmpty else { return nil }
        // Its braces as the model reads them, unless they are a series'.
        let variants = try? PromptAlternatives(recipe.prompt, limit: .max).prompts
        let single = variants?.count == 1 ? variants?.first : nil
        let installed = library.loras(for: recipe.model)
        let loras = installed.filter { l in recipe.loras.contains { $0.on && $0.path == l.path } }.map(\.name)
        return (.init(model: recipe.model, name: recipe.modelName, shape: .init(width: recipe.format.width, height: recipe.format.height),
                      loras: visibleReady.contains { $0.id == recipe.model } ? loras : [], prompt: single ?? recipe.prompt), recipe, single)
    }

    /// An image or a recipe was on the screen.
    func assistantSees(_ asked: AskedOn) -> Bool { assistantShown(asked) != nil }

    /// What it is told is there, to sort a request.
    private func assistantNow(_ asked: AskedOn) -> Assistant.Now {
        .init(shown: asked.entry?.ordinal, images: history.map(\.ordinal), models: assistantModels, recipe: assistantSees(asked))
    }

    /// **A request made over the image, sorted**: which of the app's skills it takes.
    func sort(_ wanted: String, on asked: AskedOn, heard: @escaping @MainActor (AssistantNews) -> Void = { _ in }) async throws(WriterRefusal) -> Assistant.Sorted {
        guard let first = visibleReady.first else {
            throw .init("model_absent", String(localized: "No image model is installed to write for."), help: "silicontrol models")
        }
        let answer = try await written(.init(family: first.family, text: Assistant.asked(on: Assistant.toSort(wanted), of: wanted), planning: Assistant.sorting(assistantNow(asked), request: wanted, by: WriterGesture.shared.assistant), form: Assistant.sortingForm(assistantModels), library: library), heard)
        do { return try Assistant.sorted(answer, request: wanted) } catch {
            throw .init("plan", Self.sentence(error, of: .request, makesVideo: true), detail: answer)
        }
    }

    /// **A request under a text of the user's that asks for no skill**: both go as they are, the answer is held to no form, and nothing is run.
    /// `past`: what was said before, told again; its oldest turns are left out where the writer cannot hold them all.
    func converse(_ words: String, after past: [(asked: String, answered: String)], on asked: AskedOn, heard: @escaping @MainActor (AssistantNews) -> Void = { _ in }) async throws(WriterRefusal) -> String {
        guard let family = visibleReady.first?.family ?? PromptWriter.family(in: library) else { throw .absent }
        let system = Assistant.sorting(assistantNow(asked), request: words, by: WriterGesture.shared.assistant)
        // The template is the writer's, whatever image model it writes for.
        if !past.isEmpty, let writer = PromptWriter.family(in: library) ?? Family.allCases.first(where: { $0.traits.manifest.writer.language != nil }) {
            let template: PublishedGeneration.Conversation
            do { template = try PublishedGeneration.named(writer.traits.manifest.pipeline).conversation } catch { throw WriterRefusal(error) }
            for first in past.indices {
                do { return try await written(.init(family: family, text: template.following(Array(past[first...]), words), planning: system, library: library), heard) } catch {
                    guard error.code == "prompt_too_long" else { throw error }
                }
            }
        }
        return try await written(.init(family: family, text: words, planning: system, library: library), heard)
    }

    /// An image of the gallery, to come with a request; `nil` for a video.
    func assistantPicture(_ entry: Entry) async -> AssistantPicture? {
        guard entry.movie == nil, let image = await decodedFromHistory(entry) else { return nil }
        return .init(word: entry.name, image: image, bytes: entry.png)
    }

    /// A file or a PNG dropped or pasted on the assistant's prompt, read off the main thread; `nil`: not an image that can be read.
    func assistantPicture(_ item: DroppedImage) async -> AssistantPicture? {
        switch item {
        case .file(let url):
            let image = await Task.detached(priority: .userInitiated) { ReferenceImage.file(url) }.value
            return image.map { .init(word: url.path, image: $0, bytes: nil) }
        case .png(let data): return await assistantPicture(pixels: data, isPNG: true)
        }
    }

    /// Pixels without a file, read as ⌘V reads them for the line.
    func assistantPicture(pixels: Data, isPNG: Bool) async -> AssistantPicture? {
        await pasted(pixels, isPNG: isPNG).map { .init(word: $0.image.name, image: $0.image, bytes: $0.bytes) }
    }

    /// Everything it is told now, to read.
    var assistantTold: String {
        let asked = askedOn
        return Assistant.everything(now: assistantNow(asked), for: assistantModels, shown: assistantShown(asked)?.shown, wishes: WriterGesture.shared.wishes,
                                    by: WriterGesture.shared.assistant)
    }

    /// **A change of what was on the screen as it was asked, prepared.** `whole`: the request `wanted` is a part of, for what is refused whatever part says it.
    func prepareSeeing(_ wanted: String, whole: String, on asked: AskedOn, heard: @escaping @MainActor (AssistantNews) -> Void = { _ in }) async throws(WriterRefusal) -> Prepared {
        guard let (shown, recipe, single) = assistantShown(asked), let first = visibleReady.first else {
            return try await prepare(wanted, whole: whole, on: asked, heard: heard)
        }
        let entry = asked.entry, models = assistantModels
        let answer = try await written(.init(family: first.family, text: Assistant.asked(on: wanted),
                                             planning: Assistant.instruction(on: shown, for: models, request: wanted, by: WriterGesture.shared.assistant),
                                             form: Assistant.changeForm(on: shown, for: models, request: wanted), library: library),
                                       until: Assistant.isNew, heard)
        var change: Assistant.Change
        do { change = try Assistant.change(answer, on: shown, models: models, request: whole) } catch {
            throw .init("plan", Self.sentence(error, of: .screen, makesVideo: true), detail: "\(error)")
        }
        // Nothing here changes a picture: the image is made again with that change.
        if change.about == .retouch, change.english != nil, !shown.prompt.isEmpty, !models.contains(where: \.edits) { change.about = .same }
        // An image with no prompt has only its picture to start from.
        if change.about == .same, shown.prompt.isEmpty { change.about = .retouch }
        switch change.about {
        case .new: return try await prepare(wanted, whole: whole, on: asked, heard: heard)
        case .retouch, .video:
            var picture: AssistantPicture?
            if let entry { picture = await assistantPicture(entry) }
            return try await prepare(wanted, whole: whole, picture: picture, on: asked, heard: heard)
        case .same: break
        }
        heard(.planned(steps: 1))
        var prompt: String?
        if let english = change.english, recipe.inputs.contains(where: { $0.role == .edited }) {
            prompt = Assistant.amendEdit(shown.prompt, english)
        } else if let english = change.english {
            let text = try await written(.init(family: first.family, text: Assistant.amend(shown.prompt, english), planning: WriterGesture.shared.assistant.sent(.prompt), library: library),
                                         inLine: { Assistant.amended($0) ?? "" }, whole: true, heard)
            guard let amended = Assistant.amended(text), !PromptAlternatives.isStructured(shown.prompt) || PromptAlternatives.isStructured(amended) else {
                throw .init("plan", Self.sentence(.unreadable, of: .prompt, makesVideo: true), detail: text)
            }
            prompt = amended
        }
        // Another family reads another kind of prompt.
        if let card = change.model.flatMap({ id in cards.first { $0.id == id } }), card.family != cards.first(where: { $0.id == recipe.model })?.family {
            prompt = try await written(.init(family: card.family, text: prompt ?? shown.prompt, library: library), inLine: { $0 }, heard)
        }
        if let loras = change.loras {
            let text = prompt ?? shown.prompt
            let triggers = library.loras(for: change.model ?? recipe.model).filter { loras.contains($0.name) }.flatMap(\.triggers).filter { !text.localizedCaseInsensitiveContains($0) }
            if !triggers.isEmpty { prompt = (triggers + [text]).joined(separator: ", ") }
        }
        return Prepared(say: change.say, starts: change.start, steps: [], picture: nil, asked: asked,
                        changed: .init(change: change, prompt: prompt.map { single == nil ? $0 : PromptAlternatives.escaping($0) }, entry: asked.inGallery ? entry : nil))
    }

    /// **The recipe on the screen, with that change alone**: a new image begun from it. Its seed is kept, unless another image is what is asked.
    func mount(_ changed: Prepared.Changed) {
        if let entry = changed.entry {
            open(entry)
            // A new image begun from it may be in the line: its own recipe is the one changed.
            if desk.showsBegun { put(canvasPlace) }
        }
        showLine()
        let change = changed.change
        quietly {
            let was = format, before = loras
            if let model = change.model, model != identifier {
                // The settings kept for that model, but not another image's LoRAs nor its shape.
                identifier = model
                loras = before.filter { slot in compatibleLoras.contains { $0.path == slot.path } }
            }
            if let names = change.loras {
                let installed = library.loras(for: identifier)
                loras = names.compactMap { name in installed.first { $0.name == name }.map { LoRASlot(entering: $0.path) } }
            }
            if let count = change.count { setImages(count) }
            if let shape = change.shape ?? (change.model == nil ? nil : .init(width: was.width, height: was.height)),
               let size = card.flatMap({ shape.format(in: $0.formats) }) {
                _ = setCustomFormat("\(size.width)x\(size.height)")
            }
            if let prompt = changed.prompt { self.prompt = prompt }
            if seedShown { choose(change.another || (change.count ?? 1) > 1 ? .random : .same) }
        }
        lineMoved()
    }

    /// **A request, prepared**: nothing of the line changed yet.
    func prepare(_ wanted: String, whole: String? = nil, picture: AssistantPicture? = nil, on asked: AskedOn? = nil,
                 heard: @escaping @MainActor (AssistantNews) -> Void = { _ in }) async throws(WriterRefusal) -> Prepared {
        let asked = asked ?? askedOn
        let library = library, cards = visibleReady
        guard let first = cards.first else {
            throw .init("model_absent", String(localized: "No image model is installed to write for."), help: "silicontrol models")
        }
        let models = assistantModels
        let attached = picture == nil ? 0 : 1
        let answer = try await written(.init(family: first.family, text: Assistant.request(wanted, attached: attached),
                                             planning: Assistant.instruction(for: models, request: wanted, wishes: WriterGesture.shared.wishes, by: WriterGesture.shared.assistant),
                                             form: Assistant.planForm(models), library: library), heard)
        let plan: Assistant.Plan
        do { plan = try Assistant.plan(answer, models: models, attached: attached, request: whole ?? wanted) } catch {
            throw .init("plan", Self.sentence(error, of: .plan, makesVideo: models.contains(where: \.video)), detail: "\(error)")
        }
        heard(.planned(steps: plan.steps.count))
        var steps: [Prepared.Step] = []
        // What each step's image shows: its prompt, an edit's after that of the image it edits.
        var shown: [String] = []
        for step in plan.steps {
            guard let card = cards.first(where: { $0.id == step.model }) else { continue }
            let prompt = try await prompt(of: step, card: card, picture: picture, before: shown, inLine: steps.isEmpty, heard)
            if case .step(let n, .edit) = step.source { shown.append(Assistant.following(prompt, from: shown[n])) } else { shown.append(prompt) }
            steps.append(.init(plan: step, card: card, prompt: prompt))
            heard(.prompted(steps[steps.count - 1]))
        }
        return Prepared(say: plan.say, starts: plan.start, steps: steps, picture: picture, asked: asked)
    }

    /// **The first step in the line**, a new image begun: its model, its LoRAs alone, its number, its picture or its size, its prompt.
    func mount(_ prepared: Prepared) {
        guard let first = prepared.steps.first else { return }
        let step = first.plan
        newImage()
        identifier = step.model
        let installed = library.loras(for: step.model)
        loras = step.loras.compactMap { name in installed.first { $0.name == name }.map { LoRASlot(entering: $0.path) } }
        setImages(step.count)
        inputs = []
        if case .attached(let use) = step.source, let picture = prepared.picture {
            addInput(picture.image, bytes: picture.bytes, role: use == .edit ? .edited : .start)
        } else if let format = card.flatMap({ step.shape.format(in: $0.formats) }) {
            _ = setCustomFormat("\(format.width)x\(format.height)")
        }
        prompt = first.prompt
    }

    /// What an answer is refused for, where the user can do something about it. `pass`: the one that was asked, whose text may be theirs.
    private static func sentence(_ failure: Assistant.Failure, of pass: Assistant.Pass, makesVideo: Bool) -> String {
        if failure == .unreadable, WriterGesture.shared.assistant.isEdited(pass) {
            return String(localized: "The assistant’s answer can’t be read, perhaps because of your “\(pass.title)” instruction. You can restore ours in Settings › Writer.")
        }
        return switch failure {
        case .minor: String(localized: "No sexual image of anyone under 18.")
        case .noPicture: String(localized: "This works on a picture: add it, then ask again.")
        case .makes(video: true, _) where !makesVideo: String(localized: "No model that makes video is installed.")
        default: String(localized: "The assistant’s answer can’t be followed: say it another way.")
        }
    }

    /// One writing, cancelled with the task that waits for it. `inLine`: what of it is seen in the line as it comes. `until`: enough is written.
    /// `whole`: an answer cut by its limit is refused.
    func written(_ order: WriterGesture.Order, inLine: ((String) -> String)? = nil, until: ((String) -> Bool)? = nil, whole: Bool = false,
                         _ heard: @escaping @MainActor (AssistantNews) -> Void) async throws(WriterRefusal) -> String {
        guard !Task.isCancelled else { throw .cancelled }
        // A render asked between two writings goes first: the writer is refused, as a click would be.
        if let refusal = WriterGesture.shared.refusal(self) { throw refusal }
        var enough: String?, begun: Task<WriterGesture.Written, Error>?
        let writing = WriterGesture.shared.begin(order) { [weak self] event in
            if inLine != nil { self?.rewriting?.follow(event) }
            if case .text(let text) = event {
                if let inLine { self?.rewriting?.text = inLine(text) }
                if enough == nil, until?(text) == true { enough = text; begun?.cancel() }
            }
            heard(.wrote(event))
        }
        begun = writing
        if inLine != nil { rewriting = Rewriting(mine: prompt, model: identifier, task: writing) }
        defer { if inLine != nil, rewriting?.task == writing { rewriting = nil } }
        do {
            let answer: WriterGesture.Written
            do { answer = try await withTaskCancellationHandler { try await writing.value } onCancel: { writing.cancel() } } catch {
                guard let enough, !Task.isCancelled else { throw error }
                return enough
            }
            if whole, answer.tokens >= PromptWriter.mostWritten {
                throw WriterRefusal("prompt_too_long", String(localized: "This prompt is too long for the assistant to change: change it in the line."))
            }
            // Stopped as it ended, there or here: the line is another's already.
            guard !Task.isCancelled, inLine == nil || rewriting?.task == writing else { throw WriterRefusal.cancelled }
            return answer.text
        } catch { throw WriterRefusal(error) }
    }

    /// **The step's prompt**: its words through its family's « Rewrite », the picture it starts from in view, or said by the prompt of the
    /// step that makes it; an edit's as they are, its instruction being short. The words its LoRAs answer to go ahead of it where it lacks them.
    private func prompt(of step: Assistant.Step, card: ModelCard, picture: AssistantPicture?, before: [String], inLine: Bool,
                        _ heard: @escaping @MainActor (AssistantNews) -> Void) async throws(WriterRefusal) -> String {
        var text = step.english
        var order = WriterGesture.Order(family: card.family, text: text, library: library)
        switch step.source {
        case .attached(.edit), .step(_, .edit): break
        case .attached(.start):
            order.starting = picture.map { InputImage(shown: $0.image, bytes: $0.bytes, role: .start) }
            text = try await written(order, inLine: inLine ? { $0 } : nil, heard)
        case .step(let n, .start):
            order.text = Assistant.following(text, from: before[n])
            text = try await written(order, inLine: inLine ? { $0 } : nil, heard)
        case .none: text = try await written(order, inLine: inLine ? { $0 } : nil, heard)
        }
        let triggers = library.loras(for: card.id).filter { step.loras.contains($0.name) }.flatMap(\.triggers)
            .filter { !text.localizedCaseInsensitiveContains($0) }
        return (triggers + [text]).joined(separator: ", ")
    }
}
