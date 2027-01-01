// **The assistant's prompt, over the image** (`AssistantPrompt`): what is asked in it, what is answered, and when it goes.
//
// - **It goes once all is clear**: the line set, or the render launched. It stays while it works, and when it has something to say or waits
//   for a word; it never comes back by itself: its button says that an answer waits (`waits`).
// - **It opens empty**, unless an answer waits or is being made. ↑ in the empty field brings the thread back.
// - **It launches when the request asks for it** (`Prepared.starts`), one image; several steps wait for Return, then render one after the
//   other (`run`), the assistant gone. One that fails is said where they were announced, and the button has its dot.
// - **It is asked at any time**: while an image renders, the request is taken and answered once that image is done, the queue held meanwhile
//   (`AppState.holdQueue`).
// - **A request is sorted first** (`AppState.sort`), then done skill by skill (`proceed`): what makes or changes an image is written, everything
//   else is a command (`AssistantHand`). What takes images out of the gallery, or starts several renders, waits for Return. No skill: the app
//   says it does not do that, and where it is done.
// - **Under a text of the user's that asks for no skill, it converses** (`AppState.converse`): the answer is shown, nothing run nor rendered.
// - **A picture can come with a request** (`attach`): dropped or pasted on the prompt. It is not sorted — the sorting sees the gallery
//   alone — and goes straight to the plan, as `silicontrol ask --image` does.
// - **Incognito**: the thread and the picture are in memory only, gone with the app.

import AppKit
import Observation
import SiliconedKit

@MainActor @Observable
final class AssistantModel {
    static let shared = AssistantModel()

    struct Exchange: Identifiable {
        let id = UUID()
        let asked: String
        /// The picture that came with it, small: a thread that held the pixels would grow by them at each request.
        var vignette: NSImage?
        /// `nil` while it works.
        var answer: String?
        /// The images it works on, small: a wrong one is seen at once. A few, for the same reason.
        var touched: [NSImage] = []
        static let mostTouched = 8
        /// Several steps, in order: what each makes, with which model.
        var steps: [Step] = []
        /// What Return does now.
        var hint: String?
        /// A turn of a conversation, told again at the next while it is in sight.
        var said = false

        struct Step: Identifiable {
            enum State { case waiting, rendering, done, failed }
            let id: Int, what: String, model: String
            /// How long it should take; `nil`, never measured here.
            var seconds: Double?
            var state = State.waiting
        }
    }

    enum Doing: Equatable { case waiting, machine, loading(Double), choosing, writing, acting }

    private(set) var open = false
    var draft = "" { didSet { if draft != oldValue { notice = nil } } }
    private(set) var thread: [Exchange] = []
    /// The first exchange shown.
    private(set) var from = 0
    private(set) var doing: Doing?
    /// An answer came while it was closed.
    private(set) var waits = false
    /// Why what is typed cannot be asked now, or why a picture was not taken: the draft stays.
    private(set) var notice: String?
    /// What goes with the next request: one, the last brought.
    private(set) var picture: AssistantPicture?
    /// Counts the pictures brought: a slow reading does not take the place of a later one, nor come back to a prompt closed since.
    @ObservationIgnored private var brought = 0
    /// Return waits for it: the request would leave without its picture.
    @ObservationIgnored private var reading = false
    /// The picture of the request under way, for ⌘. to give back.
    @ObservationIgnored private var sent: AssistantPicture?

    @ObservationIgnored private var work: Task<Void, Never>?
    /// What waits for Return: steps, the first set in the line, and what is done to what they make; or skills, the first on these images.
    private enum Ready { case steps(Prepared, then: [Assistant.Call]), calls([Assistant.Call], [Entry], AskedOn) }
    @ObservationIgnored private var ready: Ready?
    /// What was done for the request under way.
    @ObservationIgnored private var told: [String] = []
    /// The exchange whose steps render.
    private var running: Exchange.ID?
    /// How long its last words stay before it goes.
    @ObservationIgnored var farewell = Duration.seconds(1.4)

    var shown: ArraySlice<Exchange> { thread.dropFirst(from) }
    var works: Bool { doing != nil }

    func show(_ app: AppState) {
        guard !open, app.offersAssistant, app.cropping == nil else { return }
        LineModel.shared.close()
        from = thread.count - (waits || works || ready != nil || running != nil && running == thread.last?.id ? 1 : 0)
        (open, waits, notice) = (true, false, nil)
    }

    /// Closed by hand: what it does goes on.
    func close() {
        guard open else { return }
        open = false
        draft = ""
        removePicture()
    }

    // MARK: Its picture

    @discardableResult
    func attach(_ item: DroppedImage, _ app: AppState) -> Task<Void, Never> {
        let words = if case .file(let url) = item { String(localized: "This image can’t be read: \(url.lastPathComponent).") }
            else { String(localized: "This image can’t be read") }
        return take(orSay: words) { await app.assistantPicture(item) }
    }

    /// Pixels without a file, as the pasteboard holds them: TIFF from most apps.
    func attach(pixels: Data, isPNG: Bool, _ app: AppState) {
        take(orSay: String(localized: "This image can’t be read")) { await app.assistantPicture(pixels: pixels, isPNG: isPNG) }
    }

    func removePicture() {
        brought += 1
        (picture, reading) = (nil, false)
    }

    @discardableResult
    private func take(orSay words: String, _ read: @escaping @MainActor () async -> AssistantPicture?) -> Task<Void, Never> {
        brought += 1
        reading = true
        let mine = brought
        return Task {
            let new = await read()
            guard mine == brought, open else { return }
            reading = false
            if let new { (picture, notice) = (new, nil) } else { notice = words }
        }
    }

    func toggle(_ app: AppState) { open ? close() : show(app) }

    /// ↑ in the empty field.
    func showThread() { from = 0 }

    /// **Return**: what is typed is asked; nothing typed, what waits for it is launched.
    func submit(_ app: AppState) {
        let wanted = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !works, !reading else { return }
        guard !wanted.isEmpty else { return launchReady(app) }
        if let refusal = WriterGesture.shared.refusal(app), refusal.code != "busy" { notice = refusal.problem.title; return }
        forgetReady()
        // A conversation is read from its beginning.
        if !WriterGesture.shared.assistant.converses || !shown.contains(where: \.said) { from = thread.count }
        let attached = picture
        thread.append(Exchange(asked: wanted, vignette: attached?.image.vignette))
        draft = ""
        (picture, sent) = (nil, attached)
        doing = app.inProgress ? .waiting : .choosing
        let exchange = thread[thread.count - 1].id, on = app.askedOn
        begin(exchange, app) { [self] in
            try await free(app)
            let asked = app.onceRendered(on)
            if WriterGesture.shared.assistant.converses {
                // A picture goes to the plan, which renders: a conversation runs nothing.
                if attached != nil { doing = nil; return answer(String(localized: "Your instruction makes a conversation: it doesn’t see pictures."), to: exchange) }
                let past = shown.filter(\.said).map { (asked: $0.asked, answered: $0.answer ?? "") }
                let words = try await app.converse(wanted, after: past, on: asked) { [weak self] in self?.follow($0) }
                doing = nil
                if let i = thread.firstIndex(where: { $0.id == exchange }) { thread[i].said = true }
                return answer(words, to: exchange)
            }
            if let attached {
                let prepared = try await app.prepare(wanted, picture: attached, on: asked) { [weak self] in self?.follow($0) }
                doing = nil
                return await settle(prepared, [], then: [], exchange, wanted, app)
            }
            let sorted = try await app.sort(wanted, on: asked) { [weak self] in self?.follow($0) }
            // An image told by what it shows: before anything is done, of the rest either.
            guard !sorted.calls.isEmpty, !sorted.named else { doing = nil; return answer(sorted.named ? AssistantHand.unseen : AssistantHand.elsewhere, to: exchange) }
            try await proceed(sorted.calls, on: asked, exchange, wanted, app)
        }
    }

    /// Its work, the queue held for the writer until it is let go (`holds`). `asks`: it is the request itself, which goes back to the field when it is
    /// stopped before anything was done.
    private func begin(_ exchange: Exchange.ID, asks: Bool = true, _ app: AppState, _ does: @escaping @MainActor () async throws -> Void) {
        told = []
        hold(true, app)
        work = Task {
            defer { hold(false, app); sent = nil }
            do { try await does() } catch {
                doing = nil
                let refusal = WriterRefusal(error)
                // What was done before is said, stopped or not.
                if refusal.code != "cancelled" { finished(exchange, told + [refusal.problem.title]) }
                else if told.isEmpty, asks { stopped(exchange) } else { finished(exchange, told) }
            }
        }
    }

    @ObservationIgnored private var holds = false
    private func hold(_ on: Bool, _ app: AppState) {
        guard on != holds else { return }
        holds = on
        if on { app.holdQueue() } else { app.releaseQueue() }
    }

    /// The image under way, and those of the same engine call, waited for.
    private func free(_ app: AppState) async throws {
        while app.inProgress { try await Task.sleep(for: .milliseconds(50)) }
        doing = .choosing
    }

    // MARK: Skill by skill

    /// **The skills, one after the other.** `asked`: what was on the screen as it was asked, whatever is looked at since; `result`: what the one
    /// before gave; `agreed`: the images the first was agreed to by Return.
    private func proceed(_ calls: [Assistant.Call], on asked: AskedOn, from result: [Entry] = [], agreed: [Entry]? = nil, _ exchange: Exchange.ID,
                         _ wanted: String, _ app: AppState) async throws {
        var left = calls, asked = asked, result = result, agreed = agreed
        let hand = AssistantHand(app)
        while let call = left.first {
            try Task.checkCancellation()
            left.removeFirst()
            let entries: [Entry]
            do throws(AssistantHand.Missing) { entries = try hand.images(call.on, asked: asked, result: result) } catch {
                // The line, not rendered yet, is on the screen too; nothing there, « the same at night » was a scene of its own making (28/12).
                guard call.on == .shown, call.writes, app.assistantSees(asked) else { return finished(exchange, told + [error.words]) }
                entries = []
            }
            switch call.skill {
            case .make, .change:
                hold(true, app)
                try await free(app)
                var prepared: Prepared
                if call.skill == .change {
                    if let entry = entries.first, entry.id != asked.entry?.id {
                        app.open(entry)
                        asked = app.askedOn
                    }
                    prepared = try await app.prepareSeeing(call.of ?? wanted, whole: wanted, on: asked) { [weak self] in self?.follow($0) }
                } else {
                    let picture: AssistantPicture? = if let entry = entries.first, call.on != .result { await app.assistantPicture(entry) } else { nil }
                    prepared = try await app.prepare(call.of ?? wanted, whole: wanted, picture: picture, on: asked) { [weak self] in self?.follow($0) }
                }
                if call.later { prepared.starts = false }
                doing = nil
                return await settle(prepared, call.settings, then: left, exchange, wanted, app)
            default: break
            }
            hold(false, app)
            if !entries.isEmpty, let i = thread.firstIndex(where: { $0.id == exchange }) {
                thread[i].touched = entries.prefix(Exchange.mostTouched).map { NSImage(cgImage: $0.vignette, size: .zero) }
            }
            if agreed == nil, let question = hand.question(call, entries) {
                doing = nil
                guard thread.last?.id == exchange else { return finished(exchange, told + [String(localized: "The rest was not done: ask again.")]) }
                ready = .calls([call] + left, entries, asked)
                return answer(([thread[thread.count - 1].answer].compactMap { $0 } + told).joined(separator: "\n"), steps: thread[thread.count - 1].steps, hint: question, to: exchange)
            }
            // Agreed on those images: not on one come since, nor on one kept since.
            let on = agreed.map { kept in kept.filter { k in entries.contains { $0.id == k.id } } } ?? entries
            agreed = nil
            if thread.last?.id == exchange, doing != nil { doing = .acting }
            let watch = RenderWatch(app), place = app.askedOn.place, line = app.line
            let done = await hand.run(call, on: on)
            // What it put on the screen is what the next one is asked on.
            if app.askedOn.place != place || app.line != line { asked = app.askedOn }
            if done.failed { try Task.checkCancellation() }
            told += [done.said].filter { !$0.isEmpty } + done.refused
            result = done.images
            guard !done.failed, done.refused.isEmpty || !left.contains(where: { $0.on == .result }) else { return finished(exchange, told, refused: true) }
            if !done.jobs.isEmpty, left.contains(where: { $0.on == .result }) {
                // The renders take their time: it goes, and does the rest once they are there.
                finished(exchange, told, refused: false)
                follow(watch, done.jobs, then: left, on: asked, exchange, wanted, app)
                return
            } else if left.isEmpty { finished(exchange, told, refused: !done.refused.isEmpty) }
        }
    }

    /// What was done, said where it was asked: it goes, unless something was refused.
    private func finished(_ exchange: Exchange.ID, _ words: [String], refused: Bool = true) {
        guard let i = thread.firstIndex(where: { $0.id == exchange }) else { return }
        let all = ([thread[i].answer].compactMap { $0 } + words).filter { !$0.isEmpty }.joined(separator: "\n")
        guard i == thread.count - 1 else { thread[i].answer = all; return waits = waits || refused && !open }
        doing = nil
        if refused { answer(all, steps: thread[i].steps, to: exchange) } else { leave(all, exchange) }
    }

    /// **⌘.**: the line is as it was, the request back in the field, its picture with it.
    func stop() { work?.cancel() }

    private func stopped(_ exchange: Exchange.ID) {
        guard let last = thread.last, last.id == exchange else { return }
        thread.removeLast()
        from = min(from, thread.count)
        guard open, draft.isEmpty else { return }
        draft = last.asked
        if picture == nil, !reading { picture = sent }
    }

    private func follow(_ news: AssistantNews) {
        switch news {
        // A prompt being written says its own wait in the line.
        case .wrote(.waiting): if doing != .writing { doing = .machine }
        case .wrote(.loading(let fraction)): if case .writing = doing {} else { doing = .loading(fraction) }
        case .wrote(.text): switch doing { case .loading, .machine: doing = .choosing; default: break }
        case .wrote: break
        case .planned(let steps): if steps > 0 { doing = .writing }
        case .prompted: break
        }
    }

    /// **What was written, set in the line** with the settings said beside it; launched when asked for, `rest` then done to what comes of it.
    private func settle(_ prepared: Prepared, _ settings: [[String]], then rest: [Assistant.Call], _ exchange: Exchange.ID, _ wanted: String, _ app: AppState) async {
        guard prepared.changed != nil || !prepared.steps.isEmpty else { return finished(exchange, told + [prepared.say]) }
        if let refusal = app.outdated(prepared) { return finished(exchange, told + [refusal.problem.title]) }
        // « This one », after what is made here, is what was made.
        let rest = rest.map { call in var call = call; if call.on == .shown { call.on = .result }; return call }
        if let changed = prepared.changed { app.mount(changed) } else { app.mount(prepared) }
        var words = told + [prepared.say], refused = false
        if !settings.isEmpty {
            let done = await AssistantHand(app).set(settings)
            words += [done.said] + done.refused
            refused = !done.refused.isEmpty
        }
        let said = words.filter { !$0.isEmpty }.joined(separator: "\n")
        // Not the image asked for: seen first.
        if refused { return finished(exchange, [said]) }
        if prepared.steps.count > 1 {
            // Something else was asked meanwhile, and may wait for the same Return.
            guard thread.last?.id == exchange else { return finished(exchange, [said, String(localized: "The rest was not done: ask again.")]) }
            ready = .steps(prepared, then: rest)
            let seconds = app.estimates(of: prepared), total = seconds.compactMap { $0 }
            return answer(said, steps: prepared.steps.enumerated().map { .init(id: $0 + 1, what: $1.plan.english, model: $1.card.name, seconds: seconds[$0]) },
                          hint: total.count == seconds.count ? String(localized: "Return generates them one after the other: about \(Figures.duration(total.reduce(0, +))).")
                              : String(localized: "Return generates them one after the other."), to: exchange)
        }
        guard prepared.starts else { return leave(said, exchange) }
        guard !rest.isEmpty, app.blocker == nil else { return launch(app, saying: said, exchange) }
        let watch = RenderWatch(app), before = app.lastJob, prompt = app.prompt, launched = app.render()
        leave(said, exchange)
        let asked = app.askedOn
        Task {
            _ = await launched?.value
            let jobs = jobs(after: before, prompt, app)
            guard !jobs.isEmpty else { return finished(exchange, [app.problem?.title ?? ""]) }
            follow(watch, jobs, then: rest, on: asked, exchange, wanted, app)
        }
    }

    /// `rest`, once the renders `watch` listens to have ended.
    private func follow(_ watch: RenderWatch, _ jobs: Set<Int>, then rest: [Assistant.Call], on asked: AskedOn, _ exchange: Exchange.ID, _ wanted: String, _ app: AppState) {
        Task {
            switch await watch.end(of: jobs, holding: false) {
            case .stopped: return
            case .failed(let problem): finished(exchange, [problem.title])
            case .image: await carryOn(rest, watch.made(of: jobs), on: asked, exchange, wanted, app)
            }
        }
    }

    /// What was asked of images, once they are there.
    func carryOn(_ rest: [Assistant.Call], _ made: [Entry], on asked: AskedOn, _ exchange: Exchange.ID, _ wanted: String, _ app: AppState) async {
        // Another request is being answered: its words are not these.
        while works { try? await Task.sleep(for: .milliseconds(100)) }
        doing = .acting
        begin(exchange, asks: false, app) { [self] in
            try await proceed(rest, on: asked, from: made, exchange, wanted, app)
            doing = nil
        }
        await work?.value
    }

    /// The jobs « Generate » made of the line.
    private func jobs(after before: Int, _ prompt: String, _ app: AppState) -> Set<Int> {
        Set((app.file + app.train + [app.currentJob].compactMap { $0 } + app.awaitingLicense + app.completed.values.map(\.job))
            .filter { $0.ordinal > before && $0.settings.prompt == prompt }.map(\.ordinal))
    }

    private func launchReady(_ app: AppState) {
        guard let waiting = ready, let exchange = thread.last else { return }
        forgetReady()
        switch waiting {
        case .calls(let calls, let entries, let asked):
            doing = .acting
            thread[thread.count - 1].answer = nil
            let words = exchange.answer ?? ""
            begin(exchange.id, asks: false, app) { [self] in
                told = [words].filter { !$0.isEmpty }
                try await proceed(calls, on: asked, from: entries, agreed: entries, exchange.id, exchange.asked, app)
            }
        case .steps(let prepared, let rest):
            // Another prompt typed in the line since: no longer what was prepared.
            let words = exchange.answer ?? ""
            guard app.prompt == prepared.steps[0].prompt else {
                return answer([words, AppState.changedSince].filter { !$0.isEmpty }.joined(separator: "\n"), to: exchange.id)
            }
            if let reason = app.blocker { return answer([words, reason].filter { !$0.isEmpty }.joined(separator: "\n"), steps: exchange.steps, to: exchange.id) }
            run(prepared, then: rest, exchange.id, exchange.asked, app)
            leave(words, exchange.id)
        }
    }

    /// **The steps, one after the other**: the first as « Generate » renders the line, each next from the image it names, ahead of what waits.
    /// Stopped by hand, the ones after it are not rendered.
    private func run(_ prepared: Prepared, then rest: [Assistant.Call], _ exchange: Exchange.ID, _ wanted: String, _ app: AppState) {
        running = exchange
        let asked = app.askedOn
        let last = prepared.steps.count - 1
        // Listening before « Generate » is asked.
        var watch = RenderWatch(app)
        let before = app.lastJob, launched = app.render()
        Task {
            var made: [Entry] = []
            defer { if running == exchange { running = nil } }
            mark(exchange, 0, .rendering)
            _ = await launched?.value
            var jobs = jobs(after: before, prepared.steps[0].prompt, app)
            // The queue refused it: said already where it says such things.
            guard !jobs.isEmpty else { return failed(exchange, 0, app.problem?.title) }
            for i in prepared.steps.indices {
                // Held as its last image comes: nothing passes between a step and the next.
                let end = await watch.end(of: jobs, holding: i < last)
                defer { if i < last { app.releaseQueue() } }
                switch end {
                case .stopped: return mark(exchange, i, .waiting)
                case .failed(let problem): return failed(exchange, i, problem.title)
                case .image(let entry): made.append(entry)
                }
                mark(exchange, i, .done)
                guard i < last else {
                    if !rest.isEmpty { await carryOn(rest, [made[last]], on: asked, exchange, wanted, app) }
                    return
                }
                mark(exchange, i + 1, .rendering)
                do {
                    let step = prepared.steps[i + 1]
                    let picture: ReferenceImage? = switch step.plan.source {
                    case .none: nil
                    case .attached: prepared.picture?.image
                    case .step(let n, _): await app.decodedFromHistory(made[n])
                    }
                    let job = try app.job(of: step, side: picture.map { ($0.width, $0.height) }, picture: picture, ordinal: app.nextJobNumber())
                    watch = RenderWatch(app)
                    jobs = [job.ordinal]
                    try await app.enqueue([job], .next)
                } catch { return failed(exchange, i + 1, Problem(error).title) }
            }
        }
    }

    private func mark(_ exchange: Exchange.ID, _ step: Int, _ state: Exchange.Step.State) {
        guard let i = thread.firstIndex(where: { $0.id == exchange }), thread[i].steps.indices.contains(step) else { return }
        thread[i].steps[step].state = state
    }

    /// What stopped the steps, under the words that announced them.
    private func failed(_ exchange: Exchange.ID, _ step: Int, _ reason: String?) {
        mark(exchange, step, .failed)
        guard let i = thread.firstIndex(where: { $0.id == exchange }) else { return }
        thread[i].answer = [thread[i].answer, String(localized: "Step \(step + 1) did not render."), reason].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: "\n")
        waits = !open
    }

    /// What stops a render is said, and it stays.
    private func launch(_ app: AppState, saying words: String, _ exchange: Exchange.ID) {
        if let reason = app.blocker { return finished(exchange, [words, reason]) }
        app.render()
        leave(words, exchange)
    }

    private func forgetReady() {
        ready = nil
        if !thread.isEmpty { thread[thread.count - 1].hint = nil }
    }

    /// An answer to read, where it was asked: it stays, or its button says so.
    private func answer(_ words: String, steps: [Exchange.Step] = [], hint: String? = nil, to exchange: Exchange.ID) {
        guard let i = thread.firstIndex(where: { $0.id == exchange }) else { return }
        (thread[i].answer, thread[i].steps, thread[i].hint) = (words, steps, hint)
        waits = !open
    }

    /// Its last words, then it goes — unless something else is being typed.
    private func leave(_ words: String, _ exchange: Exchange.ID) {
        guard let i = thread.firstIndex(where: { $0.id == exchange }) else { return }
        thread[i].answer = words
        guard open, i == thread.count - 1 else { return }
        let id = exchange
        Task {
            try? await Task.sleep(for: farewell)
            // A step refused at once has its reason to be read.
            if let last = thread.last, last.id == id, draft.isEmpty, picture == nil, !reading, !works, !last.steps.contains(where: { $0.state == .failed }) { close() }
        }
    }
}
