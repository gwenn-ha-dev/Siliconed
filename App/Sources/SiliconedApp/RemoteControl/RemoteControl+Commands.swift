// The remote control's commands of the library and the queue (import, install, subjects, cancel, clear, compiled),
// each answering one `silicontrol` verb.

import AppKit
import Foundation
import Measurement
import Observation
import SiliconedKit
import SilicontrolHelp

extension RemoteControl {
    // ── import, install ──

    /// **`import <file.safetensors>…`**: the window's import (`AppState.perform`). Every file is recognized before
    /// anything is copied, so that a refusal — not a model nor a LoRA of a family, a model whose family is not
    /// installed — comes back as the command's failure and not as a sentence in a window nobody looks at.
    func importing(_ arguments: [String], cwd: String) async throws -> [String: Any] {
        // A file whose name begins with `--` goes after a lone `--`.
        let paths = try Self.flags(arguments).allWords
        guard !paths.isEmpty else {
            throw Refusal("usage", String(localized: "import expects one or more .safetensors or .gguf files"), help: "silicontrol help import")
        }
        let urls = paths.map { URL(fileURLWithPath: absolute($0, cwd)) }
        if let other = urls.first(where: { !AppState.importable($0) }) {
            throw Refusal("usage", String(localized: "not a .safetensors or .gguf file: \(other.lastPathComponent)"), help: "silicontrol help import")
        }
        var files: [[String: Any]] = []
        for url in urls {
            do {
                let (kind, family) = try await ModelImport.recognize(url.path, chosen: app.card?.family)
                // The other Mac's library, as it published it; it judges the file again when it has it.
                let here = app.mirror == nil
                if kind == .model, here ? app.library.needsInstall(family)
                    : !(app.occupancy?.models ?? []).contains(where: { $0.card.family == family && ($0.isReady || !$0.awaited.isEmpty) }) {
                    throw EngineError.importNeedsFamily(file: url.lastPathComponent, model: family.rawValue)
                }
                let readers = kind == .text && here ? try app.library.admitEncoder(url.path) : []
                var o: [String: Any] = ["file": url.lastPathComponent, "kind": kind.rawValue, "model": ModelCard.of(family).id]
                if kind == .model { o["not_read"] = ModelImport.beside(url.path).map(\.rawValue) }
                if kind == .text, here { o["vision_borrowed"] = app.library.borrowing(url.path, readers).map { ModelCard.of($0).id } }
                files.append(o)
            } catch {
                let problem = Problem(error)
                throw Refusal(problem.code ?? "import_refused", [problem.text, problem.detail].compactMap { $0 }.joined(separator: "\n"))
            }
        }
        // Judged after the files are recognized (their hash awaited): another gesture may have begun meanwhile.
        if let down = app.mirror.flatMap({ _ in app.linkBlocker }) { throw Refusal("link", down) }
        if let refusal = app.importRefusal { throw Refusal("busy", refusal, help: "silicontrol wait, then retry") }
        app.perform(urls)
        return ["ok": true, "importing": files]
    }

    /// `install <id> [--turbo] [--float|--int8] [--text-encoder FILE] [--dit FILE] [--vae FILE]`: **the app shows the model's license and the place it
    /// takes, and the user accepts there** — the command downloads nothing by itself. It opens the
    /// Models sheet on the model and returns at once; `models` then says "ready" once the
    /// installation is done. **Without a flag the files rendered are kept** (the int8 stack if none is
    /// installed): a command that names no stack never switches. `--float`/`--int8` name a
    /// stack: whole on disk beside the one rendered, the model renders with it at once, like
    /// « Switch to … » in the sheet; else its installation is offered. `--text-encoder`, `--dit`, `--vae` name a file of the
    /// library for a component, read in place of the stack's: any mix renders. `--turbo`: the model's turbo LoRA too, or
    /// alone over a model installed (`offerTurbo`).
    func install(_ arguments: [String]) throws -> [String: Any] {
        let flags = try Self.flags(arguments, valued: Component.flags, switches: Set(Stack.allCases.map { "--" + $0.rawValue } + ["--turbo"]))
        let files = Component.named(in: flags)
        let named = Stack.allCases.filter { flags.has("--" + $0.rawValue) }
        if named.count > 1 {
            throw Refusal("usage", String(localized: "one version at most: --float or --int8"), help: "silicontrol help install")
        }
        let ids = flags.allWords
        guard ids.count == 1, let id = ids.first else {
            throw Refusal("usage", String(localized: "install expects one model id"), help: "silicontrol models")
        }
        if id == "writer", files.isEmpty, !flags.has("--turbo") { return try installWriter(named.first) }
        if let r = Restorer.all.first(where: { $0.id == id }), files.isEmpty, !flags.has("--turbo") { return try install(r, named.first) }
        let here = app.mirror == nil
        guard let card = app.cards.first(where: { $0.id == id })?.published else {
            let visible = app.visibleCards.map(\.id).joined(separator: ", ")
            throw Refusal("model", String(localized: "unknown model: \"\(id)\""), help: String(localized: "models: \(visible)"))
        }
        let asked = named.first
        if let asked, !card.stacks.contains(asked) {
            let version = StackChoice.name(asked)
            throw Refusal("usage", String(localized: "\(card.name) has no \(version) version"), help: "silicontrol models")
        }
        let part: Library.Occupancy.ModelPart? = here ? app.library.part(card) : app.occupancy?.models.first { $0.card == card }
        let turbo = flags.has("--turbo")
        if turbo {
            guard let lora = card.turbo else {
                let list = app.visibleCards.filter { !$0.isImported && $0.turbo != nil }.map(\.id).joined(separator: ", ")
                throw Refusal("usage", String(localized: "\(card.name) has no turbo LoRA to download"), help: String(localized: "models: \(list)"))
            }
            // Over a model installed, no version nor file named: the LoRA alone.
            if part?.isReady == true, asked == nil, files.isEmpty { return try installTurbo(lora, card) }
        }
        // The components named, each by a file the library holds: read in place of the stack's.
        let places = try Self.places(files, among: here ? app.library.choices(card) : app.mirrorCatalog?.traits[card.id]?.weights ?? WeightChoices(), model: card.name)
        // No stack named: the one rendered, else the one the app preselects (the int8 one where there is one).
        let stack = asked ?? part?.stack ?? card.preselectedStack
        // Whole on disk and the one rendered, or a mix rendered and none named: nothing to do.
        if places.isEmpty, part?.isReady == true, asked == nil || part?.stack == stack {
            return ["ok": true, "model": card.id, "installed": true, "stack": part?.stack?.rawValue ?? NSNull(),
                    "message": String(localized: "already installed")]
        }
        try libraryManageable()
        // Whole on disk beside the one rendered: the sheet's « Switch to … » renders with it at once.
        // Components named: the model renders with their files, the others as they are, or the stack's where one is asked.
        if asked == nil ? part?.isReady == true : part?.installed.contains(stack) == true {
            app.problem = nil
            if places.isEmpty { app.use(card, stack: stack) }
            else { app.use(card, (asked.map(card.places) ?? [:]).merging(places) { _, named in named }) }
            if let p = app.problem { throw Refusal(p.code ?? "write", p.text) }
            var answer: [String: Any] = ["ok": true, "model": card.id, "installed": true]
            // The other Mac was asked: what it renders with comes back in its catalog (`models`).
            guard here else { return answer.merging(["stack": places.isEmpty ? stack.rawValue : NSNull()]) { a, _ in a } }
            answer["stack"] = app.library.stack(of: card)?.rawValue ?? NSNull()
            answer["components"] = Self.componentsJSON(app.library.choices(card))
            return answer
        }
        app.offerInstall(card, stack: stack, places: places, turbo: turbo)
        NSApp.activate()
        var answer: [String: Any] = ["ok": true, "model": card.id, "installed": false, "stack": stack.rawValue, "turbo": turbo,
                                     "message": String(localized: "the app shows the license and the space on disk: the user accepts there")]
        // What no installation of this stack fetches and the library does not hold: the user's to bring.
        let offered = card.files(stack)
        let brought = (here ? app.library.awaited(card) : part?.awaited ?? []).filter { offered.contains($0) }
        if !brought.isEmpty {
            answer["awaited"] = brought.map { ["file": ($0.path as NSString).lastPathComponent, "page": $0.downloadPage.absoluteString] }
            // Nothing else is left: there is nothing to accept and install.
            if part?.awaited.isEmpty == false {
                answer["message"] = String(localized: "\(card.name): now download its last file from the publisher and import it")
            }
        }
        return answer
    }

    /// **`install <id> --turbo` over a model installed**: its turbo LoRA, offered in the Models sheet; nothing to do when the
    /// library holds it.
    private func installTurbo(_ turbo: TurboLoRA, _ card: ModelCard) throws -> [String: Any] {
        let held = app.turboToOffer(card) == nil
        var answer: [String: Any] = ["ok": true, "model": card.id, "installed": held, "lora": turbo.name, "steps": turbo.recipe.steps]
        if held {
            answer["message"] = String(localized: "already installed")
            return answer
        }
        try libraryManageable()
        app.offerTurbo(card)
        NSApp.activate()
        answer["message"] = String(localized: "the app shows the license and the space on disk: the user accepts there")
        return answer
    }

    /// Refused while the library that would change — this Mac's, or the one of the Mac the window follows — cannot.
    private func libraryManageable() throws {
        if app.mirror != nil {
            if let down = app.linkBlocker { throw Refusal("link", down) }
            if let refusal = app.libraryRefusal { throw Refusal("busy", refusal, help: "silicontrol wait, then retry") }
        } else if !app.managementPossible {
            throw Refusal("busy", String(localized: "a render or an installation is running"), help: "silicontrol wait, then retry")
        }
    }

    /// **`install kandinsky-sr`**: the model « Detailed » enlarges with, offered in the Models sheet.
    private func install(_ r: Restorer, _ asked: Stack?) throws -> [String: Any] {
        let held = app.toolStack(.restorer(r.id))
        if let held, asked == nil || asked == held, app.enlarges(with: r) {
            return ["ok": true, "model": r.id, "installed": true, "stack": held.rawValue, "message": String(localized: "already installed")]
        }
        try libraryManageable()
        app.offerInstall(r, stack: asked)
        NSApp.activate()
        return ["ok": true, "model": r.id, "installed": false, "stack": (asked ?? r.preselectedStack).rawValue,
                "message": String(localized: "the app shows the license and the space on disk: the user accepts there")]
    }

    /// **`install writer`**: the writer's files alone (`Installer.installWriter`), without the image model its encoder
    /// comes with — offered in the Models sheet like a model. There already (installed alone, or with
    /// its model) and no stack named: nothing to do.
    private func installWriter(_ asked: Stack?) throws -> [String: Any] {
        guard let family = Family.writers.first else { throw Refusal("model", String(localized: "no writer installs alone")) }
        let alone = app.toolStack(.writer(family))
        let writes = app.mirror != nil ? app.hasWriter : FileManager.default.fileExists(atPath: app.library.map(app.library.writerEncoder(family)))
        if asked == nil || asked == alone, writes {
            return ["ok": true, "model": "writer", "installed": true, "stack": (alone ?? app.renderedStack(of: ModelCard.of(family)))?.rawValue ?? NSNull(),
                    "message": String(localized: "already installed")]
        }
        try libraryManageable()
        let stack = asked ?? ModelCard.of(family).preselectedStack
        app.offerWriterInstall(family, stack: stack)
        NSApp.activate()
        return ["ok": true, "model": "writer", "installed": false, "stack": stack.rawValue,
                "message": String(localized: "the app shows the license and the space on disk: the user accepts there")]
    }

    /// **`subjects`** (`Subjects.swift`): list, name, delete — the Prompt Lab's library, in the app's memory.
    /// Citing one is `add "@alice in a library"`.
    ///
    ///     subjects                                              the library
    ///     subjects add IMAGE|i7 --name N --kind K [--frame x,y,w,h] [--second IMAGE2]
    ///     subjects remove NAME
    func subjects(_ arguments: [String], cwd: String) throws -> [String: Any] {
        // In memory, like the history: a subject lives as long as the app (incognito) — no path to give.
        func json(_ s: NamedSubjects.Subject) -> [String: Any] {
            ["name": s.name, "kind": s.kind.rawValue,
             "pictures": s.pictures.map { p -> [String: Any] in
                 ["frame": [p.frame.x, p.frame.y, p.frame.width, p.frame.height].map { Response.number($0, 4) }]
             }]
        }
        switch arguments.first {
        case nil:
            return ["ok": true, "subjects": app.subjects.all.map(json)]
        case "remove":
            guard arguments.count == 2, let s = app.subjects.subject(named: arguments[1]) else {
                let name = arguments.dropFirst().first ?? ""
                throw Refusal("subject", String(localized: "No subject is called @\(name)."), help: "silicontrol subjects")
            }
            app.subjects.delete(s)
            return ["ok": true, "removed": s.name]
        case "add":
            let flags = try Self.flags(Array(arguments.dropFirst()), valued: ["--name", "--kind", "--frame", "--second"])
            let name = flags.value("--name")
            var kind: NamedSubjects.Kind?
            if let v = flags.value("--kind") {
                guard let k = NamedSubjects.Kind(rawValue: v.lowercased()) else {
                    let kinds = NamedSubjects.Kind.allCases.map(\.rawValue).joined(separator: ", ")
                    throw Refusal("usage", String(localized: "--kind expects one of \(kinds), not \"\(v)\""))
                }
                kind = k
            }
            let frames = try (flags.values["--frame"] ?? []).map { v -> NamedSubjects.Frame in
                let n = v.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
                guard n.count == 4, n.allSatisfy({ (0...1).contains($0) }), n[2] > 0, n[3] > 0 else {
                    throw Refusal("usage", String(localized: "--frame expects x,y,width,height in fractions of the image, not \"\(v)\""))
                }
                return NamedSubjects.Frame(x: n[0], y: n[1], width: n[2], height: n[3])
            }
            // One IMAGE, first wherever it is written; a second one is `--second`'s.
            guard flags.allWords.count <= 1 else {
                throw Refusal("usage", String(localized: "subjects add IMAGE --name NAME --kind KIND"), help: "silicontrol help subjects")
            }
            let first = flags.allWords.first
            let images = (first.map { [$0] } ?? []) + (flags.values["--second"] ?? [])
            guard let name, let kind, first != nil, (1...NamedSubjects.maxPictures).contains(images.count) else {
                throw Refusal("usage", String(localized: "subjects add IMAGE --name NAME --kind KIND"), help: "silicontrol help subjects")
            }
            let sources = try images.enumerated().map { n, path in
                let frame = frames.indices.contains(n) ? frames[n] : NamedSubjects.Frame.whole
                // `i4`: an image of the history, as `lab add` takes it; a video is not one.
                if let entry = image(path) {
                    guard entry.movie == nil else { throw Refusal("ref", String(localized: "image unreadable or missing: \(path)")) }
                    return (source: SubjectSource.png(entry.png), frame: frame)
                }
                let url = URL(fileURLWithPath: absolute(path, cwd))
                // Checked as the sheet does (it decodes the picture): a file ImageIO cannot read would
                // otherwise make a subject that fails every render citing it.
                guard ReferenceImage.size(of: url) != nil else {
                    let path = url.path
                    throw Refusal("ref", String(localized: "image unreadable or missing: \(path)"))
                }
                return (source: SubjectSource.file(url), frame: frame)
            }
            if let p = app.subjects.create(name: name, kind: kind, pictures: sources) {
                throw Refusal("subject", p.title, help: p.suggestion)
            }
            guard let s = app.subjects.subject(named: name) else { throw Refusal("subject", String(localized: "No subject is called @\(name).")) }
            return ["ok": true, "subject": json(s)]
        default:
            throw Refusal("usage", String(localized: "unknown subcommand: \(arguments[0])"), help: "silicontrol help subjects")
        }
    }

    // ── cancel, clear ──

    /// Refuses a gesture of the other Mac's while the link to it is down: sent, it would be lost and answered as done.
    func requireLink() throws {
        if let down = app.linkBlocker { throw Refusal("link", down) }
    }

    func cancel(_ arguments: [String]) throws -> [String: Any] {
        var stopped: String?, removedNames: [String] = [], alreadyFinished: [String] = []
        let ordinals = try Self.flags(arguments).allWords.map { a -> Int in
            guard let n = Self.ordinal(a, prefix: "t") else { throw Refusal("usage", String(localized: "job expected (t3), not \"\(a)\"")) }
            return n
        }
        try requireLink()
        // Every number before any gesture: a refusal leaves the queue as it was.
        let waiting = app.file + app.judging + app.awaitingLicense
        if let n = ordinals.first(where: { n in app.currentJob?.ordinal != n && app.completed[n] == nil && !waiting.contains { $0.ordinal == n } }) {
            throw Refusal("unknown_job", String(localized: "no job t\(n) in this session"), help: "silicontrol status")
        }
        if ordinals.isEmpty {
            if let t = app.currentJob { app.cancel(); stopped = t.name }
        }
        for n in ordinals {
            if app.currentJob?.ordinal == n {
                app.cancel(); stopped = "t\(n)"
            } else if let t = (app.file + app.judging + app.awaitingLicense).first(where: { $0.ordinal == n }) {
                app.remove(t); removedNames.append(t.name)
            } else {
                alreadyFinished.append("t\(n)")
            }
        }
        return ["ok": true, "stopped": stopped ?? NSNull(), "removed": removedNames, "already_finished": alreadyFinished]
    }

    func clear() throws -> [String: Any] {
        try requireLink()
        let stopped = app.currentJob?.name
        let removedNames = (app.file + app.judging + app.awaitingLicense).map(\.name)
        app.stopAll()
        return ["ok": true, "stopped": stopped ?? NSNull(), "removed": removedNames]
    }

    // ── compiled ──

    /// **`compiled [erase]`: Settings ▸ Macs ▸ This Mac's « Compiled for This Mac »**: what Core AI compiled for this Mac
    /// weighs (`CoreAI.compiled`, read off the main thread); `erase` has the engine erase it, as « Erase… » does, and
    /// answers once it is done — after the render under way, if one is.
    func compiled(_ arguments: [String], _ c: Connection) throws {
        switch try Self.flags(arguments).allWords {
        case []:
            Task { finish(c, ["ok": true, "compiled_bytes": await app.weighCompiled(), "erasing": app.erasingCompiled]) }
        case ["erase"]:
            guard !app.erasingCompiled else {
                throw Refusal("busy", String(localized: "an erasure of the compilations is already under way"), help: "silicontrol compiled, then retry")
            }
            app.eraseCompiled { [weak self] result in
                guard let self else { return }
                switch result {
                case .success(let freed):
                    finish(c, ["ok": true, "freed_bytes": freed, "compiled_bytes": app.compiledBytes ?? 0])
                case .failure(let e):
                    let error = EngineError(e)
                    finish(c, Response.failure(error.code, Self.said(error)))
                }
            }
        default:
            throw Refusal("usage", String(localized: "compiled expects nothing, or erase"), help: "silicontrol help compiled")
        }
    }
}
