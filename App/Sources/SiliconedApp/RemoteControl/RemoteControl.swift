// **The app's remote control**: the open app listens on a Unix socket, and the `silicontrol`
// command (shipped inside Siliconed.app) drives it — the same queue, the same history, the same
// buttons as the mouse. The protocol and the commands are in `docs/REMOTE-CONTROL.md`; this file
// is its server.
//
// **The protocol**: one connection per command. The client writes ONE JSON line,
// `{"argv": ["add", "--model", "z-image", "…"], "cwd": "/client/folder"}`, then reads JSON lines
// until the connection closes. Intermediate lines carry `"type"` (an event); the last one carries
// `"ok"` (the verdict). The arguments are those of the command line, as is: all the parsing is
// here, the client is only a pipe — and `nc -U` is enough to talk to the app. The help
// (`help`, `help <topic>`, `<command> --help`) is answered here too, in the user's language:
// `{"ok": true, "help": "<text>"}`. Its pages and its routing live in `Sources/SilicontrolHelp`,
// shared with `silicontrol`, which answers them itself without launching the app.
//
// **Nobody else**: the socket is `<library>/silicontrol.sock`, mode 0600 — only the account that
// launched the app can open it. No network port. **Incognito kept**: nothing is written to disk
// unless asked (`--out`, `save`), like « Save » in the app.
//
// The plumbing (socket, reads, writes) never touches the main thread; the commands do: they read
// and change the `AppState`, like a button.

import AppKit
import Foundation
import Observation
import SiliconedKit
import SilicontrolHelp

// MARK: - The commands, on the main thread

@MainActor @Observable
final class RemoteControl {
    /// This Mac's state, whose library holds the socket.
    @ObservationIgnored let local: AppState
    /// What the window shows: another Mac's mirror once switched (`RemoteControl+Mirror.swift`), else this Mac.
    var app: AppState { carrier.mirror ?? local }
    @ObservationIgnored private let carrier: Carrier
    @ObservationIgnored private var source: DispatchSourceRead?
    /// Why the remote control is not listening (another Siliconed, a path too long), or `nil` —
    /// shown greyed in the Siliconed menu, under « Install the silicontrol command… ».
    private(set) var failureMessage: String?

    init(app: AppState, carrier: Carrier = MainWindow.shared.carrier) { (local, self.carrier) = (app, carrier) }

    var path: String { local.library.socket }

    func boot() {
        do {
            source = try Socket.startListening(path) { [weak self] argv, cwd, connection in
                Task { @MainActor in await self?.handle(argv, cwd: cwd, connection) }
            }
        } catch {
            failureMessage = "\(error)"
        }
    }

    /// When the app quits: the socket goes with it.
    func stop() {
        guard let source else { return }
        source.cancel()
        self.source = nil
        unlink(path)
    }

    // ── Answering ──

    func finish(_ c: Connection, _ object: [String: Any]) {
        c.send(Response.rowLine(object))
        c.shutDown()
    }

    func emit(_ c: Connection, _ object: [String: Any]) { c.send(Response.rowLine(object)) }

    /// An error a command raises: its code is the `error` field of the answer.
    struct Refusal: Error {
        let code: String, message: String, help: String?
        init(_ code: String, _ message: String, help: String? = nil) { self.code = code; self.message = message; self.help = help }
    }

    /// **A command from inside the app** (`AssistantHand`): the terminal's own path, its last line the answer.
    func run(_ argv: [String]) async -> [String: Any] {
        var ends: [Int32] = [0, 0]
        guard socketpair(AF_UNIX, SOCK_STREAM, 0, &ends) == 0 else { return Response.failure("internal", String(cString: strerror(errno))) }
        let near = ends[0]
        let heard = Task.detached {
            await withCheckedContinuation { (done: CheckedContinuation<Data, Never>) in
                DispatchQueue.global(qos: .userInitiated).async {
                    done.resume(returning: FileHandle(fileDescriptor: near, closeOnDealloc: true).readDataToEndOfFile())
                }
            }
        }
        await handle(argv, cwd: FileManager.default.homeDirectoryForCurrentUser.path, Connection(fd: ends[1]))
        let last = await heard.value.split(separator: 0x0A).last ?? Data()
        return (try? JSONSerialization.jsonObject(with: Data(last)) as? [String: Any]) ?? Response.failure("internal", "no answer")
    }

    private func handle(_ argv: [String], cwd: String, _ c: Connection) async {
        // `help`, `<command> --help`: the pages `silicontrol` also answers on its own, without touching the app.
        if let answer = RemoteControlHelp.answer(argv) { finish(c, answer); return }
        let command = argv.first ?? ""
        let arguments = Array(argv.dropFirst())
        do {
            try refuseOnMirror(command)
            // The commands that take nothing: what is given to them is refused, never ignored (`clear t3` emptied the queue).
            if ["status", "models", "clear", "follow", "trace"].contains(command), let extra = try Self.flags(arguments).allWords.first {
                throw Refusal("usage", String(localized: "extra argument: \"\(extra)\""),
                              help: command == "clear" && Self.ordinal(extra, prefix: "t") != nil ? "silicontrol cancel \(extra)" : nil)
            }
            switch command {
            case "status": finish(c, state())
            case "trace": try timings(.trace, c)
            case "ceilings": try ceilings(arguments, c)
            case "witness": try witness(arguments, c)
            case "models": finish(c, app.mirror == nil ? models() : mirroredModels())
            case "install":
                finish(c, arguments == ["stop"] ? stopInstallation() : try install(arguments))
            case "import": finish(c, try await importing(arguments, cwd: cwd))
            case "rewrite": try writing(.rewrite, arguments, cwd: cwd, c)
            case "instructions": finish(c, try instructions(arguments, cwd: cwd))
            case "lora": finish(c, try loraNote(arguments))
            case "ask": try ask(arguments, cwd: cwd, c)
            case "describe": try writing(.describe, arguments, cwd: cwd, c)
            case "add":
                if let mirror = app.mirror { try addOnMirror(mirror, arguments, cwd: cwd, c) } else { try await add(arguments, cwd: cwd, c) }
            case "grid":
                if let mirror = app.mirror { try addOnMirror(mirror, arguments, cwd: cwd, c, grid: true) } else { try await add(arguments, cwd: cwd, c, grid: true) }
            case "wait": try wait(arguments, cwd: cwd, c)
            case "follow": follow(c)
            case "cancel": finish(c, try cancel(arguments))
            case "clear": finish(c, try clear())
            case "compiled": try compiled(arguments, c)
            case "set":
                finish(c, try set(arguments, cwd: cwd))
            case "history": finish(c, try history(arguments))
            case "save": finish(c, try await save(arguments, cwd: cwd))
            case "vary":
                if let mirror = app.mirror { try await varyOnMirror(mirror, arguments, c) } else { finish(c, try await vary(arguments)) }
            case "enlarge":
                if let mirror = app.mirror { try enlargeOnMirror(mirror, arguments, cwd: cwd, c) } else { try enlarge(arguments, cwd: cwd, c) }
            case "subjects": finish(c, try subjects(arguments, cwd: cwd))
            case let verb where GestureOrder.verbs.contains(verb):
                try await gesture(try order(verb, arguments), cwd: cwd, c)
            default:
                throw Refusal("usage", String(localized: "unknown command: \"\(command)\""),
                            help: "silicontrol help")
            }
        } catch let r as Refusal {
            // A usage mistake with no advice of its own points to its command's help.
            let help = r.help ?? (r.code == "usage" ? "silicontrol help \(command)" : nil)
            finish(c, Response.failure(r.code, r.message, help: help))
        } catch let e as EngineError {
            // What the engine's door refuses (`AppState.admit`), said as the window says it, under its code.
            let p = Problem(e)
            finish(c, Response.failure(e.code, p.title, help: p.suggestion, detail: p.detail))
        } catch {
            finish(c, Response.failure("internal", "\(error)"))
        }
    }

    /// **An error as the app says it**: the engine's in the app's language (`Problem`), never its English source; another as
    /// the system words it.
    nonisolated static func said(_ error: any Error) -> String {
        if let e = error as? EngineError { return Problem(e).text }
        return error.localizedDescription
    }

    // ── The objects returned ──

    func json(_ t: Job) -> [String: Any] {
        let r = t.settings
        return ["job": t.name, "model": r.identifier, "prompt": r.prompt,
                "width": r.format.width, "height": r.format.height, "steps": r.steps,
                "guidance": r.guidance.map { Response.number($0) } ?? NSNull(),
                // A subject's pictures are references, not images to edit (`RenderSettings.editing`).
                "seeds": t.seeds.map { NSNumber(value: $0) }, "edit": r.editing,
                "references": t.references.count,
                "loras": r.loras.map { ["lora": Self.shortName($0.path), "strength": Response.number($0.strength)] }]
            .merging(gridPlace(t)) { a, _ in a }
            // Only a job that cites named subjects has it: with the switch off, the answer is unchanged.
            .merging(r.modelPrompt.map { ["model_prompt": $0, "subject_images": r.subjectImages] } ?? [:]) { a, _ in a }
            .merging(r.isVariation ? ["variation": Self.json(r.variations)] : [:]) { a, _ in a }
            .merging(t.enlargement.map { ["enlarge": ["image": $0.source.name, "by": $0.restorer.id, "factor": $0.factor, "creativity": $0.strength,
                                                     "width": $0.width, "height": $0.height] as [String: Any]] } ?? [:]) { a, _ in a }
            .merging(r.solver == .euler ? [:] : ["solver": r.solver.rawValue]) { a, _ in a }
            .merging(r.videoFormat == .hevc ? [:] : ["video_format": r.videoFormat.rawValue]) { a, _ in a }
            .merging(r.videoLength.map { ["video_seconds": $0.seconds] } ?? [:]) { a, _ in a }
            .merging(r.workaround ? ["workaround": true] : [:]) { a, _ in a }
            // The image it starts from — an img2img's, with its strength, or a video's first frame, held, with none.
            .merging(t.start.map { ["start_image": $0.name] } ?? [:]) { a, _ in a }
            .merging(r.strength.map { ["strength": Response.number($0)] } ?? [:]) { a, _ in a }
            // A video's last frame.
            .merging(t.end.map { ["last_image": $0.name] } ?? [:]) { a, _ in a }
    }

    /// The variation seeds in order, each with its strength — the seed stays the origin's.
    private static func json(_ variations: [Variation]) -> [[String: Any]] {
        variations.map { ["seed": NSNumber(value: $0.seed), "strength": Response.number($0.strength)] }
    }

    /// A grid's cell: its grid, its column and its row (from 0) — empty for any other job.
    private func gridPlace(_ t: Job) -> [String: Any] {
        guard let at = app.gridPlace(of: t.ordinal), let run = app.series[at.grid] else { return [:] }
        return ["grid": run.name, "cell": CellName.name(grid: at.grid, cell: at.cell),
                "column": at.cell % run.grid.columns, "row": at.cell / run.grid.columns]
    }

    func json(_ e: Entry, path: String? = nil) -> [String: Any] {
        let r = e.settings
        var o: [String: Any] = [
            "image": e.name, "job": "t\(e.job)", "model": r.identifier, "prompt": r.prompt,
            "width": e.width, "height": e.height, "seed": NSNumber(value: e.seed), "steps": r.steps,
            "guidance": r.guidance.map { Response.number($0) } ?? NSNull(),
            "evaluations": e.evaluations, "seconds": Response.number(e.seconds), "edit": r.editing,
            "references": r.references,
            "loras": r.loras.map { ["lora": Self.shortName($0.path), "strength": Response.number($0.strength)] }]
        if r.isVariation { o["variation"] = Self.json(r.variations) }
        if let m = e.movie {
            o["video"] = ["frames": m.frames, "fps": m.framesPerSecond, "seconds": Response.number(m.seconds), "bytes": m.data.count,
                          "format": m.format.rawValue, "sound_bytes": m.sound?.count ?? 0]
        }
        if let start = e.start { o["start_image"] = start.name }
        if let s = r.strength { o["strength"] = Response.number(s) }
        if let end = e.end { o["last_image"] = end.name }
        if r.solver != .euler { o["solver"] = r.solver.rawValue }
        if r.workaround { o["workaround"] = true }
        if let at = app.cell(of: e) {
            o["grid"] = "g\(at.grid)"
            o["cell"] = CellName.name(grid: at.grid, cell: at.cell)
        }
        if let n = e.enlarged {
            o["enlarged"] = n
            o["enlarged_by"] = DetailedEnlargement.maker(e)?.id ?? "macos"
        }
        if app.isStarred(e) { o["starred"] = true }
        // It waited for another program's render: `measure` refuses its time.
        if app.heldJobs.contains(e.job) { o["waited_for_machine"] = true }
        if let rate = e.footprints.neuralEngine { o["neural_engine"] = Response.number(rate, 3) }
        // The prompt the model read, when it is not the one typed: a short prompt written out, a named subject translated.
        if let m = r.modelPrompt { o["model_prompt"] = m }
        if e.timings.writing > 0 { o["writing_seconds"] = Response.number(e.timings.writing) }
        if let failed = app.saveFailures[e.id] { o["save_error"] = failed }
        if let path { o["path"] = path }
        return o
    }

    /// A job's end, as the remote control writes it: `outcome`, and for an error its translated
    /// `message`, the engine's stable `code` (`EngineError.code`, `"license_not_accepted"`…) and its technical `error_detail`;
    /// `warnings`, the engine's own lines during its render (English), when it wrote any.
    static func json(_ issue: Issue, job n: Int, images: [Int], warnings: [String] = []) -> [String: Any] {
        var o: [String: Any] = ["job": "t\(n)", "images": images.map { "i\($0)" }]
        if !warnings.isEmpty { o["warnings"] = warnings }
        switch issue {
        case .finished: o["outcome"] = "done"
        case .stopped: o["outcome"] = "stopped"
        case .removed: o["outcome"] = "removed"
        case .failed(let p):
            o["outcome"] = "error"
            o["message"] = p.text
            if let code = p.code { o["code"] = code }
            // The engine's technical detail, as the window shows it under the sentence.
            if let detail = p.detail { o["error_detail"] = detail }
        }
        return o
    }

    /// `flat` for `…/loras/<family>/flat.safetensors`: what one types after `--lora`, and a LoRA's part of an
    /// image's file name.
    nonisolated static func shortName(_ path: String) -> String {
        let file = (path as NSString).lastPathComponent
        return file.hasSuffix(".safetensors") ? String(file.dropLast(".safetensors".count)) : file
    }

    // ── status ──

    private func state() -> [String: Any] {
        var o: [String: Any] = ["ok": true, "library": app.library.root.path,
                                "history_images": app.history.count,
                                "line": lineJSON(), "beta": betaState(), "neural_engine": local.neuralEngine, "compiling": app.compilingCoreAI,
                                "preparing": app.compilingAhead.map { p -> [String: Any] in
                                    ["model": p.model, "width": p.width, "height": p.height, "at": p.at, "of": p.of, "next": p.next,
                                     "fraction": Response.number(p.fraction, 3)]
                                } ?? NSNull(),
                                "prepares_after": local.preparationWait.map { $0.rawValue } ?? NSNull(),
                                "start_image": startJSON() ?? NSNull(), "last_image": endJSON() ?? NSNull()]
        if let t = app.currentJob {
            var e = json(t)
            e["stage"] = app.stage.map(Self.stageName) ?? NSNull()
            e["compiling"] = app.compilingCoreAI
            e["waiting_for_machine"] = app.machineHeld
            // The DiT's last cycle, as the Chain inspector shows it.
            if let c = app.measurements.cycles(image: app.batchImage).last {
                e["cycle"] = ["ane_rows": c.rows, "rows": c.shareable, "seconds": Response.number(c.seconds, 3),
                              "tflops": Response.number(c.tflops, 2),
                              "ane_tflops": c.neuralEngine.map { Response.number($0, 2) } ?? NSNull(),
                              "gpu_tflops": c.gpu.map { Response.number($0, 2) } ?? NSNull(),
                              // Under Debug Live: each unit's busy seconds over the step's (`trace` says where it idled).
                              "ane_busy": c.occupancy.map { Response.number($0.seconds > 0 ? $0.ane / $0.seconds : 0, 3) } ?? NSNull(),
                              "gpu_busy": c.occupancy.map { Response.number($0.seconds > 0 ? $0.gpu / $0.seconds : 0, 3) } ?? NSNull()] as [String: Any]
            }
            // In a train (`AppState.train`) the engine counts the call's images; a job says its own.
            e["batch_image"] = min(app.batchImage, t.seeds.count - 1) + 1
            e["step"] = app.currentStep
            e["steps_total"] = app.totalSteps
            e["fraction"] = Response.number(app.fraction, 3)
            e["remaining_s"] = app.remaining(at: Date()).map { Response.number($0, 1) } ?? NSNull()
            o["running"] = e
        } else {
            o["running"] = NSNull()
        }
        o["queue"] = app.file.map { t -> [String: Any] in
            var e = json(t)
            e["estimate_s"] = app.estimation(t).map { Response.number($0, 1) } ?? NSNull()
            return e
        }
        // Refused by the engine until the user accepts the model's license in the app (a sheet shows it):
        // out of the queue, not lost — accepted, they go back to its head; declined, they end in "error".
        o["waiting_for_license"] = app.awaitingLicense.map { t -> [String: Any] in
            var e = json(t)
            e["state"] = "waiting_for_license"
            let license = app.cards.first { $0.id == t.settings.identifier }?.license
            e["license"] = license?.text ?? NSNull()
            e["license_urls"] = license?.urls.map(\.absoluteString) ?? NSNull()
            return e
        }
        o["memory"] = memoryState()
        // An installation blocks renders (`busy`): say it, and where it is — the line the window shows, and its bytes.
        o["installing"] = app.libraryJob.map { title -> [String: Any] in
            var i: [String: Any] = ["title": title, "last": app.libraryJobLine ?? NSNull()]
            if let p = app.libraryJobProgress { i["received_bytes"] = p.received; i["total_bytes"] = p.total }
            return i
        } ?? NSNull()
        let remaining = app.remainingInQueue(at: Date())
        o["queue_remaining_s"] = Response.number(remaining.seconds, 1)
        o["remaining_complete"] = remaining.isComplete
        o["computing_on"] = app.mirror?.macName ?? NSNull()
        return o
    }

    static func stageName(_ item: Engine.Stage) -> String {
        switch item {
        case .writing: "writing"
        case .text: "text"
        case .image: "image"
        case .denoising: "denoising"
        case .decoding: "decoding"
        }
    }

    // ── models ──

    /// The models the app shows, in its order (`AppState.inDisplayOrder`).
    private func models() -> [String: Any] {
        let b = app.library
        let list = visibleCards(b).map { f -> [String: Any] in
            var o: [String: Any] = ["id": f.id, "name": f.name, "default_steps": f.defaultSteps,
                                    "formats": f.formats.map { "\($0.width)x\($0.height)" },
                                    "commercial_license": f.license.commercial,
                                    "license": f.license.text,
                                    // Int8 files also link their third parties' model cards (`Installer.licensePages`).
                                    "license_urls": Installer.licensePages(f, f.files(b.places(f.published)))
                                        .map(\.absoluteString),
                                    "license_accepted": b.isLicenseAccepted(f)]
            o["default"] = f.id == app.identifier   // the default of `add` without --model: the window's model
            // What an imported checkpoint holds that no render reads (`ModelImport.beside`).
            if f.isImported { o["not_read"] = f.map.map { ModelImport.beside(b.map($0)).map(\.rawValue) } ?? [] }
            // The stacks a publisher's model installs in, each with its place on disk and whether it is whole there;
            // `stack` below is the one rendered, null for a mix (an imported model has its own DiT: no stack).
            if !f.isImported {
                let installed = Installer(library: b).installed(f)
                o["stacks"] = f.stacks.map { v -> [String: Any] in
                    ["stack": v.rawValue, "disk_bytes": f.installedSize(v), "installed": installed.contains(v)]
                }
            }
            // The turbo LoRA the app offers for it (`install <id> --turbo`), there or not.
            if !f.isImported, let t = f.turbo { o["turbo"] = Self.turboJSON(t, held: app.turboToOffer(f) == nil) }
            if let missingList = f.missing(in: b) {
                o["ready"] = false
                o["missing"] = missingList
                // The user installs, in the app: the license and the size are read there first.
                o["install"] = "silicontrol install \(f.published.id)"
                // One only knows by opening the installed model's chain.
                o["edit"] = NSNull()
                o["default_guidance"] = NSNull()
                o["stack"] = NSNull()
            } else {
                o["ready"] = true
                o["stack"] = f.isImported ? NSNull() : b.stack(of: f)?.rawValue ?? NSNull() as Any
                o["components"] = Self.componentsJSON(b.choices(f))
                let chain = (try? Model.named(f.id, in: b))?.chain
                o["edit"] = chain?.denoising.readsReferences ?? false
                // The scale it guides at without `add --guidance`; null: it does not guide.
                o["default_guidance"] = chain?.denoising.defaultGuidance.map { Response.number($0) } ?? NSNull()
                // img2img: the rack's starting image (`start-image`, `add --image`).
                o["start_image"] = chain?.acceptsStartImage ?? false
                // A video's last frame (`add --last-image`, `lab role N end`): a model that holds its frames.
                o["last_image"] = chain.map { $0.acceptsStartImage && $0.denoising.holdsStartImage } ?? false
                // Its family's workaround (`add --workaround`), the button beside « Generate ».
                o["workaround"] = f.family.traits.workaround != nil
                // The lengths its videos come in (`add --seconds`), the first by default; absent for a model of pictures.
                if f.family.traits.video { o["video_seconds"] = f.family.traits.videoLengths.map(\.seconds) }
                o["loras"] = b.loras(for: f.id).map { card -> [String: Any] in
                    var l: [String: Any] = ["lora": Self.shortName(card.path), "name": card.name]
                    if !card.triggers.isEmpty { l["triggers"] = card.triggers }
                    if let s = card.stated { l["steps"] = s.steps }
                    let note = Assistant.note(WriterGesture.shared.loraNotes[card.rawName])
                    if !note.isEmpty { l["note"] = note }
                    return l
                }
            }
            return o
        }
        // The text encoders and the VAEs the user imported, each by the id `uninstall` takes.
        let weights = b.importedWeights().map { w -> [String: Any] in
            ["id": w.id, "component": w.component.rawValue, "format": w.format?.label ?? NSNull() as Any, "disk_bytes": w.bytes,
             "models": w.families.map { ModelCard.of($0).id }, "vision_borrowed": (w.borrowing ?? []).map { ModelCard.of($0).id }]
        }
        // What « Enlarge › Detailed » works with: no model to render with (`enlarge --detailed`).
        let enlargers = Restorer.all.map { r -> [String: Any] in
            let held = Installer(library: b).installed(r)
            return ["id": r.id, "name": r.name, "ready": app.enlarges(with: r), "stack": held?.rawValue ?? NSNull(), "license": r.license.text,
                    "license_urls": r.licensePages.map(\.absoluteString), "license_accepted": b.isLicenseAccepted(r),
                    "factors": AppState.factors(r), "creativities": AppState.creativities(r).count,
                    "stacks": r.stacks.map { ["stack": $0.rawValue, "disk_bytes": r.size($0), "installed": $0 == held] as [String: Any] }]
        }
        return ["ok": true, "models": list, "weights": weights, "enlargers": enlargers]
    }

    static func turboJSON(_ t: TurboLoRA, held: Bool) -> [String: Any] {
        ["lora": t.name, "steps": t.recipe.steps, "disk_bytes": t.file.bytes, "installed": held, "authors": t.authors,
         "license_urls": t.pages.map(\.absoluteString)]
    }

    /// The library's models the app shows, in its order (`AppState.inDisplayOrder`).
    func visibleCards(_ b: Library) -> [ModelCard] {
        AppState.inDisplayOrder(b.cards(), family: \.family)
    }
}
