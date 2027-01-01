// **The lender's library, in the Models sheet of a borrowing Mac** (`Remote/Installing.swift`).
//
// - **Borrower** (`AppState(mirroring:)`): the sheet is the ordinary one, reading what the lender
//   published — `occupancy` is rebuilt from `RemoteLibrary`, the install plans and the accepted licenses
//   come from it, an installation under way is `RemoteLibraryJob` said here. Each gesture is a message instead
//   of an action (`if mirror != nil` at the head of the action); what has no meaning for another Mac's
//   disk (opening or moving a library, the Finder) is greyed, with its reason.
// - **Lender** (`MirrorLibraryHost`): publishes the library and the job to every client — the library is
//   common — and judges each request again as the Models sheet would: the family and version known, the
//   disk, nothing else running, the digest of the license text shown. The download is its own
//   (`launchLibraryJob`); a failure is told to the client that asked.
// - **The license** is accepted on the borrower's sheet, which shows the lender's words (one build on both
//   Macs, `LicenseDigest`); the click goes with the digest and the lender accepts only its own text.

import AppKit
import Foundation
import SiliconedKit

// MARK: - Borrower

extension AppState {
    /// This library's name where the sheets say where it is.
    var libraryTitle: String { mirror?.macName ?? library.shownPath }

    /// Why a gesture on this library's disk is greyed, in a mirror (`nil`: it is this Mac's).
    var localOnlyHelp: String? {
        mirror.map { String(localized: "This is the library of “\($0.macName)”: only that Mac can open it, move it or show it in the Finder.") }
    }

    /// **May the library change now**: this Mac's (`managementPossible`), or the lender's — nothing of
    /// ours running, no installation under way there; the lender judges again.
    var libraryManageable: Bool { libraryRefusal == nil }

    /// **Why the library cannot change now**, this Mac's or the lender's, said on what it greys; `nil` when it can.
    var libraryRefusal: String? {
        guard let m = mirror else { return managementRefusal }
        if let linkBlocker { return linkBlocker }
        // Not published yet: the link is still being set up.
        guard remoteLibrary != nil else { return String(localized: "Connecting to “\(m.macName)”…") }
        // `libraryJob`, in a mirror: the lender's job as published, or this Mac's own upload (`MirrorUpload.swift`).
        if let job = libraryJob ?? remoteLibraryJob.map({ libraryJobTitle($0.task) }) {
            return String(localized: "\(job): this waits until it is done.")
        }
        if busy { return String(localized: "A render is in progress: the library changes once the queue is done.") }
        if remoteConfirming { return String(localized: "Waiting for confirmation on “\(m.macName)”") }
        return nil
    }

    func askLibrary(_ r: RemoteLibraryRequest) { mirror?.send(.libraryAsk(r)) }

    /// The stack the model renders with — the lender's in a mirror; `nil` while it is not ready, or renders a mix.
    func renderedStack(of model: ModelCard) -> Stack? { occupancy?.models.first { $0.card == model }?.stack }

    func licenseAccepted(_ card: ModelCard) -> Bool {
        mirror != nil ? remoteLibrary?.part(card.published)?.accepted ?? false : library.isLicenseAccepted(card)
    }

    /// What installing `stack` would do against the disk that receives it.
    func installPlan(_ model: ModelCard, stack: Stack) -> RemotePlan? {
        if mirror != nil { return remoteLibrary?.part(model)?.plan(stack) }
        return RemotePlan(Installer(library: library).plan(model, stack))
    }

    /// The job under way, said in this Mac's language (`LibraryJobProgress`): this Mac's, or the lender's as it publishes it.
    var libraryJobLine: String? {
        // This Mac's own upload is told here, in its journal; the lender's job as it publishes it.
        if let m = mirror, m.uploads.current == nil { return remoteLibraryJob.flatMap(LibraryJobProgress.line) }
        return libraryJobProgress.map(LibraryJobProgress.line) ?? LibraryJobProgress.line(libraryJobJournal)
    }

    static func toolJobTitle(_ t: LibraryTool) -> String {
        if case .writer = t { String(localized: "Installing the writer") } else { String(localized: "Installing \(t.name)") }
    }

    /// What installing `tool` would do against the disk that receives it.
    func toolPlan(_ tool: LibraryTool, stack: Stack) -> RemotePlan? {
        if mirror != nil { return remoteLibrary?.tool(tool)?.plan(stack) }
        let installer = Installer(library: library)
        switch tool {
        case .writer(let f): return RemotePlan(installer.writerPlan(f, stack))
        case .restorer: return tool.restorer.map { RemotePlan(installer.plan($0, stack)) }
        }
    }

    /// How far the installation under way is, of 1; `nil` before its first file, and for a job that tells no bytes.
    var libraryJobFraction: Double? {
        if mirror != nil {
            guard case .downloading(_, _, _, let received, let total)? = remoteLibraryJob?.phase, total > 0 else { return nil }
            return min(1, Double(received) / Double(total))
        }
        return libraryJobProgress?.fraction
    }

    /// The tooltip of that line: the bytes received, of those to come.
    var libraryJobHelp: String {
        if mirror != nil {
            guard case .downloading(_, _, _, let received, let total)? = remoteLibraryJob?.phase else { return "" }
            return String(localized: "\(Figures.disk(received)) of \(Figures.disk(total))")
        }
        if let p = libraryJobProgress { return String(localized: "\(Figures.disk(p.received)) of \(Figures.disk(p.total))") }
        return Library.withoutHome(libraryJobJournal.joined(separator: "\n"))
    }

    func receiveLibrary(_ n: RemoteLibraryNews) {
        switch n {
        case .library(let l):
            remoteLibrary = l
            let o = l.occupancy()
            occupancy = o
            // The lender's imported models are models of the form too.
            cards = ModelCard.allCards + o.imported.map(\.card)
            installedLoRAs = l.loras.map { ($0.card, $0.bytes) }
        case .job(let j):
            if j != nil, remoteLibraryJob == nil { turboJobBegan(); awaitedJobBegan() }
            remoteLibraryJob = j
            // An upload of this Mac's holds the line until it ends (`endUpload` hands it back).
            guard mirror?.uploads.current == nil else { return }
            // A queue that waits keeps its line (« Waiting for… ») until the lender's job is over.
            if mirror?.uploads.waiting == true {
                if j == nil { lenderJobEnded() }
                return
            }
            libraryJob = j.map { libraryJobTitle($0.task) }
            // What « Stop » says it does follows the lender's job (`libraryStopHelp`).
            if let j { libraryJobTask = j.task }
            libraryJobJournal = []
            renderInstalled()
        case .confirming(let waiting):
            remoteConfirming = waiting
        }
    }

    func libraryJobTitle(_ t: RemoteLibraryJob.Task) -> String {
        switch t {
        case .installing(let id): String(localized: "Installing \(ModelCard.withID(id)?.name ?? id)")
        case .installingTool(let t): Self.toolJobTitle(t)
        case .downloadingTurbo(let id): ModelCard.withID(id).map(Self.turboJobTitle) ?? id
        case .importing: String(localized: "Importing on “\(mirror?.macName ?? "")”")
        case .other: String(localized: "Working on the library of “\(mirror?.macName ?? "")”")
        }
    }

    // MARK: Gestures

    /// « Accept and Install » on the borrower's sheet: the click, with the digest of the license it showed.
    func installRemotely(_ model: ModelCard, stack: Stack, replacing: Bool, turbo: Bool) {
        guard libraryManageable else { return }
        if turbo { turboAwaited = TurboAwaited(model: model) }
        askLibrary(.install(RemoteInstall(model: model.id, stack: stack, replacing: replacing, turbo: turbo,
                                          digest: LicenseDigest.of(model, places: model.places(stack), turbo: turbo))))
        installOffer = nil
    }
}

extension LibraryJobProgress {
    /// The lender's job, from its structured phase: the same line as this Mac's own (`line(_:)` of a progress).
    static func line(_ j: RemoteLibraryJob) -> String? {
        guard case .downloading(let file, _, _, let received, let total) = j.phase else { return nil }
        return line(file: file, received: received, total: total)
    }
}

// MARK: - Lender

@MainActor
final class MirrorLibraryHost {
    private let app: AppState
    /// To one Mac, or to all with none named.
    private let send: (SessionMessage, Data?) -> Void
    private let names: (Data) -> String?
    private var library: RemoteLibrary?
    private var job: RemoteLibraryJob?
    private var libraryScheduled = false, jobScheduled = false
    /// The client whose installation runs, and the lender's problem before it: its failure is told to it alone.
    private var requester: Data?
    private var problemBefore: Problem?
    private var working = false
    /// **The removal waiting for a click**: one alert at a time, in this Mac's window, for the client that asked.
    /// Nothing is deleted without the click; no answer for `waitLimit` seconds is a refusal.
    private struct Asking {
        let token: Int
        let identity: Data
        let alert: NSAlert
        var timeout: Task<Void, Never>?
        let then: () -> Void
    }
    private var asking: Asking?
    private var asked = 0
    private static let waitLimit = 120

    init(app: AppState, send: @escaping (SessionMessage, Data?) -> Void, names: @escaping (Data) -> String?) {
        self.app = app; self.send = send; self.names = names
        watchLibrary()
        watchJob()
    }

    func joined(_ identity: Data) {
        if library == nil { library = snapshot() }
        if let library { send(.libraryNews(.library(library)), identity) }
        // Said when none runs too: the line a client kept across a cut (« Installing… ») ends with it.
        send(.libraryNews(.job(job)), identity)
    }

    // MARK: Publishing

    private func snapshot() -> RemoteLibrary? {
        app.occupancy.map { RemoteLibrary($0, loras: app.installedLoRAs, in: app.library) }
    }

    private func watchLibrary() {
        withObservationTracking {
            _ = app.occupancy; _ = app.cards; _ = app.installedLoRAs
        } onChange: { [weak self] in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.scheduleLibrary() } }
        }
    }

    private func scheduleLibrary() {
        guard !libraryScheduled else { return }
        libraryScheduled = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) { [weak self] in
            MainActor.assumeIsolated { self?.fireLibrary() }
        }
    }

    private func fireLibrary() {
        libraryScheduled = false
        if let l = snapshot(), l != library {
            library = l
            send(.libraryNews(.library(l)), nil)
        }
        watchLibrary()
    }

    private func watchJob() {
        withObservationTracking {
            _ = app.libraryJob; _ = app.libraryJobProgress; _ = app.libraryJobTask
        } onChange: { [weak self] in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.scheduleJob() } }
        }
    }

    private func scheduleJob() {
        guard !jobScheduled else { return }
        jobScheduled = true
        // A download tells its bytes ten times a second: a client hears them twice.
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
            MainActor.assumeIsolated { self?.fireJob() }
        }
    }

    private func fireJob() {
        jobScheduled = false
        let j = app.libraryJob == nil ? nil : RemoteLibraryJob(task: app.libraryJobTask, progress: app.libraryJobProgress)
        if j != job {
            job = j
            send(.libraryNews(.job(j)), nil)
        }
        if j != nil {
            working = true
        } else if working || requester != nil {
            // Over before it was published: its asker hears that it began and ended, as of any other.
            if !working, let requester {
                send(.libraryNews(.job(RemoteLibraryJob(task: app.libraryJobTask, progress: nil))), requester)
                send(.libraryNews(.job(nil)), requester)
            }
            working = false
            told()
        }
        watchJob()
    }

    /// The installation that client asked for is over: if it failed, the client is told (the lender's own window shows it).
    private func told() {
        let who = requester
        requester = nil
        if let who, let p = app.problem, p != problemBefore, p.engine != nil { send(.refused(RemoteRefusal(p)), who) }
    }

    // MARK: Confirming a removal

    /// A client is gone: its question goes with it.
    func left(_ identity: Data) {
        if asking?.identity == identity { resolve(asking!.token, nil) }
    }

    /// Asks this Mac's user before `then` deletes anything for `identity`. A second question while one waits is refused.
    private func confirm(_ identity: Data, _ sentence: String, then: @escaping () -> Void) {
        guard asking == nil else { refuse(.app(.removalPending), identity); return }
        asked += 1
        let token = asked
        let alert = NSAlert()
        alert.messageText = sentence
        alert.informativeText = String(localized: "Nothing is removed without your click.")
        alert.addButton(withTitle: String(localized: "Remove")).hasDestructiveAction = true
        alert.addButton(withTitle: String(localized: "Decline"))
        var a = Asking(token: token, identity: identity, alert: alert, then: then)
        a.timeout = Task { [weak self] in
            try? await Task.sleep(for: .seconds(Self.waitLimit))
            guard !Task.isCancelled else { return }
            self?.resolve(token, .removalUnanswered)
        }
        let answered: (NSApplication.ModalResponse) -> Void = { [weak self] r in
            MainActor.assumeIsolated { self?.resolve(token, r == .alertFirstButtonReturn ? .allowed : .removalDeclined) }
        }
        asking = a
        alert.beginSheetModal(for: MainWindow.shared.sheetHost(), completionHandler: answered)
        send(.libraryNews(.confirming(true)), identity)
    }

    private enum Outcome { case allowed, removalDeclined, removalUnanswered }

    /// The alert is over: by a click, the time, or the client leaving (`nil`: nobody to tell). Once only.
    private func resolve(_ token: Int, _ outcome: Outcome?) {
        guard let a = asking, a.token == token else { return }
        asking = nil
        a.timeout?.cancel()
        a.alert.window.sheetParent?.endSheet(a.alert.window)
        guard let outcome else { return }
        send(.libraryNews(.confirming(false)), a.identity)
        switch outcome {
        case .allowed: a.then()
        case .removalDeclined: refuse(.app(.removalDeclined), a.identity)
        case .removalUnanswered: refuse(.app(.removalUnanswered), a.identity)
        }
    }

    /// The asking Mac's name, never empty: a client not found among the pairings and connections is still « Mac ».
    private func who(_ identity: Data) -> String { Pairing.displayName(names(identity) ?? "") }

    // MARK: Requests

    func handle(_ r: RemoteLibraryRequest, from identity: Data) {
        switch r {
        case .cancel:
            // Only the job that client asked for: this Mac's own, or another Mac's, is not its to stop.
            if requester == identity { app.cancelLibraryJob() }
        case .install(let i):
            install(i, from: identity)
        case .installTurbo(let id, let digest):
            installTurbo(id, digest, from: identity)
        case .use(let id, let places):
            guard let model = published(id, identity) else { return }
            // The disk itself, not `occupancy`: a read may still be on its way after the last change.
            if let (_, gone) = places.first(where: { c, place in !app.library.present(model, c).contains { $0.place == place } }) {
                refuse(.engine(.fileMissing(path: gone)), identity); return
            }
            // A render under way reads the files its job named: only another job on the library is waited for.
            guard app.weightsRefusal == nil else { _ = manageable(identity); return }
            changing(identity) { app.use(model, places) }
        case .uninstall(let id, let stack):
            guard let model = published(id, identity) else { return }
            guard stack.map(model.stacks.contains) ?? true else {
                refuse(.app(.familyUnknown("\(id)/\(stack!.rawValue)")), identity); return
            }
            guard manageable(identity) else { return }
            let sentence = stack.map { String(localized: "“\(who(identity))” wants to remove the \(StackChoice.name($0)) version of \(model.name).") }
                ?? String(localized: "“\(who(identity))” wants to uninstall \(model.name).")
            confirm(identity, sentence) { [self] in
                if manageable(identity) { changing(identity) { app.uninstall(model, stack: stack) } }
            }
        case .installTool(let tool, let stack, let digest):
            guard tool.stacks.contains(stack) else { refuse(.app(.familyUnknown("\(tool.name)/\(stack.rawValue)")), identity); return }
            guard manageable(identity) else { return }
            guard digest == tool.digest(stack) else { refuse(.app(.licenseMismatch(model: tool.name)), identity); return }
            if let plan = app.toolPlan(tool, stack: stack), !plan.fits { refuse(.engine(.diskFull(needed: plan.needed, available: app.library.freeSpace())), identity); return }
            let begin = { [self] in
                asked(by: identity)
                app.acceptAndInstall(tool, stack: stack, asked: true)
            }
            // Its other version goes once this one is whole: a file taken off this disk, this Mac's user clicks first.
            guard let old = app.toolStack(tool), old != stack else { begin(); return }
            confirm(identity, String(localized: "“\(who(identity))” wants to replace the \(StackChoice.name(old)) version of \(tool.name) with the \(StackChoice.name(stack)) one.")) { [self] in
                if manageable(identity) { begin() }
            }
        case .uninstallTool(let tool):
            guard app.toolStack(tool) != nil else { refuse(.app(.familyUnknown(tool.name)), identity); return }
            guard manageable(identity) else { return }
            confirm(identity, String(localized: "“\(who(identity))” wants to uninstall \(tool.name).")) { [self] in
                if manageable(identity) { changing(identity) { app.uninstall(tool) } }
            }
        case .removeModel(let id):
            guard let card = RemoteLibraryRequest.importedModel(id, among: app.cards) else {
                refuse(.engine(.notAnImportedModel(model: id)), identity); return
            }
            guard manageable(identity) else { return }
            confirm(identity, String(localized: "“\(who(identity))” wants to remove the model \(card.name).")) { [self] in
                // Named again after the click: the library may have changed while the alert waited.
                guard manageable(identity), let card = RemoteLibraryRequest.importedModel(id, among: app.cards) else { return }
                changing(identity) { app.remove(card) }
            }
        case .removeWeights(let id):
            guard let weights = (app.occupancy?.weights ?? []).first(where: { $0.id == id }) else {
                refuse(.engine(.notAnImportedModel(model: id)), identity); return
            }
            guard manageable(identity) else { return }
            confirm(identity, String(localized: "“\(who(identity))” wants to remove the file \(weights.name).")) { [self] in
                guard manageable(identity), let weights = (app.occupancy?.weights ?? []).first(where: { $0.id == id }) else { return }
                changing(identity) { app.remove(weights) }
            }
        case .removeLoRA(let path):
            guard let lora = RemoteLibraryRequest.lora(path, among: removableLoRAs) else {
                refuse(.app(.loraNotInstalled(name: ((path as NSString).lastPathComponent as NSString).deletingPathExtension)), identity)
                return
            }
            guard manageable(identity) else { return }
            confirm(identity, String(localized: "“\(who(identity))” wants to remove the LoRA \(lora.name).")) { [self] in
                guard manageable(identity), let lora = RemoteLibraryRequest.lora(path, among: removableLoRAs) else { return }
                changing(identity) { app.remove(lora) }
            }
        case .discard:
            guard manageable(identity) else { return }
            // Nothing to empty deletes nothing: no question. The store is walked off the main thread, the disk as it is now.
            let library = app.library
            Task {
                let left = await Task.detached(priority: .userInitiated) { library.downloadsLeft() }.value
                guard manageable(identity) else { return }
                guard r.deletes(downloadsLeft: left) else { changing(identity) { app.emptyDownloads() }; return }
                confirm(identity, String(localized: "“\(who(identity))” wants to empty the interrupted downloads of this Mac.")) { [self] in
                    if manageable(identity) { changing(identity) { app.emptyDownloads() } }
                }
            }
        }
    }

    /// The LoRAs a client was told of, those that no longer read among them: the Models sheet removes either.
    private var removableLoRAs: [LoRACard] { app.installedLoRAs.map(\.card) + (app.occupancy?.unreadableLoRAs ?? []).map(\.card) }

    /// The published model a client names; refused when this Mac knows none of that id.
    private func published(_ id: String, _ identity: Data) -> ModelCard? {
        if let model = ModelCard.withID(id) { return model }
        refuse(.app(.familyUnknown(id)), identity)
        return nil
    }

    private func refuse(_ r: RemoteRefusal, _ identity: Data) { send(.refused(r), identity) }

    /// Nothing else is running and the disk is there; the client is told otherwise.
    private func manageable(_ identity: Data) -> Bool {
        guard app.libraryReachable else { refuse(.app(.libraryUnreachable), identity); return false }
        guard app.managementPossible else { refuse(.app(.libraryBusy), identity); return false }
        return true
    }

    /// A removal made on the lender as its own window makes it: its failure is the client's too.
    private func changing(_ identity: Data, _ action: () -> Void) {
        let kept = app.problem
        app.problem = nil
        action()
        if let p = app.problem, p.engine != nil { refuse(RemoteRefusal(p), identity) } else { app.problem = kept }
    }

    private func install(_ i: RemoteInstall, from identity: Data) {
        guard let card = published(i.model, identity) else { return }
        guard card.stacks.contains(i.stack) else {
            refuse(.app(.familyUnknown("\(i.model)/\(i.stack.rawValue)")), identity)
            return
        }
        guard manageable(identity) else { return }
        // Only the text this Mac would have shown: a click never accepts other words.
        guard i.digest == LicenseDigest.of(card, places: card.places(i.stack), turbo: i.turbo) else {
            refuse(.app(.licenseMismatch(model: card.id)), identity)
            return
        }
        let plan = Installer(library: app.library).plan(card, i.stack, turbo: i.turbo)
        let replaces = i.replacing && plan.fitsReplacing
        guard plan.fits || replaces else {
            refuse(.engine(.diskFull(needed: plan.needed, available: plan.free)), identity)
            return
        }
        // An installation that takes the other stack's place removes files: this Mac's user clicks first,
        // as for a removal — the borrower's click is not enough to take a stack off this disk.
        guard replaces, let old = plan.others.first else { begin(card, i.stack, replacing: false, turbo: i.turbo, from: identity); return }
        confirm(identity, String(localized: "“\(who(identity))” wants to install \(card.name) (\(StackChoice.name(i.stack))), which removes the \(StackChoice.name(old)) version first: until it is installed, \(card.name) cannot render.")) { [self] in
            if manageable(identity) { begin(card, i.stack, replacing: true, turbo: i.turbo, from: identity) }
        }
    }

    /// The library's job that starts now is `identity`'s: an installation it asked for, the import of a file it sent.
    func asked(by identity: Data) {
        requester = identity
        problemBefore = app.problem
    }

    /// `replacing`: what this Mac's user confirmed, never what the client asked — only a click here removes a stack.
    private func begin(_ model: ModelCard, _ stack: Stack, replacing: Bool, turbo: Bool, from identity: Data) {
        asked(by: identity)
        app.acceptAndInstall(model, stack: stack, replacing: replacing, turbo: turbo, asked: true)
    }

    /// A model's turbo LoRA alone: its license, the model's, accepted here already, or shown and accepted on the other Mac.
    private func installTurbo(_ id: String, _ digest: Data?, from identity: Data) {
        guard let card = published(id, identity) else { return }
        guard card.turbo != nil else { refuse(.app(.familyUnknown("\(id)/turbo")), identity); return }
        guard manageable(identity) else { return }
        // The words the other Mac's sheet shows: those of the version it preselects, whatever this Mac renders.
        let places = card.places(card.preselectedStack)
        guard digest == nil ? app.library.isLicenseAccepted(card) : digest == LicenseDigest.of(card, places: places, turbo: true) else {
            refuse(.app(.licenseMismatch(model: card.id)), identity); return
        }
        let left = Installer(library: app.library).turboLeft(card), free = app.library.freeSpace()
        guard free.map({ left <= $0 }) ?? true else { refuse(.engine(.diskFull(needed: left, available: free)), identity); return }
        if digest != nil {
            do { try app.library.acceptLicense(card) } catch { refuse(RemoteRefusal(Problem(error)), identity); return }
        }
        asked(by: identity)
        app.downloadTurbo(card, asked: true)
    }
}
