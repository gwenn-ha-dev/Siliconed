// **`AppState`: the library** — installing and removing a family's versions, the job in progress. The
// state itself is in `AppState.swift`.

import AppKit
import SiliconedKit
import SwiftUI
import Synchronization
import UniformTypeIdentifiers

extension AppState {
    // MARK: Install

    /// Re-reads the library: after an installation, a removal.
    func refreshCatalog() {
        // A mirror's library is the other Mac's, published (`receiveLibrary`); this disk is not its.
        guard mirror == nil else { return }
        cards = library.cards()
        let before = readySet
        readySet = Set(library.models().map(\.id))
        prepareInBackground(cards.map(\.id).filter { readySet.contains($0) && !before.contains($0) })
        readOccupancy()
        readInstalledLoRAs()
        libraryRead += 1
        modelsRead = [:]
        quietly { readModelCatalog() }
        readEditors()
        settleLine()
    }

    /// The LoRAs the library holds, at launch too: unread, a turbo LoRA already there was offered for download (`turboToOffer`).
    func readInstalledLoRAs() { installedLoRAs = library.loras().map { ($0, Library.fileSize($0.path) ?? 0) } }

    /// **What the library occupies, read off the main thread**: a walk of its store, as long as its disk takes — another disk,
    /// a network share. A read that returns after a later one, or for a library since left, is dropped.
    func readOccupancy() {
        occupancyReads += 1
        let read = occupancyReads, library = library
        Task {
            let writes = await Task.detached(priority: .utility) { PromptWriter.family(in: library) != nil }.value
            guard read == occupancyReads, library.root == self.library.root else { return }
            hasWriter = writes
            let o = await Task.detached(priority: .utility) { library.occupancy() }.value
            guard read == occupancyReads, library.root == self.library.root else { return }
            occupancy = o
        }
    }

    /// The published model to install for the chosen one to render, if it must be.
    var modelToInstall: ModelCard? { missing != nil ? card?.published : nil }
    /// **The first launch**: no model to render with, nothing made, no other Mac to turn to — the canvas offers the models
    /// (`Welcome`), and the line, which could render nothing, leaves them the window.
    var welcomes: Bool {
        visibleReady.isEmpty && libraryBlocker == nil && mirror == nil && history.isEmpty && !busy
            && !MainWindow.shared.otherMacs.borrows
    }

    /// The library's disk must be there: an installation never lands anywhere else.
    var managementPossible: Bool { managementRefusal == nil }

    /// **Why the library cannot change now**, said where a greyed button would be silent; `nil` when it can.
    var managementRefusal: String? {
        if let localOnlyHelp { return localOnlyHelp }
        return libraryBusy ?? libraryBlocker
    }

    /// **Why the library in use cannot be changed for another now**: a job on it, or a render — its disk may be away.
    var libraryBusy: String? {
        if let libraryJob { return String(localized: "\(libraryJob): this waits until it is done.") }
        if busy { return String(localized: "A render is in progress: the library changes once the queue is done.") }
        return nil
    }

    /// **No render while an installation runs**: one big job at a time on 16 GB — a download writes GBs, a
    /// render maps as many. Why « Generate » and the variations are greyed out, and what `silicontrol add`
    /// answers (`busy`); the queue waits too.
    /// The job named as the footer names it: a move, an import or an upload also hold the queue, and each said « An
    /// installation is running ».
    var installBlocker: String? {
        libraryJob.map { String(localized: "\($0): renders can start once it is done.") }
    }

    /// **Offers to install a published model**: the Models sheet opens on it, with its license and the place it
    /// takes on disk. Nothing is downloaded before « Accept and Install » (`acceptAndInstall`).
    /// `stack`: the one preselected in the panel — by default the one rendered, else
    /// `ModelCard.preselectedStack` (the int8 one unless the user picks another).
    /// `places`: files already in the library it is to render with, in place of the stack's (`install --vae FILE`).
    /// `turbo`: the box of its turbo LoRA ticked.
    func offerInstall(_ model: ModelCard, stack: Stack? = nil, places: [Component: String] = [:], turbo: Bool = false) {
        restorerOffer = nil
        installOffer = InstallOffer(model: model, stack: stack ?? renderedStack(of: model) ?? model.preselectedStack, places: places, turbo: turbo)
        managementOpen = true
    }

    /// **The user read the license and the size, and accepted**: the acceptance is recorded in the
    /// library first (the engine will ask for it at every render), then the first byte is downloaded.
    /// `replacing`: the panel said the disk takes this stack only in place of the model's others
    /// (`Installer.Plan.fitsReplacing`); they go before the first byte.
    /// `asked`: a borrowing Mac's request (`MirrorLibraryHost`), whose license digest was checked; this
    /// Mac's own offer is not touched.
    func acceptAndInstall(_ model: ModelCard, stack: Stack, replacing: Bool = false, turbo: Bool = false, asked: Bool = false) {
        if mirror != nil { acceptedInstall(of: model); installRemotely(model, stack: stack, replacing: replacing, turbo: turbo); return }
        guard managementPossible else { return }
        do { try library.acceptLicense(model) } catch {
            problem = Problem(error)
            return
        }
        if !asked { acceptedInstall(of: model) }
        let places = asked ? [:] : installOffer?.places ?? [:]
        if !asked { installOffer = nil }
        // When the other stack goes first, a Stop leaves the model without a whole one — the flash says so.
        let removed = replacing ? installPlan(model, stack: stack).flatMap { $0.fitsReplacing ? $0.others.first : nil } : nil
        let stopped = removed.map { old in
            String(localized: "Stopped — \(model.name) can render again once its installation is finished: the \(StackChoice.name(old)) version was removed to make room. What was downloaded is kept.")
        }
        launchLibraryJob(String(localized: "Installing \(model.name)"), stopped: stopped, task: .installing(model.id)) { b, cancellation, journal, progress in
            var installer = Installer(library: b)
            installer.journal = journal
            installer.cancellation = cancellation
            installer.progress = progress
            try await installer.install(model, stack: stack, replacing: replacing, turbo: turbo)
        } end: { [weak self] (_: Void) in
            guard let self else { return }
            forgetWeights(of: model)
            if !places.isEmpty { use(model, places) }
            keepForm()
            // Downloaded, and still waiting for the file the user brings: said, the form left as it is.
            guard library.awaited(model).isEmpty else {
                flash(String(localized: "\(model.name): now download its last file from the publisher and import it"), long: true)
                return
            }
            let offer = turbo && !asked ? model.turbo.flatMap { arrived($0, for: model) } : nil
            // The model just installed becomes the form's, if the form's does not render — not an image's looked at.
            if !readySet.contains(identifier), lineTakesArrivals { identifier = model.id }
            flash(String(localized: "\(model.name) installed"), offering: offer)
            renderInstalled()
        }
    }

    /// « Accept and Install »: what the line waits for, if it is this model; else it waits no more.
    private func acceptedInstall(of model: ModelCard) {
        if awaitedInstall?.model == model.id { awaitedInstall?.accepted = true } else { awaitedInstall = nil }
    }

    /// **Offers to install a family's writer alone** (`Installer.installWriter`): the Models sheet opens on its
    /// line, its license and its place on disk shown. Nothing is downloaded before « Accept and Install ».
    func offerWriterInstall(_ family: Family, stack: Stack? = nil) {
        restorerOffer = nil
        installOffer = InstallOffer(model: ModelCard.of(family), stack: stack ?? toolStack(.writer(family)) ?? ModelCard.of(family).preselectedStack,
                                    writer: true)
        managementOpen = true
    }

    /// The stack a tool is installed in, on the disk of the Mac that computes; `nil` where it is not.
    func toolStack(_ tool: LibraryTool) -> Stack? {
        if mirror != nil { return remoteLibrary?.tool(tool)?.stack }
        switch tool {
        case .writer(let f):
            let part = library.writerPart(f)
            return part.isInstalled ? part.stack : nil
        case .restorer: return tool.restorer.flatMap(Installer(library: library).installed)
        }
    }

    /// **A tool accepted** (`LibraryTool`): its license recorded first, then its files not on disk yet. In a mirror, asked of the
    /// lender with the digest of what was shown. `asked`: a borrowing Mac's, whose digest was checked; this Mac's own offer stays.
    func acceptAndInstall(_ tool: LibraryTool, stack: Stack, asked: Bool = false) {
        if mirror != nil {
            guard libraryManageable else { return }
            askLibrary(.installTool(tool, stack, digest: tool.digest(stack)))
            (installOffer, restorerOffer) = (nil, nil)
            return
        }
        guard managementPossible else { return }
        do {
            switch tool {
            case .writer(let f): try library.acceptLicense(ModelCard.of(f))
            case .restorer: if let r = tool.restorer { try library.acceptLicense(r) }
            }
        } catch {
            problem = Problem(error)
            return
        }
        if !asked { (installOffer, restorerOffer) = (nil, nil) }
        launchLibraryJob(Self.toolJobTitle(tool), task: .installingTool(tool)) { b, cancellation, journal, progress in
            var installer = Installer(library: b)
            installer.journal = journal
            installer.cancellation = cancellation
            installer.progress = progress
            switch tool {
            case .writer(let f): try await installer.installWriter(f, stack: stack)
            case .restorer: if let r = tool.restorer { try await installer.install(r, stack: stack) }
            }
        } end: { [weak self] (_: Void) in
            if case .writer = tool { self?.flash(String(localized: "The writer is installed")) }
            else { self?.flash(String(localized: "\(tool.name) installed")) }
        }
    }

    /// Removes a tool: what an installed model reads stays.
    func uninstall(_ tool: LibraryTool) {
        libraryGesture(asking: .uninstallTool(tool)) {
            let installer = Installer(library: library)
            switch tool {
            case .writer(let f):
                try installer.uninstallWriter(f)
                return String(localized: "Writer removed")
            case .restorer:
                if let r = tool.restorer { try installer.uninstall(r) }
                return String(localized: "\(tool.name) removed")
            }
        }
    }

    // MARK: Import

    /// What an import takes: a `.safetensors` or a `.gguf`, a LoRA or a model, as its author published it.
    static func importable(_ url: URL) -> Bool { WeightsFile.isWeights(url.lastPathComponent) }

    /// Choose `.safetensors` files (LoRA or model, as published on Civitai) and import them.
    func chooseToImport() {
        guard importPossible else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = WeightsFile.extensions.map { UTType(filenameExtension: $0) ?? .data }
        panel.allowsMultipleSelection = true
        panel.prompt = String(localized: "Import")
        panel.message = String(localized: "A model, a text encoder, a VAE or a LoRA, as published.")
        guard panel.runModal() == .OK else { return }
        perform(panel.urls)
    }

    /// What an import run comes back with, each file judged by itself: those imported, those refused, and the family a model among
    /// them needs first.
    struct ImportRun: Sendable {
        var imported: [ModelImport.Outcome] = []
        var refused: [EngineError] = []
        var needs: Family?
    }

    /// What an import brought that the line did not take (`lineTakesArrivals`): left to « Use ».
    private struct Untaken {
        var models: [(id: String, name: String)] = [], loras: [(path: String, name: String)] = []
    }

    /// **The gesture « import these files »** (a drop, the open panel, `silicontrol import`): `false`, and the reason said,
    /// when the library cannot take them now — a render or an installation running, its disk away.
    @discardableResult
    func perform(_ urls: [URL], chosen: Family? = nil) -> Bool {
        // In a mirror the file is not imported here: it goes up to the other Mac (`MirrorUpload.swift`).
        if mirror != nil { upload(urls); return true }
        let files = urls.filter(Self.importable)
        guard !files.isEmpty else { return false }
        guard managementPossible else {
            problem = libraryReachable
                ? Problem(String(localized: "Import is possible once the render or installation in progress is done."))
                : Problem(EngineError.libraryAbsent(path: library.root.path, volume: library.volumeName))
            return false
        }
        importFiles(files, chosen: chosen ?? card?.family)
        return true
    }

    /// **Imports `.safetensors` files, one after the other**: each recognized, then copied as it is; one refused leaves
    /// the others their turn. A model dropped before its family is installed is not imported: the family's installation is offered, and
    /// the file is brought again once it is done (an import downloads nothing). « Stop » stops the copy under way (`ModelImport.copyIn`):
    /// nothing half-copied stays in the library, the files already imported stay, and the user's own are only read.
    /// `chosen`: the family a LoRA that several models could take is imported for, the shown model's.
    func importFiles(_ files: [URL], chosen: Family?) {
        let names = files.map(\.lastPathComponent).joined(separator: ", ")
        let stopped = files.count == 1
            ? String(localized: "Import stopped: nothing was copied, and your file is untouched.")
            : String(localized: "Import stopped: the files already imported stay, nothing half-copied is kept, and your files are untouched.")
        launchLibraryJob(String(localized: "Importing \(names)"), stopped: stopped, task: .importing) { b, cancellation, _, _ in
            // A file another Mac uploaded (`UploadHub`) was only there for this import: alone in a folder of its
            // own, which goes with it — imported, refused, or waiting for its family.
            let uploaded = UploadStore.directory(in: b).path + "/"
            defer {
                for f in files where f.path.hasPrefix(uploaded) { try? FileManager.default.removeItem(at: f.deletingLastPathComponent()) }
            }
            var run = ImportRun()
            for f in files {
                do {
                    if case (.model, let family) = try await ModelImport.recognize(f.path, chosen: chosen), b.needsInstall(family) {
                        run.needs = run.needs ?? family
                        run.refused.append(.importNeedsFamily(file: f.lastPathComponent, model: ModelCard.of(family).id))
                    } else {
                        run.imported.append(try await ModelImport.importFile(f.path, in: b, chosen: chosen, cancellation: cancellation))
                    }
                } catch {
                    let e = EngineError(error)
                    // « Stop » stops them all; a file alone is said as any job that fails.
                    if e == .cancelled || files.count == 1 { throw e }
                    run.refused.append(e)
                }
            }
            return run
        } end: { [weak self] (run: ImportRun) in
            guard let self else { return }
            if let family = run.needs { offerInstall(ModelCard.of(family)) }
            // Alone, the sheet that opens says it.
            if run.needs != nil, files.count == 1 { return }
            let results = run.imported, takes = lineTakesArrivals
            var untaken = Untaken()
            // One toast for the run, each file said in it: a toast per file replaced the one before, and only the last was read.
            var said: [String] = [], long = false
            for r in results {
                if r.kind == .published {
                    said.append(broughtImported(r, takes: takes, &untaken))
                } else if let id = r.identifier {
                    if takes { identifier = id } else { untaken.models.append((id, r.name)) }
                    // One acceptance: the family's covers the model built on its encoder and VAE.
                    if library.isLicenseAccepted(ModelCard.of(r.family)), let card = cards.first(where: { $0.id == id }) {
                        try? library.acceptLicense(card)
                    }
                    said.append(String(localized: "Model imported: \(r.name)"))
                    if let note = Self.besideNote(r.beside, r.family) { said.append(note); long = true }
                } else if r.kind != .lora {
                    // Every family that reads it: a VAE may be two families'.
                    let models = r.families.map { ModelCard.of($0).name }.formatted(.list(type: .and))
                    said.append(r.kind == .vae ? String(localized: "VAE imported for \(models): \(r.name)")
                                               : String(localized: "Text encoder imported for \(models): \(r.name)"))
                    if let note = Self.towerNote(r.borrowing) { said.append(note); long = true }
                } else if compatibleLoras.contains(where: { $0.path == r.path }) {
                    // Its bytes already there, an import changes nothing (`ModelImport.place`): one in the stack is not put there twice.
                    if loras.contains(where: { $0.path == r.path }) {}
                    else if takes { loras.append(LoRASlot(entering: r.path)) } else { untaken.loras.append((r.path, r.name)) }
                    said.append(String(localized: "LoRA imported: \(r.name)"))
                } else {
                    said.append(String(localized: "LoRA imported for \(ModelCard.of(r.family).name): \(r.name)"))
                }
            }
            let offer = useOffer(results, untaken)
            guard !run.refused.isEmpty else {
                if !said.isEmpty { flash(said.joined(separator: " · "), offering: offer, long: long) }
                return
            }
            // A refusal is read until it is closed, what came with it in the same words — unless that has its « Use », which is a toast's.
            if let offer { flash(said.joined(separator: " · "), offering: offer, long: long); said = [] }
            let refusals = run.refused.map { Problem($0) }
            var p = Problem((said + refusals.map(\.title)).joined(separator: "\n"))
            let details = refusals.compactMap(\.detail)
            if !details.isEmpty { p.detail = details.joined(separator: "\n") }
            problem = p
        }
    }

    /// **A published file the user brought is in its place**: the form takes its model when it renders now, else the rest
    /// of it is offered, in the stack of that file.
    private func broughtImported(_ r: ModelImport.Outcome, takes: Bool, _ untaken: inout Untaken) -> String {
        let card = r.identifier.flatMap(ModelCard.withID) ?? ModelCard.of(r.family)
        if readySet.contains(card.id) {
            if takes { identifier = card.id } else { untaken.models.append((card.id, card.name)) }
        } else if !library.awaitsOnlyBrought(card) {
            offerInstall(card, stack: card.stacks.first { card.places($0).values.contains { library.map($0) == r.path } })
        }
        return String(localized: "Imported for \(card.name): \(r.name)")
    }

    /// **What an imported checkpoint holds that no render reads**, said at its import and on its line; `nil`: a DiT alone.
    static func besideNote(_ beside: [Component], _ family: Family) -> String? {
        let model = family.name
        return switch (beside.contains(.text), beside.contains(.vae)) {
        case (true, true): String(localized: "This file also holds a text encoder and a VAE, which Siliconed doesn’t read: renders use \(model)’s own and may differ from the author’s.")
        case (true, false): String(localized: "This file also holds a text encoder, which Siliconed doesn’t read: renders use \(model)’s own and may differ from the author’s.")
        case (false, true): String(localized: "This file also holds a VAE, which Siliconed doesn’t read: renders use \(model)’s own and may differ from the author’s.")
        case (false, false): nil
        }
    }

    /// **A text encoder published without its vision part**, said at its import and on its line; `nil`: it has its own, or no
    /// family reads one.
    static func towerNote(_ borrowing: [Family]) -> String? {
        guard !borrowing.isEmpty else { return nil }
        let models = borrowing.map { ModelCard.of($0).name }.formatted(.list(type: .and))
        return String(localized: "This file has no vision part: pictures are read with that of the encoder already installed for \(models), not the author’s.")
    }

    /// **« Use », beside the word of an import's end**: an import changes no render, so the text encoders and the VAEs it
    /// brought are offered to every family that reads them, with the model and the LoRAs the line did not take. `nil` when it brought
    /// none, or two for one place: the rack chooses.
    private func useOffer(_ results: [ModelImport.Outcome], _ untaken: Untaken) -> ToastOffer? {
        var chosen: [Family: [Component: String]] = [:]
        for r in results {
            guard let w = r.weights else { continue }
            for f in r.families where library.weights(ModelCard.of(f), w.component) != w.place {
                guard chosen[f, default: [:]].updateValue(w.place, forKey: w.component) == nil else { return nil }
            }
        }
        let model = untaken.models.first { $0.id != identifier }
        guard untaken.models.count <= 1, !chosen.isEmpty || model != nil || !untaken.loras.isEmpty else { return nil }
        let names = chosen.keys.map { ModelCard.of($0).name }.sorted() + [model?.name].compactMap { $0 } + untaken.loras.map(\.name)
        let models = names.formatted(.list(type: .and))
        return ToastOffer(help: String(localized: "Render with it from now on: \(models)")) { [weak self] in
            guard let self else { return }
            // Each in turn, all or a problem said.
            guard chosen.allSatisfy({ self.use(ModelCard.of($0.key), $0.value) }) else { return }
            if let model { identifier = model.id }
            let there = Set(compatibleLoras.map(\.path))
            loras += untaken.loras.filter { there.contains($0.path) }.map { LoRASlot(entering: $0.path) }
            flash(String(localized: "Used from now on: \(models)"))
        }
    }

    /// **A gesture on the library, at once**: in a mirror, asked of the lender (`ask`; `nil`, a gesture of this Mac's only);
    /// here, done when the library can change now — `act` changes it and says what to flash, if anything —, the catalog
    /// read again; an error said.
    private func libraryGesture(asking ask: RemoteLibraryRequest?, _ act: () throws -> String?) {
        if mirror != nil { if let ask { askLibrary(ask) }; return }
        guard managementPossible else { return }
        do {
            let said = try act()
            refreshCatalog()
            if let said { flash(said) }
        } catch { problem = Problem(error) }
    }

    /// Removes an imported model: its file. The form goes back to its family's own model.
    func remove(_ card: ModelCard) {
        libraryGesture(asking: .removeModel(card.id)) {
            try ModelImport.remove(card, in: library)
            // An image it made keeps its name in the line.
            if identifier == card.id, !lineState.untouched { quietly { identifier = ModelCard.of(card.family).id } }
            settleLine()
            return String(localized: "Model \(card.name) removed")
        }
    }

    /// Removes a text encoder or a VAE the user imported: its file. A render reads another of the component.
    func remove(_ weights: ImportedWeights) {
        libraryGesture(asking: .removeWeights(weights.id)) {
            try ModelImport.remove(weights, in: library)
            return String(localized: "File \(weights.name) removed")
        }
    }

    /// **Removes a LoRA of the library**: its file, and the LoRA from the stack and from a comparison where it was.
    /// In a mirror the lender removes it once its user agrees (`MirrorLibraryHost`); its library news takes it off this sheet.
    func remove(_ lora: LoRACard) {
        libraryGesture(asking: .removeLoRA(lora.path)) {
            try library.removeLoRA(lora)
            // Its phrase goes with it, unless another model's LoRA has its file's name.
            if !library.loras().contains(where: { $0.rawName == lora.rawName }) { WriterGesture.shared.setNote("", of: lora.rawName) }
            quietly {
                loras.removeAll { $0.path == lora.path }
                for i in brackets.indices { brackets[i].loras.removeAll { $0 == lora.path } }
            }
            settleLine()
            return String(localized: "LoRA \(lora.name) removed")
        }
    }

    /// The model chosen in the form is not installed: offer its family.
    func installSelectedModel() {
        guard let f = modelToInstall else { return }
        offerInstall(f)
    }

    /// **What « Stop » does to the job under way**, its tooltip: an installation keeps what it downloaded, an import keeps
    /// nothing half-copied and never touches the user's file.
    var libraryStopHelp: String {
        switch libraryJobTask {
        case .importing: String(localized: "Stops the import: nothing half-copied enters the library, and no file of yours is touched")
        case .installing, .installingTool, .downloadingTurbo: String(localized: "Stops the installation: what was downloaded is kept, and the next installation resumes from it")
        // The one job of its kind: the library's move (`moveLibrary`).
        case .other: String(localized: "Stops the move: the library stays where it was, untouched")
        }
    }

    /// Stops the installation in progress; what was downloaded is kept, and the next attempt resumes from it. An import
    /// stops its copy (`importFiles`).
    func cancelLibraryJob() {
        // In a mirror, Stop stops this Mac's own upload if one runs (`MirrorUpload.swift`), else the lender's job.
        if let m = mirror, m.uploads.current == nil {
            turboAwaited = nil
            if m.uploads.waiting { stopWaitingUploads() } else { askLibrary(.cancel) }
            return
        }
        libraryJobCancellation?.cancel()
    }

    /// **Renders the model with another of its stacks whole on disk** (`Library.choose`).
    func use(_ model: ModelCard, stack: Stack) {
        if use(model, model.places(stack)) {
            flash(String(localized: "\(model.name) now renders with its \(StackChoice.name(stack)) version"))
        }
    }

    /// Why a component's file cannot be chosen now, or `nil`. A render under way is no reason: its job names its files.
    var weightsRefusal: String? { libraryBlocker ?? installBlocker }

    /// **Renders the published model with these files from now on** — the sheet's « Switch to … », « Use » after an import, another
    /// Mac's request: the library's choice, over what its family's models had kept. In a mirror, asked of the lender.
    /// Whether it was done here.
    @discardableResult
    func use(_ model: ModelCard, _ places: [Component: String]) -> Bool {
        if mirror != nil { askLibrary(.use(model.id, places)); return false }
        if let reason = weightsRefusal { problem = Problem(reason); return false }
        do { try library.choose(model, places) } catch { problem = Problem(error); return false }
        forgetWeights(of: model)
        refreshCatalog()
        keepForm()
        return true
    }

    /// The files the model had kept, let go, and the text encoder and the VAE the others of its family had: chosen for them all
    /// since. Another model keeps its own DiT.
    func forgetWeights(of model: ModelCard) {
        for card in cards where card.published == model { kept.models[card.id]?.weights = nil }
        for card in cards where card.family == model.family && card.published != model { forgetShared(of: card) }
        writeKept()
    }

    /// The text encoder and the VAE the other models of its family had kept: come back with one of them, they would undo the
    /// choice the rack just made for them all.
    private func forgetSiblings(of model: ModelCard) {
        for card in cards where card.family == model.family && card.id != model.id { forgetShared(of: card) }
        writeKept()
    }

    private func forgetShared(of card: ModelCard) { kept.models[card.id]?.weights?.removeAll { $0.component != .dit } }

    /// **The rack reads the window's model from these files** — its menus: those the library holds, the others left as they are. An imported model's DiT is its own.
    func read(_ places: [Component: String]) {
        let asked = unread(places)
        guard !asked.isEmpty else { return }
        weightChoices.read.merge(asked) { _, new in new }
        choose(asked)
    }

    /// The same for a recipe only looked at: the line reads them, and the library's choice waits for `commitLine`.
    func borrow(_ places: [Component: String]) {
        let asked = unread(places)
        guard !asked.isEmpty else { return }
        borrowedWeights.merge(asked) { _, new in new }
        weightChoices.read.merge(asked) { _, new in new }
    }

    /// Of `places`, those the library holds for the window's model and the line does not read.
    func unread(_ places: [Component: String]) -> [Component: String] {
        guard let card else { return [:] }
        return places.filter { c, place in
            weightChoices.read[c] != place && !(c == .dit && card.isImported) && weightChoices.of(c).contains { $0.place == place }
        }
    }

    /// The library's choice, from now on: `asked`, which the line reads.
    func choose(_ asked: [Component: String]) {
        guard let card else { return }
        if mirror != nil { askLibrary(.use(card.published.id, asked)); return }
        do { try library.choose(card.published, asked) } catch { problem = Problem(error) }
        forgetSiblings(of: card)
        refreshCatalog()
        keepForm()
    }

    /// Uninstalls a stack of a published model — what the other installed one reads stays — or the whole model (`nil`).
    func uninstall(_ model: ModelCard, stack: Stack? = nil) {
        libraryGesture(asking: .uninstall(model.id, stack)) {
            let installer = Installer(library: library), staying = installer.staying(model, stack: stack)
            try installer.uninstall(model, stack: stack)
            let done = stack.map { String(localized: "\(StackChoice.name($0)) version of \(model.name) removed") }
                ?? String(localized: "\(model.name) uninstalled")
            guard !staying.isEmpty else { return done }
            return done + ". " + String(localized: "The files in \(staying.joined(separator: ", ")) stay: that folder is linked.")
        }
    }

    func emptyDownloads() {
        libraryGesture(asking: .discard) {
            try library.emptyDownloads()
            return nil
        }
    }

    /// Deletes what version 0.21 left in the library and this one never reads (`Library.legacyFiles`) — on this Mac only.
    func releaseLegacy() {
        libraryGesture(asking: nil) {
            let freed = try library.releaseLegacy()
            return String(localized: "\(Figures.disk(freed)) freed")
        }
    }

    /// The library folder, in the Finder.
    func showInFinder() {
        guard mirror == nil else { return }
        NSWorkspace.shared.activateFileViewerSelecting([library.root])
    }

    /// A job on the library in the background: it reads and writes GBs, the main thread does not wait.
    /// `stopped`: what « Stop » flashes, when « what was downloaded is kept » is not all.
    /// The job is handed the library, its token, its journal (a terminal's rows: the tooltip) and where an
    /// installation tells its progress — heard here ten times a second at most.
    func launchLibraryJob<T: Sendable>(
        _ title: String, stopped: String? = nil, task: RemoteLibraryJob.Task = .other,
        _ job: @escaping @Sendable (Library, Cancellation, @escaping @Sendable (String) -> Void,
                                    @escaping @Sendable (Installer.Progress) -> Void) async throws -> T,
        end: @escaping @MainActor (T) -> Void
    ) {
        libraryJob = title
        libraryJobTask = task
        libraryJobJournal = []
        libraryJobProgress = nil
        problem = nil
        let b = library
        let cancellation = Cancellation()
        libraryJobCancellation = cancellation
        Task.detached(priority: .userInitiated) { [weak self] in
            let journal: @Sendable (String) -> Void = { rowLine in Task { @MainActor in self?.libraryJobJournal.append(rowLine) } }
            let heard = Mutex(Date.distantPast)
            let progress: @Sendable (Installer.Progress) -> Void = { p in
                let now = Date()
                // The first and the last word of a file always pass: its name, then its bytes whole.
                let due = heard.withLock { last in
                    guard now.timeIntervalSince(last) >= 0.1 || p.received == 0 || p.received == p.total else { return false }
                    last = now
                    return true
                }
                if due { Task { @MainActor in if self?.libraryJob != nil { self?.libraryJobProgress = p } } }
            }
            let result: Result<T, Error>
            do { result = .success(try await job(b, cancellation, journal, progress)) } catch { result = .failure(error) }
            await MainActor.run {
                guard let self else { return }
                self.libraryJob = nil
                self.libraryJobProgress = nil
                self.libraryJobCancellation = nil
                self.refreshCatalog()
                switch result {
                case .success(let r): end(r)
                case .failure(let e):
                    self.awaitedInstall = nil
                    // « Stop » cancels the token: the engine throws `EngineError.cancelled`.
                    if EngineError(e) == .cancelled {
                        self.flash(stopped ?? String(localized: "Stopped — what was downloaded is kept: the installation resumes where it stopped."))
                    } else {
                        self.problem = Problem(e)
                    }
                }
                // Jobs that entered the queue meanwhile waited for the library's (`next()`).
                self.next()
            }
        }
    }
}
