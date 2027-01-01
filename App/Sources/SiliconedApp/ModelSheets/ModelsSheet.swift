// **The "Models" sheet: what the app has installed, what it weighs, and what it takes to render it.**
//
// The app lives in its own space (`Library.standard`) and fills it itself: a model is installed from its
// publishers' repositories — each file downloaded at a pinned revision and verified, as published — in one
// version or both, and everything can be removed. Each row states its place on disk — or, before
// installing, the one it will take. Everything that goes can be downloaded again: that is the rule that
// allows removing without remorse.
//
// Nothing is removed during a render or an installation (both read and write GBs); an installation stops
// mid-download, keeping what it downloaded: the next attempt resumes from it.
//
// **Nothing comes preinstalled, and nothing is downloaded before the user has read**: « Install »
// opens, under the model's row, its license and the place it will take; « Accept and Install » records
// the acceptance in the library (`Library.acceptLicense`), then downloads. The models are shown in the
// order of `ModelCard.allCards`.
//
// **The writer installs alone** (`Installer.installWriter`), on its own line: its language model without the image model
// its encoder comes with. Its files are that family's: neither installation downloads what the other brought, and
// removing one keeps what the other reads. On this Mac only: following another Mac, the writer is that Mac's.

import AppKit
import SiliconedKit
import SwiftUI

struct ModelManagement: View {
    @Bindable var app: AppState
    @Environment(\.dismiss) private var shutDown
    @State private var removal: Removal?
    @State private var importedRemoval: ModelCard?
    @State private var weightsRemoval: ImportedWeights?
    @State private var loraRemoval: LoRACard?
    @State private var legacyRemoval = false
    @State private var writerRemoval: Family?

    /// What we are about to remove, for the duration of the confirmation: a model, or one of its stacks.
    struct Removal: Identifiable {
        let model: ModelCard
        var stack: Stack?
        var id: String { model.id + "/" + (stack?.rawValue ?? "") }
    }

    var body: some View {
        VStack(spacing: 0) {
            headerView
            Divider()
            ScrollViewReader { list in
                Form {
                    Section {
                        ForEach(models) { modelLine($0) }
                    } header: {
                        Text("Publishers’ models")
                    } footer: {
                        Text("Each file is downloaded at a pinned revision and verified (sha256): the weights are the publishers’ files, as published.")
                            .font(.caption).foregroundStyle(Palette.secondary)
                    }
                    if let writers = app.occupancy?.writers, !writers.isEmpty {
                        Section {
                            ForEach(writers) { writerLine($0) }
                        } header: {
                            Text("Writer")
                        } footer: {
                            Text("The writer’s language model, without the image model it comes with.")
                                .font(.caption).foregroundStyle(Palette.secondary)
                        }
                    }
                    Section {
                        ForEach(Restorer.all, id: \.id) { RestorerLine(app: app, restorer: $0) }
                    } header: {
                        Text("Enlargement")
                    } footer: {
                        Text("Enlarges the images of the gallery (Retouch › Enlarge); it generates none by itself.")
                            .font(.caption).foregroundStyle(Palette.secondary)
                    }
                    if !imported.isEmpty {
                        Section("Imported models") {
                            ForEach(imported) { importedLine($0) }
                        }
                    }
                    if let weights = app.occupancy?.weights, !weights.isEmpty {
                        Section("Imported text encoders and VAEs") {
                            ForEach(weights) { weightsLine($0) }
                        }
                    }
                    let unreadable = app.occupancy?.unreadableLoRAs ?? []
                    if !app.installedLoRAs.isEmpty || !unreadable.isEmpty {
                        Section("LoRA") {
                            ForEach(app.installedLoRAs, id: \.card.path) { loraLine($0.card, $0.bytes) }
                            ForEach(unreadable, id: \.card.path) { unreadableLoraLine($0) }
                        }
                    }
                    if let t = app.occupancy?.legacy, t > 0 {
                        Section {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Files no longer read")
                                    Text("Siliconed no longer reads them: it renders with the publishers’ files, as published.")
                                        .font(.caption).foregroundStyle(Palette.secondary)
                                }
                                Spacer()
                                Text(Figures.disk(t)).monospacedDigit().foregroundStyle(Palette.secondary)
                                Button("Free…") { legacyRemoval = true }
                                    .unavailable(app.mirror.map { String(localized: "Only “\($0.macName)” frees the files its library no longer reads.") }
                                                 ?? app.managementRefusal)
                            }
                        }
                    }
                    if let t = app.occupancy?.downloads, t > 0 {
                        Section {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Interrupted downloads")
                                    if let models = app.occupancy?.downloading, !models.isEmpty {
                                        Text(verbatim: models.formatted(.list(type: .and))).font(.caption)
                                    }
                                    Text("Resumed at the next installation, or discarded.").font(.caption).foregroundStyle(Palette.secondary)
                                }
                                Spacer()
                                Text(Figures.disk(t)).monospacedDigit().foregroundStyle(Palette.secondary)
                                DiscardDownloads(app: app)
                            }
                        }
                    }
                }
                .formStyle(.grouped)
                // An offer opened from elsewhere (the line, `silicontrol`) is often below what the sheet shows.
                .onAppear { show(app.installOffer, in: list) }
                .onChange(of: app.installOffer?.model) { show(app.installOffer, in: list) }
                .onAppear { show(app.restorerOffer, in: list) }
                .onChange(of: app.restorerOffer?.id) { show(app.restorerOffer, in: list) }
            }
            Divider()
            footer
        }
        .frame(minWidth: 640, idealWidth: 680, minHeight: 560, idealHeight: 700)
        .onAppear { app.refreshCatalog() }
        .onDisappear { app.installOffer = nil; app.restorerOffer = nil }
        .confirmationDialog("Delete the files no longer read?", isPresented: $legacyRemoval) {
            Button("Delete", role: .destructive) { app.releaseLegacy() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Nothing is migrated: what this version renders with is downloaded from its publisher.")
        }
        .confirmationDialog(importedRemoval.map { String(localized: "Remove \($0.name)?") } ?? "",
                            isPresented: Binding(get: { importedRemoval != nil }, set: { if !$0 { importedRemoval = nil } }),
                            presenting: importedRemoval) { card in
            Button("Remove", role: .destructive) { app.remove(card) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Its file is deleted from the library. To get it back, import it again.")
        }
        .confirmationDialog(weightsRemoval.map { String(localized: "Remove \($0.name)?") } ?? "",
                            isPresented: Binding(get: { weightsRemoval != nil }, set: { if !$0 { weightsRemoval = nil } }),
                            presenting: weightsRemoval) { weights in
            Button("Remove", role: .destructive) { app.remove(weights) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Its file is deleted from the library. To get it back, import it again.")
        }
        .confirmationDialog(loraRemoval.map { String(localized: "Remove the LoRA \($0.name)?") } ?? "",
                            isPresented: Binding(get: { loraRemoval != nil }, set: { if !$0 { loraRemoval = nil } }),
                            presenting: loraRemoval) { lora in
            Button("Remove", role: .destructive) { app.remove(lora) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Its file is deleted from the library. To get it back, import it again.")
        }
        .confirmationDialog("Remove the writer?", isPresented: Binding(get: { writerRemoval != nil }, set: { if !$0 { writerRemoval = nil } }),
                            presenting: writerRemoval) { f in
            Button("Remove", role: .destructive) { app.uninstall(.writer(f)) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Its files are deleted, but those an installed model reads; installing it again downloads them again.")
        }
        .confirmationDialog(removalTitle, isPresented: Binding(get: { removal != nil }, set: { if !$0 { removal = nil } }),
                            presenting: removal) { r in
            Button(r.stack == nil ? "Uninstall" : "Remove", role: .destructive) { app.uninstall(r.model, stack: r.stack) }
            Button("Cancel", role: .cancel) {}
        } message: { r in
            Text(verbatim: removalMessage(r.model, r.stack))
        }
    }

    private func removalMessage(_ model: ModelCard, _ stack: Stack?) -> String {
        // Another Mac's library is not read from here.
        let installer = app.mirror == nil ? Installer(library: app.library) : nil
        let staying = installer?.staying(model, stack: stack) ?? [], stranded = installer?.stranded(model, stack: stack).count ?? 0
        let what = if !staying.isEmpty {
            String(localized: "The files in \(staying.joined(separator: ", ")) stay: that folder is linked.")
        } else if model.allFiles.contains(where: \.brought) {
            stack == nil ? String(localized: "The DiT, encoder and VAE are deleted, but those another installed model reads; installing again downloads them again, except the file you imported: import it again yourself.")
                : String(localized: "The files this version alone reads are deleted; installing it again downloads them again, except the file you imported: import it again yourself.")
        } else {
            stack == nil ? String(localized: "The DiT, encoder and VAE are deleted, but those another installed model reads; installing again downloads them again.")
                : String(localized: "The files this version alone reads are deleted; installing it again downloads them again.")
        }
        return stranded == 0 ? what : what + " " + String(localized: "\(stranded) imported models that read these files will no longer render.")
    }

    // ── An imported model ──

    private var imported: [Library.Occupancy.ImportedPart] {
        AppState.inDisplayOrder(app.occupancy?.imported ?? [], family: \.card.family)
    }

    private func importedLine(_ part: Library.Occupancy.ImportedPart) -> some View {
        let card = part.card, bytes = part.bytes
        let ready = app.readySet.contains(card.id)
        return HStack(spacing: 12) {
            Image(systemName: ready ? "checkmark.circle.fill" : "exclamationmark.circle")
                .foregroundStyle(ready ? .green : Palette.caution).frame(width: 18)
            VStack(alignment: .leading, spacing: 3) {
                Text(card.name).fontWeight(.medium)
                Text(ready ? String(localized: "\(card.family.name) architecture")
                           : String(localized: "\(card.family.name) architecture — needs its family’s encoder and VAE"))
                    .font(.caption).foregroundStyle(Palette.secondary)
                if let note = AppState.besideNote(part.beside, card.family) {
                    Text(verbatim: note).font(.caption).foregroundStyle(Palette.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer()
            Text(Figures.disk(bytes)).monospacedDigit().foregroundStyle(Palette.secondary)
            if ready {
                useButton(card)
            } else {
                Button("Install…") { app.offerInstall(card.published) }
                    .unavailable(app.libraryRefusal)
            }
            Button { importedRemoval = card } label: { Image(systemName: "trash") }
                .buttonStyle(.borderless).help("Remove this model")
                .accessibilityLabel(Text("Remove this model"))
                .unavailable(app.libraryRefusal)
        }
        .padding(.vertical, 2)
    }

    // ── An imported text encoder or VAE ──

    private func weightsLine(_ w: ImportedWeights) -> some View {
        HStack(spacing: 12) {
            Image(systemName: "shippingbox").foregroundStyle(Palette.secondary).frame(width: 18)
            VStack(alignment: .leading, spacing: 3) {
                Text(verbatim: w.name).fontWeight(.medium).lineLimit(1)
                let models = w.families.map { ModelCard.of($0).name }.formatted(.list(type: .and))
                Text(w.component == .vae ? String(localized: "VAE for \(models)") : String(localized: "Text encoder for \(models)"))
                    .font(.caption).foregroundStyle(Palette.secondary)
                if let note = AppState.towerNote(w.borrowing ?? []) {
                    Text(verbatim: note).font(.caption).foregroundStyle(Palette.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            WeightsTag(format: w.format)
            Spacer()
            Text(Figures.disk(w.bytes)).monospacedDigit().foregroundStyle(Palette.secondary)
            Button { weightsRemoval = w } label: { Image(systemName: "trash") }
                .buttonStyle(.borderless).help("Remove this file")
                .accessibilityLabel(Text("Remove this file"))
                .unavailable(app.libraryRefusal)
        }
        .padding(.vertical, 2)
    }

    // ── A LoRA ──

    private func loraLine(_ l: LoRACard, _ bytes: Int) -> some View {
        HStack(spacing: 12) {
            Image(systemName: "slider.horizontal.3").foregroundStyle(Palette.secondary).frame(width: 18)
            VStack(alignment: .leading, spacing: 3) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(verbatim: l.name).fontWeight(.medium).lineLimit(1)
                    let family = Family(rawValue: l.target)?.name ?? l.target
                    Text(l.smallestRank == l.rank ? String(localized: "for \(family) · rank \(l.rank)")
                         : String(localized: "for \(family) · ranks \(l.smallestRank)–\(l.rank)"))
                        .font(.caption).foregroundStyle(Palette.secondary)
                }
                .help(l.fromItsMetadata.joined(separator: "\n"))
                if app.offersAssistant { LoRANoteField(rawName: l.rawName) }
            }
            Spacer()
            Text(Figures.disk(bytes)).monospacedDigit().foregroundStyle(Palette.secondary)
            loraTrash(l)
        }
        .padding(.vertical, 2)
    }

    private func loraTrash(_ l: LoRACard) -> some View {
        Button { loraRemoval = l } label: { Image(systemName: "trash") }
            .buttonStyle(.borderless).help("Remove this LoRA")
            .accessibilityLabel(Text("Remove this LoRA"))
            .unavailable(app.libraryRefusal)
    }

    /// What a LoRA does, in a line of the user's, for the assistant.
    private struct LoRANoteField: View {
        let rawName: String

        var body: some View {
            let writer = WriterGesture.shared, note = writer.loraNotes[rawName] ?? ""
            TextField("What it does, for the assistant", text: Binding(get: { note }, set: { writer.setNote($0, of: rawName) }),
                      prompt: Text("What it does, for the assistant (optional)"))
                .labelsHidden()
                .textFieldStyle(.plain)
                .font(.caption)
                .lineLimit(1)
        }
    }

    /// A LoRA that no longer reads, out of every list but this one: why, in the words of an import's refusal.
    private func unreadableLoraLine(_ l: UnreadableLoRA) -> some View {
        let problem = Problem(l.reason)
        return HStack(spacing: 12) {
            Image(systemName: "exclamationmark.circle").foregroundStyle(Palette.caution).frame(width: 18)
            VStack(alignment: .leading, spacing: 3) {
                Text(verbatim: l.card.name).fontWeight(.medium).lineLimit(1)
                Text(verbatim: [problem.title, problem.detail].compactMap { $0 }.joined(separator: "\n"))
                    .font(.caption).foregroundStyle(Palette.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            Text(Figures.disk(l.bytes)).monospacedDigit().foregroundStyle(Palette.secondary)
            loraTrash(l.card)
        }
        .padding(.vertical, 2)
    }

    // ── What the sheet lists: the published models, in the order every list shows them ──

    private var models: [Library.Occupancy.ModelPart] {
        AppState.inDisplayOrder(app.occupancy?.models ?? [], family: \.card.family)
    }

    // ── Header and footer ──

    private var headerView: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Models").font(.title2.weight(.semibold))
                    Text(verbatim: app.libraryTitle)
                        .font(.caption).foregroundStyle(Palette.secondary).textSelection(.enabled)
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer()
                Button("Import…") { app.chooseToImport() }
                    .help("A model, a text encoder, a VAE or a LoRA, as published.")
                    .unavailable(app.importRefusal)
                Button("Show in Finder") { app.showInFinder() }
                    // The library's disk absent, the Finder has nothing to show: greyed, as in Settings.
                    .unavailable(app.localOnlyHelp ?? app.libraryBlocker)
            }
            if app.visibleReady.isEmpty {
                Text("Nothing comes with Siliconed. Choose a model: its license and the space it takes are shown before anything is downloaded.")
                    .font(.callout).foregroundStyle(Palette.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(16)
    }

    private var footer: some View {
        HStack(spacing: 12) {
            if let title = app.libraryJob {
                // The installation's bytes, of those to come; the wheel alone before its first file, and for a move.
                if let fraction = app.libraryJobFraction {
                    ProgressView(value: fraction).progressViewStyle(.circular).controlSize(.small)
                } else {
                    ProgressView().controlSize(.small)
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.callout).lineLimit(1)
                    Text(app.libraryJobLine ?? "…")
                        .font(.caption).monospacedDigit().foregroundStyle(Palette.secondary).lineLimit(1)
                }
                .help(app.libraryJobHelp)
                Spacer()
                Button("Stop") { app.cancelLibraryJob() }
                    .help(app.libraryStopHelp)
            } else if app.remoteConfirming {
                ProgressView().controlSize(.small)
                Text("Waiting for confirmation on “\(app.libraryTitle)”").font(.callout).foregroundStyle(Palette.secondary)
                Spacer()
            } else if let problem = app.problem {
                // **What went wrong, where the eye is**: the sheet covers the line, where the problem is said too — an
                // interrupted download, a full disk. It stands in place of the summary until it is closed or another job starts.
                ProblemView(problem: problem) { app.problem = nil }
            } else {
                if let o = app.occupancy {
                    Text(summary(o)).font(.callout).foregroundStyle(Palette.secondary).monospacedDigit()
                }
                Spacer()
            }
            Button("Done") { shutDown() }
                .keyboardShortcut(.defaultAction).tint(Palette.control)
        }
        .padding(16)
        .background(.bar)
    }

    private func summary(_ o: Library.Occupancy) -> String {
        let free = o.free.map { String(localized: "\(Figures.disk($0)) free on disk") }
        let used = o.total == 0 ? String(localized: "Nothing installed") : String(localized: "\(Figures.disk(o.total)) used")
        return [used, free].compactMap { $0 }.joined(separator: " · ")
    }

    /// The row of `offer` brought to the top, its panel under it, once the list has laid it out: centered, a panel taller than the
    /// sheet opened in the middle of its license, its name and its versions out of sight.
    private func show(_ offer: AppState.InstallOffer?, in list: ScrollViewProxy) {
        guard let offer else { return }
        Task { @MainActor in withAnimation { list.scrollTo(offer.model.id, anchor: .top) } }
    }

    private func show(_ offer: AppState.RestorerOffer?, in list: ScrollViewProxy) {
        guard let offer else { return }
        Task { @MainActor in withAnimation { list.scrollTo(offer.id, anchor: .top) } }
    }

    // ── A published model ──

    @ViewBuilder private func modelLine(_ p: Library.Occupancy.ModelPart) -> some View {
        modelRow(p).id(p.card.id)
        if p.isReady, app.installOffer.map({ $0.model != p.card || $0.writer }) ?? true, let turbo = app.turboToOffer(p.card) {
            TurboOffer(app: app, model: p.card, turbo: turbo).padding(.leading, 30)
        }
        if let offer = app.installOffer, offer.model == p.card, !offer.writer { installPanel(offer) }
    }

    /// **Before the first byte**: the stack (when the model has several), the license, and the place on
    /// disk, then the user's answer.
    /// The writer's, alone (`offer.writer`): its files, under the family's license.
    private func installPanel(_ offer: AppState.InstallOffer) -> some View {
        let card = offer.model, family = card.family
        // What the installation will do, read from the disk now (`Installer.plan`): what is left to download,
        // and whether the disk takes it only in place of the model's other stack.
        let own = offer.writer ? app.toolPlan(.writer(family), stack: offer.stack) : app.installPlan(card, stack: offer.stack)
        // Its turbo LoRA, where one is left to download: a box, or all there is to install (`offer.turboAlone`).
        let turbo = offer.writer ? nil : app.turboToOffer(card), left = offer.turbo && turbo != nil ? app.turboLeft(card) : 0
        let free = app.occupancy?.free
        let plan = offer.turboAlone ? RemotePlan(stack: offer.stack, needed: 0, toDownload: 0, fits: true, others: [], releasable: 0, fitsReplacing: false).adding(left, free: free)
            : left > 0 ? own?.adding(left, free: free) : own
        let bytes = plan?.toDownload ?? (offer.writer ? family.writerSize(offer.stack) : card.installedSize(offer.stack))
        let choice = Binding(get: { app.installOffer?.stack ?? offer.stack }, set: { app.installOffer?.stack = $0 })
        return VStack(alignment: .leading, spacing: 12) {
            if card.stacks.count > 1, !offer.turboAlone {
                StackChoice(model: card, stack: choice, writer: offer.writer)
                if let plan, plan.fitsReplacing, let replaced = plan.others.first {
                    Label("Not enough room to keep both: the \(StackChoice.name(replaced)) version will be removed before the download (\(Figures.disk(plan.releasable)) freed). Until the installation is done, \(card.name) cannot render.",
                          systemImage: "exclamationmark.triangle")
                        .font(.callout).foregroundStyle(Palette.caution)
                }
                Divider()
            }
            if let turbo {
                turboTerms(turbo, card, alone: offer.turboAlone)
                Divider()
            }
            if !offer.turboAlone || !app.licenseAccepted(card) {
                LicenseTerms(card: card, places: card.places(offer.stack))
                Divider()
            }
            // What no installation fetches: the publisher's page, then the import.
            let brought = offer.writer || offer.turboAlone ? [] : card.files(offer.stack).filter {
                $0.brought && (app.mirror != nil || !Installer(library: app.library).isPresent($0))
            }
            if !brought.isEmpty {
                ForEach(brought, id: \.self) { broughtNote($0) }
                Divider()
            }
            // Not enough room even in place of the other stack: the installer would refuse anyway
            // (`diskFull`, nothing removed) — said here instead of letting the user accept.
            let tooBig = plan.map { !$0.fits && !$0.fitsReplacing } ?? false
            HStack(alignment: .firstTextBaseline) {
                Label {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(Figures.disk(bytes)) to download")
                        if let free = app.occupancy?.free {
                            Text("\(Figures.disk(free)) free on this disk")
                                .font(.caption)
                                .foregroundStyle(tooBig ? Palette.failure : Palette.secondary)
                        }
                    }
                } icon: { Image(systemName: "internaldrive") }
                Spacer()
            }
            .font(.callout)
            HStack {
                if tooBig {
                    Text("Not enough free space on this disk to install it.")
                        .font(.caption).foregroundStyle(Palette.failure)
                }
                Spacer()
                Button("Cancel") { app.installOffer = nil }
                // Nothing left but the user's file: nothing to accept and install, the license is asked at the first render.
                if brought.isEmpty || bytes > 0 {
                    Button(!offer.turboAlone ? "Accept and Install" : app.licenseAccepted(card) ? "Download" : "Accept and Download") {
                        if offer.turboAlone { app.acceptAndDownloadTurbo(card) }
                        else if offer.writer { app.acceptAndInstall(.writer(family), stack: offer.stack) }
                        else { app.acceptAndInstall(card, stack: offer.stack, replacing: plan?.fitsReplacing ?? false, turbo: offer.turbo) }
                    }
                    .buttonStyle(.prominent)
                    .unavailable(app.libraryRefusal ?? (tooBig ? String(localized: "Not enough free space on this disk to install it.") : nil))
                }
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: Corner.tile).fill(Palette.live.opacity(0.07)))
    }

    /// The turbo LoRA in the panel: a box to take it with the model, or its words when it comes alone.
    private func turboTerms(_ turbo: TurboLoRA, _ card: ModelCard, alone: Bool) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            if alone {
                TurboWords(model: card, turbo: turbo)
            } else {
                Toggle(isOn: Binding(get: { app.installOffer?.turbo ?? false }, set: { app.installOffer?.turbo = $0 })) { TurboWords(model: card, turbo: turbo) }
                    .toggleStyle(.checkbox).tint(Palette.control)
            }
            TurboSource(model: card, turbo: turbo).padding(.leading, alone ? 0 : 20)
        }
        .font(.callout)
    }

    /// A file the user downloads from its publisher, then imports (`PublishedFile.brought`).
    private func broughtNote(_ file: PublishedFile) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("Download “\((file.path as NSString).lastPathComponent)” (\(Figures.disk(file.bytes))) from its publisher, then import it here: Siliconed doesn’t fetch it.",
                  systemImage: "person.crop.circle.badge.checkmark")
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                Button("Open Its Page") { NSWorkspace.shared.open(file.downloadPage) }
                    .help(file.downloadPage.absoluteString)
                Button("Import…") { app.chooseToImport() }
                    .unavailable(app.importRefusal)
            }
        }
        .font(.callout)
    }

    private func modelRow(_ p: Library.Occupancy.ModelPart) -> some View {
        let card = p.card
        return HStack(alignment: .center, spacing: 12) {
            Image(systemName: icon(p)).foregroundStyle(p.isReady ? Color.green : Palette.secondary).frame(width: 18)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(card.name).fontWeight(.medium)
                        .help(Welcome.blurb(card))
                    if let beta = card.beta { BetaBadge(beta) }
                    Text("\(card.defaultSteps) steps").font(.caption).foregroundStyle(Palette.secondary)
                    // The stack rendered, said where there is a choice.
                    if card.stacks.count > 1, let v = p.stack {
                        Text(verbatim: StackChoice.name(v)).font(.caption).foregroundStyle(Palette.secondary)
                            .padding(.horizontal, 5).padding(.vertical, 1)
                            .overlay(Capsule().strokeBorder(Palette.hairline))
                            .help(StackChoice.summary(v, card))
                    }
                    if !card.license.commercial {
                        Text("non-commercial").font(.caption).foregroundStyle(Palette.caution)
                    }
                }
                Text(state(p)).font(.caption).foregroundStyle(Palette.secondary)
            }
            Spacer()
            if p.present {
                Text(Figures.disk(p.bytes)).monospacedDigit().foregroundStyle(Palette.secondary)
            }
            modelButtons(p, card: card)
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder private func modelButtons(_ p: Library.Occupancy.ModelPart, card: ModelCard) -> some View {
        if p.isReady {
            useButton(card)
        } else if let first = p.awaited.first {
            // All is there but what the user brings: nothing to install.
            Button("Open Its Page") { NSWorkspace.shared.open(first.downloadPage) }
                .help(first.downloadPage.absoluteString)
            Button("Import…") { app.chooseToImport() }
                .unavailable(app.importRefusal)
        } else {
            Button(p.present ? "Finish Installing…" : "Install…") { app.offerInstall(card) }
                .help(String(localized: "Shows the license and the space it takes; nothing is downloaded before you accept"))
                .unavailable(app.libraryRefusal
                             ?? (app.installOffer?.model == card ? String(localized: "Its license and the space it takes are shown below.") : nil))
        }
        if p.present {
            Menu {
                // The other stack: rendered at once when it is whole on disk, else offered like a first
                // installation — its size, then « Accept and Install ».
                if p.isReady {
                    ForEach(card.stacks.filter { $0 != p.stack }, id: \.self) { other in
                        Button("Switch to \(StackChoice.name(other))…") {
                            if p.installed.contains(other) { app.use(card, stack: other) } else { app.offerInstall(card, stack: other) }
                        }
                    }
                }
                // Both on disk: either goes alone, what the other reads stays.
                if p.installed.count > 1 {
                    ForEach(p.installed, id: \.self) { v in
                        Button("Remove the \(StackChoice.name(v)) Version…", role: .destructive) { removal = Removal(model: card, stack: v) }
                    }
                }
                Button("Uninstall…", role: .destructive) { removal = Removal(model: card) }
            } label: { Image(systemName: "ellipsis") }
                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                .help("More Actions")
                .accessibilityLabel(Text("More Actions"))
                .unavailable(app.libraryRefusal)
        }
    }

    /// « Use »: the rack takes the model, and the sheet closes — greyed on the rack's own.
    private func useButton(_ card: ModelCard) -> some View {
        Button("Use") { app.identifier = card.id; shutDown() }
            .unavailable(app.identifier == card.id ? String(localized: "The line already renders with this model.") : nil)
    }

    private func icon(_ p: Library.Occupancy.ModelPart) -> String {
        if p.isReady { return "checkmark.circle.fill" }
        return p.present ? "circle.lefthalf.filled" : "arrow.down.circle"
    }

    /// What the model is on this disk, in one line.
    private func state(_ p: Library.Occupancy.ModelPart) -> String {
        let card = p.card
        if p.isReady {
            return app.licenseAccepted(card)
                ? String(localized: "\(card.licenseName) · license accepted")
                : String(localized: "\(card.licenseName) · license not accepted yet: asked at the first render")
        }
        if !p.awaited.isEmpty {
            return String(localized: "Waiting for the file you download from its publisher")
        }
        if p.present { return String(localized: "Incomplete installation — it will resume where it stopped") }
        return String(localized: "≈ \(Figures.disk(card.installedSize(card.preselectedStack))) once installed · \(card.licenseName)")
    }

    // ── The writer alone ──

    @ViewBuilder private func writerLine(_ w: Library.Occupancy.WriterPart) -> some View {
        writerRow(w)
        if let offer = app.installOffer, offer.model.family == w.family, offer.writer { installPanel(offer) }
    }

    /// Ready when it writes — installed alone, or with its family; its stack, else the family's, said.
    private func writerRow(_ w: Library.Occupancy.WriterPart) -> some View {
        let card = ModelCard.of(w.family)
        let family = models.first { $0.card == card }
        let ready = w.isInstalled || family?.isReady == true
        return HStack(alignment: .center, spacing: 12) {
            Image(systemName: ready ? "checkmark.circle.fill" : "arrow.down.circle")
                .foregroundStyle(ready ? Color.green : Palette.secondary).frame(width: 18)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(verbatim: w.family.traits.writerAlone?.name ?? card.name).fontWeight(.medium)
                    if card.stacks.count > 1, let v = w.stack ?? family?.stack {
                        Text(verbatim: StackChoice.name(v)).font(.caption).foregroundStyle(Palette.secondary)
                            .padding(.horizontal, 5).padding(.vertical, 1)
                            .overlay(Capsule().strokeBorder(Palette.hairline))
                    }
                    if !card.license.commercial {
                        Text("non-commercial").font(.caption).foregroundStyle(Palette.caution)
                    }
                }
                Text(writerState(w, card: card, withFamily: family?.isReady == true)).font(.caption).foregroundStyle(Palette.secondary)
            }
            Spacer()
            if w.bytes > 0 {
                Text(Figures.disk(w.bytes)).monospacedDigit().foregroundStyle(Palette.secondary)
            }
            if !w.isInstalled && family?.isReady != true {
                Button("Install…") { app.offerWriterInstall(w.family) }
                    .help(String(localized: "Shows the license and the space it takes; nothing is downloaded before you accept"))
                    .unavailable(app.libraryRefusal
                                 ?? (app.installOffer.map { $0.model.family == w.family && $0.writer } == true
                                     ? String(localized: "Its license and the space it takes are shown below.") : nil))
            }
            if w.isInstalled {
                Menu {
                    ForEach(card.stacks.filter { $0 != w.stack }, id: \.self) { other in
                        Button("Switch to \(StackChoice.name(other))…") { app.offerWriterInstall(w.family, stack: other) }
                    }
                    Button("Remove…", role: .destructive) { writerRemoval = w.family }
                } label: { Image(systemName: "ellipsis") }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                    .help("More Actions")
                    .accessibilityLabel(Text("More Actions"))
                    .unavailable(app.libraryRefusal)
            }
        }
        .padding(.vertical, 2)
    }

    /// What the writer is on this disk, in one line.
    private func writerState(_ w: Library.Occupancy.WriterPart, card: ModelCard, withFamily: Bool) -> String {
        if w.isInstalled {
            return withFamily ? String(localized: "Installed alone · shares its files with \(card.name)")
                              : String(localized: "Installed alone · \(card.licenseName)")
        }
        if withFamily { return String(localized: "Comes with \(card.name), installed") }
        return String(localized: "≈ \(Figures.disk(w.family.writerSize(card.preselectedStack))) once installed · \(card.licenseName)")
    }

    // ── Remove ──

    private var removalTitle: String {
        guard let r = removal else { return "" }
        return r.stack.map { String(localized: "Remove the \(StackChoice.name($0)) version of \(r.model.name)?") }
            ?? String(localized: "Uninstall \(r.model.name)?")
    }
}

/// The interrupted downloads thrown away, asked first: gigabytes to download again. Its own view: the sheet's expression was past the compiler.
private struct DiscardDownloads: View {
    let app: AppState
    @State private var asks = false

    var body: some View {
        Button("Discard…") { asks = true }.unavailable(app.libraryRefusal)
            .confirmationDialog("Delete the interrupted downloads?", isPresented: $asks) {
                Button("Delete", role: .destructive) { app.emptyDownloads() }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("The next installation starts them again from the beginning.")
            }
    }
}

/// **The stack to install**, before « Install… »: each with its place on disk, and what the chosen one changes, in one
/// line. The int8 one is preselected and marked recommended (`ModelCard.preselectedStack`).
struct StackChoice: View {
    let model: ModelCard
    @Binding var stack: Stack
    /// Its family's writer alone: its files' sizes, and what its stack changes.
    var writer = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker("Version", selection: $stack) {
                ForEach(model.stacks, id: \.self) { v in
                    let disk = Figures.disk(writer ? model.family.writerSize(v) : model.installedSize(v))
                    Group {
                        if v == model.preselectedStack {
                            Text("\(Self.name(v)) · \(disk) on disk · recommended")
                        } else {
                            Text("\(Self.name(v)) · \(disk) on disk")
                        }
                    }.tag(v)
                }
            }
            .pickerStyle(.radioGroup).tint(Palette.control)
            .labelsHidden()
            // A stack's line wraps rather than loses its end where the column is narrow.
            .fixedSize(horizontal: false, vertical: true)
            if writer {
                Text(stack == .int8 ? "Smaller on disk and in memory: the version that writes on a Mac with little memory."
                                         : "The publisher’s weights, as published.")
                    .font(.caption).foregroundStyle(Palette.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                Text(Self.summary(stack, model))
                    .font(.caption).foregroundStyle(Palette.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .help(Self.details(stack, model))
            }
        }
    }

    /// The word `silicontrol` takes, the same in every language.
    static func name(_ v: Stack) -> String { v.rawValue }

    /// What the stack changes, without jargon: the family's own sentence where the general one is not true of it
    /// (`FamilyPresentation.summaries`).
    static func summary(_ v: Stack, _ m: ModelCard) -> String {
        if let own = m.traits.presentation.summaries[v] { return String(localized: own) }
        switch v {
        case .float: return String(localized: "The publisher’s weights, as published.")
        case .int8: return String(localized: "Smaller on disk; images slightly different, about as fast.")
        }
    }

    /// Whose bytes, in which format — for whoever wants to know (`FamilyPresentation.details`).
    static func details(_ v: Stack, _ m: ModelCard) -> String {
        if let own = m.traits.presentation.details[v] { return String(localized: own) }
        return String(localized: "The image model and the text encoder in the publisher’s precision (bf16).")
    }
}

/// « Beta », same outlined capsule as the version badge, in the orange of « non-commercial » (a caveat, not an error).
/// Shown where a model in beta is chosen (`ModelCard.beta`), and beside a setting still being settled.
struct BetaBadge: View {
    /// What the hover says.
    var help: LocalizedStringKey

    init(help: LocalizedStringKey) { self.help = help }

    /// Why the model is in beta.
    init(_ beta: Beta) {
        switch beta {
        case .newPort:
            help = "Beta: new in Siliconed and still being settled. Its images and its times may change from one version to the next."
        }
    }
    var body: some View {
        Text("Beta").font(.caption).foregroundStyle(Palette.caution)
            .padding(.horizontal, 5).padding(.vertical, 1)
            .overlay(Capsule().strokeBorder(Palette.caution.opacity(0.6)))
            .help(help)
    }
}
