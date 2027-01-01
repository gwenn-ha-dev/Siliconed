// **`AppState`: the models' turbo LoRAs** (`TurboLoRA`) — offered where a model is installed (the Models sheet) and where its
// LoRAs are set (the line), downloaded by the library's one job, put in the rack at its steps once there.

import SiliconedKit
import SwiftUI

extension AppState {
    /// **The turbo LoRA to offer for `model`**: the one its manifest names, unless the library — this Mac's, or the lender's in
    /// a mirror — holds it.
    func turboToOffer(_ model: ModelCard) -> TurboLoRA? {
        guard let turbo = model.turbo, turbo.among(installedLoRAs.map(\.card)) == nil else { return nil }
        return turbo
    }

    /// The bytes it still takes: what an interrupted download left on this Mac's disk is kept.
    func turboLeft(_ model: ModelCard) -> Int {
        mirror != nil ? model.turbo?.file.bytes ?? 0 : Installer(library: library).turboLeft(model.published)
    }

    /// **« Download »**: at once where the model's license, which is the LoRA's, was accepted; else the Models sheet opens on
    /// its terms.
    func takeTurbo(_ model: ModelCard) {
        let model = model.published
        guard licenseAccepted(model) else { offerTurbo(model); return }
        downloadTurbo(model)
    }

    /// The Models sheet on the turbo LoRA alone: its terms, its size, and « Accept and Download ».
    func offerTurbo(_ model: ModelCard) {
        installOffer = InstallOffer(model: model.published, stack: model.published.preselectedStack, turbo: true, turboAlone: true)
        managementOpen = true
    }

    /// The terms shown in the sheet, accepted.
    func acceptAndDownloadTurbo(_ model: ModelCard) {
        if mirror == nil {
            guard managementPossible else { return }
            do { try library.acceptLicense(model) } catch { problem = Problem(error); return }
        }
        installOffer = nil
        downloadTurbo(model, accepting: true)
    }

    /// `accepting`: the license was just shown and accepted. `asked`: a borrowing Mac's request (`MirrorLibraryHost`), which
    /// changes nothing of this Mac's rack.
    func downloadTurbo(_ model: ModelCard, accepting: Bool = false, asked: Bool = false) {
        guard let turbo = model.turbo else { return }
        if mirror != nil {
            guard libraryManageable else { return }
            turboAwaited = TurboAwaited(model: model)
            askLibrary(.installTurbo(model.id, digest: accepting ? LicenseDigest.of(model, places: model.places(model.preselectedStack), turbo: true) : nil))
            return
        }
        guard managementPossible else { return }
        launchLibraryJob(Self.turboJobTitle(model), task: .downloadingTurbo(model.id)) { b, cancellation, journal, progress in
            var installer = Installer(library: b)
            installer.journal = journal
            installer.cancellation = cancellation
            installer.progress = progress
            try await installer.installTurbo(model)
        } end: { [weak self] (_: Void) in
            guard let self else { return }
            flash(Self.turboSaid(turbo, model), offering: asked ? nil : arrived(turbo, for: model))
        }
    }

    static func turboJobTitle(_ model: ModelCard) -> String { String(localized: "Downloading the turbo LoRA of \(model.name)") }

    private static func turboSaid(_ turbo: TurboLoRA, _ model: ModelCard) -> String {
        let steps = String(turbo.recipe.steps), own = String(model.defaultSteps)
        return String(localized: "Turbo LoRA ready: \(model.name) renders in \(steps) steps instead of \(own)")
    }

    /// **The turbo LoRA in the stack of `model`**: in the rack when it holds that model — on at strength 1, any other distilled
    /// one off, its steps and its guidance following (`followStated`) —, else in what is kept for the model, found when the
    /// rack comes to it.
    func pose(_ turbo: TurboLoRA, on model: ModelCard) {
        guard card?.published == model else {
            guard mirror == nil else { return }
            kept.models[model.id] = .taking(turbo, over: kept.models[model.id], on: model, guidance: model.guidance)
            writeKept()
            return
        }
        guard let lora = turbo.among(compatibleLoras) else { return }
        // A model just installed under the rack: its guidance was not known before.
        if guidance == nil { guidance = defaultGuidance }
        var stack = loras.filter { $0.path != lora.path }
        for i in stack.indices where stated(by: [stack[i]]) != nil { stack[i].on = false }
        loras = stack + [LoRASlot(entering: lora.path)]
    }

    /// **The turbo LoRA downloaded goes in its stack**, unless that is a line that takes nothing by itself (`lineTakesArrivals`): it is then
    /// left to « Use », beside the message.
    func arrived(_ turbo: TurboLoRA, for model: ModelCard) -> ToastOffer? {
        guard card?.published == model, !lineTakesArrivals else { pose(turbo, on: model); return nil }
        return ToastOffer(help: String(localized: "Render with it from now on: \(turbo.name)")) { [weak self] in self?.pose(turbo, on: model) }
    }

    /// Whether `path` is the turbo LoRA the app offers for another model than the chosen one.
    func isAnothersTurbo(_ path: String) -> Bool {
        guard let card else { return false }
        return card.turbo?.isAt(path) != true && ModelCard.allCards.contains { $0.turbo?.isAt(path) == true }
    }

    /// **The turbo LoRA asked of the lender** (`turboAwaited`), waited for while the job it asked can bring it: forgotten when the
    /// lender refuses before one began, or once another begins — it failed, and what a later job brings was not asked here.
    struct TurboAwaited {
        let model: ModelCard
        var begun = false
    }

    /// A job of the lender's library begins.
    func turboJobBegan() {
        if turboAwaited?.begun == true { turboAwaited = nil } else { turboAwaited?.begun = true }
    }

    /// The lender refused something.
    func turboRefused() { if turboAwaited?.begun == false { turboAwaited = nil } }

    /// In a mirror: the LoRA asked of the lender is there, and goes in the rack.
    func poseAwaitedTurbo() {
        guard let model = turboAwaited?.model, let turbo = model.turbo, card?.published == model, turbo.among(compatibleLoras) != nil else { return }
        turboAwaited = nil
        flash(Self.turboSaid(turbo, model), offering: arrived(turbo, for: model))
    }
}

extension ModelCard {
    /// The scale the published model guides at, its pipeline's; `nil`, it does not guide.
    fileprivate var guidance: Double? {
        let m = traits.manifest
        return m.model.guides == true ? PublishedPipeline.shipped(m.pipeline).defaults.guidanceScale : nil
    }
}
