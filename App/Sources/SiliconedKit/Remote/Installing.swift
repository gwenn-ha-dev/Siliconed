import Foundation

/// **The lending Mac's library, shown and driven from the borrowing one** (the Models sheet, in a mirror). The
/// library is the lender's and common to all its clients: what is installed there, the place it takes, an
/// installation under way — published to every client alike —, and the gestures that change it, each judged again on
/// the lender (model known, disk, license digest, nothing else running).
///
///     lender → borrower
///                  library        models (stacks whole on disk, the one rendered, bytes, license accepted, the
///                                 plan of each stack's installation, the files the user has still to bring), imported
///                                 models, LoRAs, those that no longer read and why, the downloads left, free space
///                  job            the installation under way: a task and a phase, structured — the borrower says it in
///                                 its language; `nil`: none
///     borrower → lender
///                  install        a model in a stack, with the digest of the license text shown
///                                 (`LicenseDigest`): the lender accepts only its own
///                  installTurbo   a model's turbo LoRA alone, with that digest where its license is not accepted yet
///                  installTool    a writer alone or a restorer (`LibraryTool`), with that digest; uninstallTool
///                  cancel, use, uninstall, removeModel, removeWeights, removeLoRA, discard
///
/// **The borrower plans nothing from its own disk**: `Installer.plan` reads the lender's store, so the lender sends each
/// plan (`RemotePlan`) with its model. No byte of weight crosses, and no path of the lender's but a LoRA's — the name
/// the catalog already gives it for a render (`MirrorCatalog.loras`), and the one a removal asks for. Why a LoRA no
/// longer reads names its file alone, without its folders.
package struct RemoteLibrary: Codable, Equatable, Sendable {
    package struct Part: Codable, Equatable, Sendable {
        /// The published model's id.
        package var model: String
        /// `Library.Occupancy.ModelPart`: the stacks whole on disk, whether it renders, the stack rendered, the bytes there.
        package var installed: [Stack]
        package var isReady: Bool
        package var stack: Stack?
        package var bytes: Int
        /// The model's license is accepted on the lender (`Library.isLicenseAccepted`).
        package var accepted: Bool
        /// What installing each stack would do, against the lender's disk now.
        package var plans: [RemotePlan]
        /// `Library.Occupancy.ModelPart.awaited`, each file by its place under `store/`: the same on every Mac, and
        /// the borrower reads the rest in its own catalog (one build on both).
        package var awaited: [String] = []
        package func plan(_ stack: Stack) -> RemotePlan? { plans.first { $0.stack == stack } }
    }

    /// A tool of the lender's library (`LibraryTool`): the stack installed, `nil` where it is not, its bytes, its license
    /// accepted there, and what installing each of its stacks would do.
    package struct Tool: Codable, Equatable, Sendable {
        package var tool: LibraryTool
        package var stack: Stack?
        package var bytes: Int
        package var accepted: Bool
        package var plans: [RemotePlan]
        package func plan(_ stack: Stack) -> RemotePlan? { plans.first { $0.stack == stack } }
        package init(tool: LibraryTool, stack: Stack?, bytes: Int, accepted: Bool, plans: [RemotePlan]) {
            self.tool = tool; self.stack = stack; self.bytes = bytes; self.accepted = accepted; self.plans = plans
        }
    }

    /// A model imported on the lender: what the borrower's lists say of it. Its file stays there.
    package struct Imported: Codable, Equatable, Sendable {
        package var id: String
        package var name: String
        package var family: Family
        package var bytes: Int
        /// What its file holds that no render reads (`ModelImport.beside`).
        package var beside: [Component]
        package init(id: String, name: String, family: Family, bytes: Int, beside: [Component] = []) {
            self.id = id; self.name = name; self.family = family; self.bytes = bytes; self.beside = beside
        }
    }

    /// A LoRA of the lender's library: what its line in the borrower's Models sheet says. Its file stays there.
    package struct LoRA: Codable, Equatable, Sendable {
        package var path: String
        package var rawName: String
        package var target: String
        package var rank: Int, smallestRank: Int
        package var resolution: String?, trainedOn: String?, trainerName: String?
        package var triggers: [String]
        package var bytes: Int

        package init(_ card: LoRACard, bytes: Int) {
            path = card.path; rawName = card.rawName; target = card.target
            rank = card.rank; smallestRank = card.smallestRank
            resolution = card.resolution; trainedOn = card.trainedOn; trainerName = card.trainerName; triggers = card.triggers
            self.bytes = bytes
        }

        package var card: LoRACard {
            LoRACard(path: path, rawName: rawName, target: target, rank: rank, smallestRank: smallestRank, resolution: resolution,
                     trainedOn: trainedOn, trainerName: trainerName, triggers: triggers)
        }
    }

    /// `UnreadableLoRA`, as it crosses.
    package struct Unreadable: Codable, Equatable, Sendable {
        package var path: String
        package var target: String
        package var reason: EngineError
        package var bytes: Int

        package init(_ l: UnreadableLoRA) {
            path = l.card.path; target = l.card.target; bytes = l.bytes
            reason = l.reason.naming(only: l.card.path)
        }

        package var lora: UnreadableLoRA {
            UnreadableLoRA(card: LoRACard(path: path, rawName: LoRACard.rawName(path: path), target: target, rank: 0, smallestRank: 0),
                           reason: reason, bytes: bytes)
        }
    }

    package var parts: [Part]
    package var tools: [Tool] = []
    package var imported: [Imported]
    package var weights: [ImportedWeights]
    package var loras: [LoRA]
    package var unreadable: [Unreadable]
    package var downloads: Int
    package var free: Int?

    package init(parts: [Part], tools: [Tool] = [], imported: [Imported] = [], weights: [ImportedWeights] = [], loras: [LoRA] = [],
                 unreadable: [Unreadable] = [], downloads: Int, free: Int?) {
        self.parts = parts; self.tools = tools; self.imported = imported; self.weights = weights; self.loras = loras
        self.unreadable = unreadable; self.downloads = downloads; self.free = free
    }

    /// The lender's snapshot of what it holds. Reads the disk for the plans: when the library changes, not at each tick.
    /// `loras`: the library's LoRAs as the lender already read them (`AppState.installedLoRAs`).
    package init(_ o: Library.Occupancy, loras: [(card: LoRACard, bytes: Int)], in library: Library) {
        let installer = Installer(library: library)
        parts = o.models.map { p in
            Part(model: p.card.id, installed: p.installed, isReady: p.isReady, stack: p.stack,
                 bytes: p.bytes,
                 accepted: library.isLicenseAccepted(p.card),
                 plans: p.card.stacks.map { RemotePlan(installer.plan(p.card, $0)) },
                 awaited: p.awaited.map(\.place))
        }
        tools = o.writers.map { w in
            let card = ModelCard.of(w.family)
            return Tool(tool: .writer(w.family), stack: w.isInstalled ? w.stack : nil, bytes: w.bytes, accepted: library.isLicenseAccepted(card),
                        plans: card.stacks.map { RemotePlan(installer.writerPlan(w.family, $0)) })
        } + o.restorers.compactMap { part in
            Restorer.all.first { $0.id == part.id }.map { r in
                Tool(tool: .restorer(r.id), stack: part.stack, bytes: part.bytes, accepted: library.isLicenseAccepted(r),
                     plans: r.stacks.map { RemotePlan(installer.plan(r, $0)) })
            }
        }
        imported = o.imported.map { Imported(id: $0.card.id, name: $0.card.name, family: $0.card.family, bytes: $0.bytes, beside: $0.beside) }
        weights = o.weights
        self.loras = loras.map { LoRA($0.card, bytes: $0.bytes) }
        unreadable = o.unreadableLoRAs.map(Unreadable.init)
        downloads = o.downloads; free = o.free
    }

    package func part(_ card: ModelCard) -> Part? { parts.first { $0.model == card.id } }
    package func tool(_ t: LibraryTool) -> Tool? { tools.first { $0.tool == t } }

    /// What the Models sheet reads, rebuilt from the lender's word. An imported model's file is the lender's: its
    /// card here is its family's under its own name, and its map says only that it is imported (`ModelCard.isImported`).
    package func occupancy() -> Library.Occupancy {
        var occupancy = Library.Occupancy(
            models: parts.compactMap { p in
                ModelCard.withID(p.model).map { card in
                    var part = Library.Occupancy.ModelPart(card: card, installed: p.installed, isReady: p.isReady, stack: p.stack, bytes: p.bytes)
                    part.awaited = p.awaited.compactMap { place in card.allFiles.first { $0.place == place } }
                    return part
                }
            },
            writers: tools.compactMap { t in
                if case .writer(let f) = t.tool { .init(family: f, isInstalled: t.stack != nil, stack: t.stack, bytes: t.bytes) } else { nil }
            },
            imported: imported.map { i in
                .init(card: .imported(id: i.id, name: i.name, family: i.family, map: ""), bytes: i.bytes, beside: i.beside)
            },
            weights: weights,
            downloads: downloads, free: free)
        occupancy.unreadableLoRAs = unreadable.map(\.lora)
        occupancy.restorers = tools.compactMap { t in
            if case .restorer(let id) = t.tool { .init(id: id, stack: t.stack, bytes: t.bytes) } else { nil }
        }
        return occupancy
    }
}

extension EngineError {
    /// **The error as it may leave this Mac**: the file at `path`, and what a reader said of it, without its folders.
    func naming(only path: String) -> EngineError {
        func name(_ p: String) -> String { (p as NSString).lastPathComponent }
        return switch self {
        case .fileMissing(let p): .fileMissing(path: name(p))
        case .fileUnreadable(let p): .fileUnreadable(path: name(p))
        case .corruptMap(let file): .corruptMap(file: file.map(name))
        case .unsupportedLoRA(let file, let reason): .unsupportedLoRA(file: name(file), reason: reason)
        case .importRefused(let file, let detail):
            .importRefused(file: name(file), detail: Library.withoutHome(detail.replacingOccurrences(of: path, with: name(path))))
        default: self
        }
    }
}

/// `Installer.Plan`, as it crosses — and as the Models sheet reads it on either Mac.
package struct RemotePlan: Codable, Equatable, Sendable {
    package var stack: Stack
    /// The bytes the volume still has to take (`Installer.Plan.needed`); 0: the stack is whole.
    package var needed: Int
    /// The bytes still to download (`Installer.Plan.toDownload`): what the sheet announces.
    package var toDownload: Int
    package var fits: Bool
    /// The model's other stacks on disk, what their removal gives back, and whether this one fits only in
    /// their place (`Installer.Plan.fitsReplacing`).
    package var others: [Stack]
    package var releasable: Int
    package var fitsReplacing: Bool

    package init(stack: Stack, needed: Int, toDownload: Int, fits: Bool, others: [Stack], releasable: Int, fitsReplacing: Bool) {
        self.stack = stack; self.needed = needed; self.toDownload = toDownload; self.fits = fits
        self.others = others; self.releasable = releasable; self.fitsReplacing = fitsReplacing
    }

    package init(_ p: Installer.Plan) {
        stack = p.stack; needed = p.needed; toDownload = p.toDownload; fits = p.fits
        others = p.others; releasable = p.releasable; fitsReplacing = p.fitsReplacing
    }

    /// The same installation with `bytes` more to download, on a volume with `free` left.
    package func adding(_ bytes: Int, free: Int?) -> RemotePlan {
        var p = self
        p.needed += bytes; p.toDownload += bytes
        p.fits = free.map { p.needed <= $0 } ?? true
        p.fitsReplacing = !p.fits && releasable > 0 && free.map { p.needed <= $0 + releasable } ?? false
        return p
    }
}

// MARK: - Progress

/// **An installation under way, or another job that holds the library** (a move), structured: the borrowing Mac says
/// it in its own language and sizes.
package struct RemoteLibraryJob: Codable, Equatable, Sendable {
    /// What was asked, by identifiers — never a sentence.
    package enum Task: Codable, Equatable, Sendable {
        /// A published model, by its id.
        case installing(String)
        case installingTool(LibraryTool)
        /// A published model's turbo LoRA alone, by the model's id.
        case downloadingTurbo(String)
        /// Files brought into the library, from its own disk or from a borrowing Mac (`Upload.swift`).
        case importing
        /// A move of the library and the rest.
        case other
    }
    package enum Phase: Codable, Equatable, Sendable {
        case starting
        /// A file coming, among `count`; `received` of `total`: the bytes of the whole installation (`Installer.Progress`).
        case downloading(file: String, index: Int, count: Int, received: Int, total: Int)
    }
    package var task: Task
    package var phase: Phase

    package init(task: Task, progress: Installer.Progress?) {
        self.task = task
        phase = progress.map {
            .downloading(file: ($0.file as NSString).lastPathComponent, index: $0.index, count: $0.count,
                         received: $0.received, total: $0.total)
        } ?? .starting
    }
}

// MARK: - The gestures

/// A published model, by its id, installed from its publisher in a stack. `digest`: the license text the borrower's sheet showed
/// (`LicenseDigest.of(card, places:)`); the lender accepts only its own. `replacing`: the model's other stacks go
/// first when the lender's disk takes this one only in their place — the lender's user is asked.
package struct RemoteInstall: Codable, Equatable, Sendable {
    package var model: String
    package var stack: Stack
    package var replacing: Bool
    /// Its turbo LoRA with it (`TurboLoRA`).
    package var turbo: Bool
    package var digest: Data
    package init(model: String, stack: Stack, replacing: Bool, turbo: Bool = false, digest: Data) {
        self.model = model; self.stack = stack; self.replacing = replacing; self.turbo = turbo; self.digest = digest
    }
}

/// **What a library holds beside its models**: a family's writer installed without its image model, or a restorer, by its id.
package enum LibraryTool: Codable, Equatable, Sendable {
    case writer(Family), restorer(String)

    package var restorer: Restorer? { if case .restorer(let id) = self { Restorer.all.first { $0.id == id } } else { nil } }
    package var name: String {
        switch self {
        case .writer(let f): f.traits.writerAlone?.name ?? f.name
        case .restorer(let id): restorer?.name ?? id
        }
    }
    package var stacks: [Stack] {
        switch self {
        case .writer(let f): f.traits.writerAlone == nil ? [] : ModelCard.of(f).stacks
        case .restorer: restorer?.stacks ?? []
        }
    }
    /// The license its panel shows in `stack` (`LicenseDigest`).
    package func digest(_ stack: Stack) -> Data {
        switch self {
        case .writer(let f): LicenseDigest.of(ModelCard.of(f), places: ModelCard.of(f).places(stack))
        case .restorer: restorer.map(LicenseDigest.of) ?? Data()
        }
    }
}

/// What a client asks of the library (borrower → lender).
package enum RemoteLibraryRequest: Codable, Equatable, Sendable {
    case install(RemoteInstall)
    /// The turbo LoRA of a published model, by its id. `digest`: of the license just shown and accepted (`LicenseDigest`);
    /// none where the lender's library says it accepted already.
    case installTurbo(String, digest: Data?)
    case installTool(LibraryTool, Stack, digest: Data)
    /// Stops the installation under way: what was downloaded is kept.
    case cancel
    /// Renders the published model of this id with these files, each on the lender's disk; the components not named keep theirs.
    case use(String, [Component: String])
    /// A stack of a published model, by its id, or the whole model (`nil`).
    case uninstall(String, Stack?)
    case uninstallTool(LibraryTool)
    /// An imported model, by its id (`RemoteLibrary.Imported.id`).
    case removeModel(String)
    /// An imported text encoder or VAE, by its id (`ImportedWeights.id`).
    case removeWeights(String)
    /// A LoRA, by its path on the lender (`RemoteLibrary.LoRA.path`).
    case removeLoRA(String)
    /// The interrupted downloads, thrown away.
    case discard

    /// Deletes files on the lender: it asks its user before (`MirrorLibraryHost`), whatever the borrower's own
    /// confirmation. A plain installation stays free. `downloadsLeft`: emptying nothing deletes nothing.
    package func deletes(downloadsLeft: Int) -> Bool {
        switch self {
        case .uninstall, .uninstallTool, .removeModel, .removeWeights, .removeLoRA: true
        case .install(let i): i.replacing
        case .discard: downloadsLeft > 0
        case .cancel, .use, .installTurbo, .installTool: false
        }
    }

    /// **What a removal names, among what the lender holds**: an imported model by its id, a LoRA by a path the
    /// lender listed itself — compared as written, so a path of the borrower's making (outside the LoRA folders, or
    /// led out of them by `..`) names nothing and deletes nothing.
    package static func importedModel(_ id: String, among cards: [ModelCard]) -> ModelCard? {
        cards.first { $0.id == id && $0.isImported }
    }

    package static func lora(_ path: String, among cards: [LoRACard]) -> LoRACard? {
        cards.first { $0.path == path }
    }
}

/// What the lender says of its library (lender → borrower).
package enum RemoteLibraryNews: Codable, Equatable, Sendable {
    case library(RemoteLibrary)
    case job(RemoteLibraryJob?)
    /// To the client alone: its removal waits for a click on this Mac (`true`), or no longer does.
    case confirming(Bool)
}
