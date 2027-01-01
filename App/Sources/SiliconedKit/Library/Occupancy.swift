import Foundation

// **What the library occupies, and what a model weighs before it is there.** An app that downloads tens of GB says
// where they are and how many, stack by stack; everything that goes can be downloaded again (`Installer`).

extension Library {
    /// **What the library occupies**, in bytes — sizes read from the disk, never a weight.
    package struct Occupancy: Sendable, Equatable {
        /// A published model: its stacks whole on disk, and what all its files there weigh.
        package struct ModelPart: Sendable, Identifiable, Equatable {
            package var id: String { card.id }
            package let card: ModelCard
            /// The stacks whole on disk (`Installer.installed`).
            package let installed: [Stack]
            /// A render has every file it reads (`Library.isReady`).
            package let isReady: Bool
            /// The stack a render reads (`Library.stack(of:)`); `nil` where it reads a mix, or is not ready.
            package let stack: Stack?
            /// The model's published files on disk, whatever their formats, each counted once; a file another model also reads is counted in both parts once both are ready (`Occupancy.shared`), else in the ready one's.
            package let bytes: Int
            /// Something of the model is on disk.
            package var present: Bool { bytes > 0 }
            /// The files the user has still to bring, all else being there (`Library.awaitsOnlyBrought`).
            package var awaited: [PublishedFile] = []

            package init(card: ModelCard, installed: [Stack], isReady: Bool, stack: Stack?, bytes: Int) {
                self.card = card; self.installed = installed; self.isReady = isReady; self.stack = stack; self.bytes = bytes
            }
        }

        package let models: [ModelPart]
        /// **A writer installed alone** (`Installer.writer`): whether it is, the stack its text encoder is of, and the bytes of its files
        /// no render of its family reads — counted here, not in its models' parts.
        package struct WriterPart: Sendable, Identifiable, Equatable {
            package var id: Family { family }
            package let family: Family
            package let isInstalled: Bool
            package let stack: Stack?
            package let bytes: Int
            package init(family: Family, isInstalled: Bool, stack: Stack?, bytes: Int) {
                (self.family, self.isInstalled, self.stack, self.bytes) = (family, isInstalled, stack, bytes)
            }
        }
        package let writers: [WriterPart]
        /// **A restorer** (`Restorer`): the stack it enlarges with, `nil` where it is not installed, and the bytes of its files nothing else reads.
        package struct RestorerPart: Sendable, Identifiable, Equatable {
            package let id: String
            package let stack: Stack?
            package let bytes: Int
        }
        package var restorers: [RestorerPart] = []
        /// The models the user imported, each with its file's bytes.
        package struct ImportedPart: Sendable, Identifiable, Equatable {
            package var id: String { card.id }
            package let card: ModelCard
            package let bytes: Int
            /// What its file holds that no render reads (`ModelImport.beside`).
            package let beside: [Component]
        }
        package let imported: [ImportedPart]
        /// The text encoders and the VAEs the user imported.
        package let weights: [ImportedWeights]
        /// The LoRAs of the library that no longer read.
        package var unreadableLoRAs: [UnreadableLoRA] = []
        /// What interrupted downloads left under `store/` (`.partiel`): resumed by the next installation, or given
        /// back by `emptyDownloads()`.
        package let downloads: Int
        /// The models those downloads are of (`Library.interruptedModels`).
        package var downloading: [String] = []
        /// What an earlier version of the app left under `store/` and this one never reads (`Library.legacyFiles`).
        package let legacy: Int
        /// The free space on the library's volume, if the system reports it.
        package let free: Int?
        /// **The bytes the models' parts count more than once**: a file two models read is in both parts, and on
        /// disk once (`Installer.placesRead`).
        package let shared: Int

        package init(models: [ModelPart], writers: [WriterPart] = [], imported: [ImportedPart] = [], weights: [ImportedWeights] = [], downloads: Int,
                     legacy: Int = 0, free: Int?, shared: Int = 0) {
            self.models = models; self.writers = writers; self.imported = imported; self.downloads = downloads; self.legacy = legacy
            self.free = free; self.shared = shared; self.weights = weights
        }

        package var total: Int {
            models.reduce(0) { $0 + $1.bytes } + writers.reduce(0) { $0 + $1.bytes } + restorers.reduce(0) { $0 + $1.bytes } - shared + imported.reduce(0) { $0 + $1.bytes }
                + weights.reduce(0) { $0 + $1.bytes } + downloads + legacy
        }
    }

    /// **The whole library**: a walk of `store/` (the downloads left, what 0.21 left), as long as its disk takes — the app
    /// reads it off the main thread. What a decision needs at once is read apart: `part(_:)`, `downloadsLeft()`.
    package func occupancy() -> Occupancy {
        let imported = importedCards().map { Occupancy.ImportedPart(card: $0, bytes: $0.map.flatMap { Self.fileSize(map($0)) } ?? 0,
                                                                          beside: $0.map.map { ModelImport.beside(map($0)) } ?? []) }
        var occupancy = Occupancy(models: ModelCard.allCards.map(part), writers: Family.writers.map(writerPart), imported: imported,
                                  weights: importedWeights(),
                                  downloads: downloadsLeft(),
                                  legacy: legacyFiles().reduce(0) { $0 + $1.bytes }, free: freeSpace(), shared: sharedBytes())
        occupancy.restorers = Restorer.all.map(part)
        occupancy.downloading = interruptedModels()
        occupancy.unreadableLoRAs = unreadableLoRAs()
        return occupancy
    }

    /// The published places `m`'s part counts: its files, but those its writer installed alone holds by itself, which are the
    /// writer's (`writerPart`), and, while it is not ready, those of a model that is and of any writer installed alone — an
    /// encoder another brought is no installation of this one begun.
    private func counted(_ m: ModelCard) -> Set<String> {
        let places = Set(m.allFiles.map(\.place)).subtracting(Installer(library: self).writerOwn(m.family).map(\.place))
        guard !isReady(m) else { return places }
        return places.subtracting(ModelCard.allCards.filter { $0 != m && isReady($0) }.flatMap(\.allFiles).map(\.place))
            .subtracting(writersOwn).subtracting(restorersOwn)
    }

    /// What each writer installed alone holds by itself (`writerPart`).
    private var writersOwn: [String] { Family.writers.flatMap { Installer(library: self).writerOwn($0).map(\.place) } }

    /// What each restorer holds by itself.
    private var restorersOwn: [String] { Restorer.all.flatMap { Installer(library: self).own($0).map(\.place) } }

    package func part(_ r: Restorer) -> Occupancy.RestorerPart {
        let installer = Installer(library: self)
        return .init(id: r.id, stack: installer.installed(r), bytes: installer.own(r).reduce(0) { $0 + (Self.fileSize(map($1.place)) ?? 0) })
    }

    /// What the parts, models' and writers', count more than once: each place several parts count, on disk, once per part past the first.
    func sharedBytes() -> Int {
        Dictionary((ModelCard.allCards.flatMap(counted) + writersOwn).map { ($0, 1) }, uniquingKeysWith: +).reduce(0) { sum, entry in
            entry.value == 1 ? sum : sum + (entry.value - 1) * (Self.fileSize(map(entry.key)) ?? 0)
        }
    }

    /// A model's part: the files it counts (`counted`), one look at each — no walk.
    package func part(_ m: ModelCard) -> Occupancy.ModelPart {
        let ready = isReady(m)
        var part = Occupancy.ModelPart(card: m, installed: Installer(library: self).installed(m), isReady: ready, stack: ready ? stack(of: m) : nil,
                                       bytes: counted(m).reduce(0) { $0 + (Self.fileSize(map($1)) ?? 0) })
        if !ready, awaitsOnlyBrought(m) { part.awaited = awaited(m) }
        return part
    }

    /// The family's writer installed alone: its text encoder's stack, and its files no render of the family reads.
    package func writerPart(_ f: Family) -> Occupancy.WriterPart {
        let installer = Installer(library: self)
        let encoder = installer.writer(f)
        return .init(family: f, isInstalled: encoder != nil, stack: encoder.flatMap { e in ModelCard.of(f).stacks.first { ModelCard.of(f).places($0)[.text] == e } },
                     bytes: installer.writerOwn(f).reduce(0) { $0 + (Self.fileSize(map($1.place)) ?? 0) })
    }

    /// What interrupted downloads left (`interrupted`): a walk of `store/`.
    package func downloadsLeft() -> Int { interrupted().reduce(0) { $0 + Self.reclaimable($1) } }

    /// **The models the interrupted downloads are of**, by name, where the file's place says it: a file several models read, or one
    /// from the Hub, names none.
    func interruptedModels() -> [String] {
        let left = Set(interrupted())
        return ModelCard.allCards.filter { m in
            m.allFiles.contains { f in
                left.contains(Downloader.partial(map(f.place)))
                    && !ModelCard.allCards.contains { $0 != m && $0.allFiles.contains { $0.place == f.place } }
            }
        }.map(\.name)
    }

    /// The files interrupted downloads left: a `.partiel` under `store/`, and what a download from the Hub wrote in its folder
    /// (`UploadStore.hub`) — whole, the app was quit before its import.
    func interrupted() -> [String] {
        let waiting = UploadStore.directory(in: self).path + "/" + UploadStore.hub
        return Self.regularFiles(under: root.appendingPathComponent("store").path).map(\.path).filter { $0.hasSuffix(".partiel") }
            + Self.regularFiles(under: UploadStore.directory(in: self).path).map(\.path).filter { $0.hasPrefix(waiting) }
    }

    /// **What lies under `store/` that this app never reads**: what version 0.21 forged — its `.silicon` maps (models,
    /// encoders, LoRAs), its forged adapters (`….adaptateur.safetensors`) —, and under a family's components
    /// (`composants/<family>/`) every file no published file of the family names: the configurations and the chat
    /// processor 0.21 kept there (11 MB on a real 0.21 library), a file a family stopped publishing (MOSS-Image's DMD
    /// LoRA, 1.19 GB, gone from the family); and the files a manifest says retired (`ModelManifest.retired`). The family's own records (`Library.records`) and
    /// what an interrupted download left (`.partiel`, `downloadsLeft`) are not of it. Never a place a published file
    /// takes, nor in a folder linked from elsewhere: this app's files are the publishers', and it migrates nothing. And 0.21's render cache, on this Mac
    /// (`<local>/cache/`: conditionings and K/V), which this one keeps in memory only.
    package func legacyFiles() -> [(path: String, bytes: Int)] {
        let store = root.appendingPathComponent("store").path
        let published = Set(Family.allCases.flatMap(\.allFiles).map { map($0.place) })
        let records = Set(Family.allCases.flatMap { f in Self.records.map { components(f) + "/" + $0 } })
        let folders = Family.allCases.map { components($0) + "/" }
        let retired = Set(Family.allCases.flatMap { $0.traits.manifest.retired ?? [] }.map(map))
        // In a folder linked from elsewhere, what no one here names is another app's: it is not this one's to delete.
        var linked: [String: Bool] = [:]
        func isLinked(_ folder: String) -> Bool {
            guard folder.count > store.count else { return false }
            if let known = linked[folder] { return known }
            let `is` = (try? FileManager.default.destinationOfSymbolicLink(atPath: folder)) != nil || isLinked((folder as NSString).deletingLastPathComponent)
            linked[folder] = `is`
            return `is`
        }
        return Self.regularFiles(under: store).compactMap { file in
            guard !isLinked((file.path as NSString).deletingLastPathComponent) else { return nil }
            let name = (file.path as NSString).lastPathComponent
            let forged = name.hasSuffix(".silicon") || name.hasSuffix(".adaptateur.safetensors")
            let unnamed = folders.contains { file.path.hasPrefix($0) } && !records.contains(file.path) && !name.hasSuffix(".partiel")
                && name != ".DS_Store"
            guard forged || unnamed || retired.contains(file.path), !published.contains(file.path) else { return nil }
            return (file.path, Int(file.info.st_size))
        } + Self.regularFiles(under: local.appendingPathComponent("cache").path).map { ($0.path, Int($0.info.st_size)) }
    }

    /// Deletes `legacyFiles()`, and returns the bytes given back.
    package func releaseLegacy() throws(EngineError) -> Int {
        try EngineError.boundary {
            try legacyFiles().reduce(0) { freed, file in
                try FileManager.default.removeItem(atPath: file.path)
                return freed + file.bytes
            }
        }
    }

    /// Throws away what interrupted downloads left — never one being written (`Installer.clean`).
    package func emptyDownloads() throws(EngineError) { try Installer(library: self).clean() }
}

/// **A file of a LoRA folder that no longer reads**: the card its removal takes, why, and its bytes.
package struct UnreadableLoRA: Sendable, Equatable {
    package let card: LoRACard
    package let reason: EngineError
    package let bytes: Int
}

extension ModelCard {
    /// **What a stack takes on disk once installed**: the bytes of its published files.
    package func installedSize(_ s: Stack) -> Int { files(s).reduce(0) { $0 + $1.bytes } }

    /// **The stack an installation offers first**: the int8 one where one is published — smaller on disk and in
    /// memory, about as fast, and the target is the small Macs.
    package var preselectedStack: Stack { stacks.contains(.int8) ? .int8 : .float }

    /// Why the model is in beta, if it is (`FamilyTraits.beta`).
    package var beta: Beta? { traits.beta }
}
