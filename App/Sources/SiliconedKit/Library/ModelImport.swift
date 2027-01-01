import Foundation
import SiliCore
import os

// **Importing what a user brings**: a `.safetensors` or a `.gguf`, a LoRA, a model, a text encoder or a VAE, as its author published it. Nothing is
// converted: the file is recognized, copied as it is into the library, and the render reads it there.
//
//     a LoRA    the family whose graph applies every module it adapts (`LoRAFile.family`) — `store/loras/<family>/`
//     a model   a DiT alone, without encoder or VAE: the family whose graph finds every tensor it reads in the file,
//               at its shape, at the file's root or under a checkpoint's prefix (`MapWeights(dit:)`) —
//               `store/importes/<family>/`. It renders with the family's installed text encoder and VAE, in the
//               arithmetic its file gives: int8 (ComfyUI's codes, or small types and fp8 at one scale a matrix quantized as they are read,
//               `SafeTensors.requantized`), else bf16: a weight stored in fp32, fp16, or fp8 beside layers in floats, is loaded in bf16
//     an encoder, a VAE   the families whose graphs find in it every tensor they read (`ComponentImport.swift`) —
//               `store/importes/<family>/text/`, `…/vae/`
//
//     a published file the user brings (`ModelManifest.Weights.brought`)   recognized by its size and sha256, laid
//               at the catalogue's place (`BroughtImport.swift`): it is that model's, not a model of its own
//
// **Recognized by its tensors, never by its name or its metadata**: a fine-tune keeps its architecture's names and
// shapes, and a file is its family's when that family's graph can be built over it — the same graph that renders.
//
// **One file, copied**: never a shards' index (`….index.json`) — the app, `silicontrol` and the Hub's
// link take one file, and a shard alone lacks its family's tensors.
//
// **An import downloads nothing**: a model whose family is not installed is refused (`importNeedsFamily`), and the
// app offers the installation first — a brought file needs none, being one of what is installed.

/// A published file told by its bytes: where it was read (for whoever maintains the table), its size, its sha256.
package struct BaseCheckpoint: Sendable {
    package let source: String
    package let bytes: Int
    package let sha256: String
    package init(_ source: String, _ bytes: Int, _ sha256: String) { self.source = source; self.bytes = bytes; self.sha256 = sha256 }
}

package enum ModelImport {
    package enum Kind: String, Sendable {
        case lora, model
        /// A text encoder, a VAE.
        case text, vae
        /// A file of a published model that the user brings, whichever its component.
        case published
    }

    package struct Outcome: Sendable {
        package let kind: Kind
        package let family: Family
        /// Every family that reads it: `family` alone, but for a text encoder or a VAE several read.
        package let families: [Family]
        /// The name shown: the file's, without its extension.
        package let name: String
        /// Where the library keeps the file.
        package let path: String
        /// A model's identifier (`<family>/<name>`, or the published model's whose DiT this is); `nil` for the others.
        package let identifier: String?
        /// What a model's file holds that no render reads (`ModelImport.beside`).
        package var beside: [Component] = []
        /// The families that render with this text encoder by another's vision tower (`Library.tower`).
        package var borrowing: [Family] = []

        /// The component a text encoder or a VAE is, and its place in `store/`: what « Use » chooses.
        package var weights: (component: Component, place: String)? {
            guard let c: Component = [.text: .text, .vae: .vae][kind] else { return nil }
            return (c, "importes/\(family.rawValue)/\(c.rawValue)/\((path as NSString).lastPathComponent)")
        }
    }

    /// **The tensors of `family` the file lacks**, by the names its graph reads: absent, or of another shape — a vector
    /// the same as a tensor of its values (Krea 2's tables `mod.lin`, `[6 · d]` in the file, `[6, d]` in the module).
    /// `folded`: and a kernel of five axes as a GGUF folds it into ggml's four, two that follow each other in one, the same
    /// bytes. A text encoder's alone: a VAE's causal kernel is read at a slice of its third axis (`Recipe.floatLast`).
    static func lacking(_ family: [String: [Int]], folded: Bool = false, shape: (String) -> [Int]?) -> [String] {
        family.filter { name, want in
            guard let have = shape(name) else { return true }
            if folded, want.count == 5, have.count == 4, (0..<4).contains(where: { want[..<$0] + [want[$0] * want[$0 + 1]] + want[($0 + 2)...] == have[...] }) { return false }
            return have != want && !((have.count == 1 || want.count == 1) && have.reduce(1, *) == want.reduce(1, *))
        }.keys.sorted()
    }

    /// What a family reads in the file of a component: each tensor by its published name with its shape there, and the other
    /// name a file may give it, or the parts it may keep it in.
    private struct Read { let tensors: [String: [Int]], others: [String: [String]], parts: [String: [String]] }

    /// The tensors a family reads in the file of a component (`FamilyTraits.tensors`), read once a process: a classification reads every family's,
    /// and an import classifies twice (`recognize`, then `importFile`). Its graphs are the app's own: one that does not
    /// read is a broken build, not a file to refuse.
    package static func tensors(of family: Family, _ component: Component = .dit) -> [String: [Int]] {
        read(family, component).tensors
    }

    private static func read(_ family: Family, _ component: Component) -> Read {
        known.withLock { known in
            let key = "\(family.rawValue) \(component.rawValue)"
            if let t = known[key] { return t }
            let t: Read
            do { t = Read(tensors: try family.traits.tensors(component), others: try family.traits.otherNames(component),
                              parts: try family.traits.partNames(component)) } catch { fatalError("\(key)'s tensors: \(error)") }
            known[key] = t
            return t
        }
    }
    private static let known = OSAllocatedUnfairLock<[String: Read]>(initialState: [:])

    /// `lacking`, of what `family` reads in the file of `component`, each tensor under either of its names, or
    /// in its parts, their rows together (`SafeTensors(_:joining:)`).
    static func lacking(_ family: Family, _ component: Component, shape: (String) -> [Int]?) -> [String] {
        let read = read(family, component)
        func joined(_ parts: [String]) -> [Int]? {
            let shapes = parts.compactMap(shape)
            guard shapes.count == parts.count, let first = shapes.first, !first.isEmpty, shapes.allSatisfy({ $0.count == first.count && $0.dropFirst() == first.dropFirst() }) else { return nil }
            return [shapes.reduce(0) { $0 + $1[0] }] + first.dropFirst()
        }
        return lacking(read.tensors, folded: component == .text) { name in shape(name) ?? read.others[name]?.lazy.compactMap(shape).first ?? read.parts[name].flatMap(joined) }
    }

    /// **The family whose DiT the tensors are**: the one whose graph lacks none. `nil` when none does, or — never
    /// seen — when several do.
    static func family(shape: (String) -> [Int]?) -> Family? {
        let fitting = families(.dit, tower: false, shape: shape)
        return fitting.count == 1 ? fitting[0] : nil
    }

    /// **The family whose VAE the file is under names the app does not read** (`ModelManifest.VAE.unreadNames`): every
    /// tensor the manifest tells it by, at its shape.
    static func unreadVAE(shape: (String) -> [Int]?) -> Family? {
        Family.allCases.first { family in
            guard let told = family.traits.manifest.vae?.unreadNames, !told.isEmpty else { return false }
            return told.allSatisfy { shape($0.key) == $0.value }
        }
    }

    /// **What a model's file holds beside its DiT**: a text encoder, a VAE, under the names an all-in-one checkpoint keeps them
    /// by (ComfyUI's, and those before it). No render reads them — the model takes its family's installed ones —, and an author
    /// may have changed theirs: the user is told. Read once a file (`ReadOnce`).
    package static func beside(_ path: String) -> [Component] {
        besides.value(path) {
            guard let keys = try? MapWeights(dit: path).keys else { return [] }
            return besidePrefixes.filter { p in keys.contains { key in p.under.contains(where: key.hasPrefix) } }.map(\.component)
        }
    }
    static let besidePrefixes: [(component: Component, under: [String])] = [
        (.text, ["text_encoders.", "cond_stage_model.", "conditioner."]), (.vae, ["vae.", "first_stage_model."]),
    ]
    private static let besides = ReadOnce<[Component]>()

    /// **Refuses a publisher's undistilled model** (`FamilyTraits.baseCheckpoints`): `importBaseModel` when `file` is
    /// one of them, byte for byte. The size first; the hash — seconds on a large file — only when a size agrees.
    static func refuseBase(_ file: String, _ family: Family, hash: (String) async throws -> String = Hashes.shared.sha256) async throws {
        guard let bytes = Library.fileSize(file) else { return }
        let sized = family.traits.baseCheckpoints.filter { $0.bytes == bytes }
        guard !sized.isEmpty else { return }
        let digest = try await hash(file)
        if sized.contains(where: { $0.sha256 == digest }) {
            throw EngineError.importBaseModel(file: (file as NSString).lastPathComponent, model: ModelCard.of(family).id)
        }
    }

    /// **One hash per file, not two**: the app asks `recognize` before `importFile`, on the same file, and a
    /// fine-tune saved at its base's size would be hashed twice. Kept while the file keeps its size, its
    /// modification date and its inode.
    final class Hashes: @unchecked Sendable {
        static let shared = Hashes()
        private let lock = NSLock()
        private var known: [String: String] = [:]

        func sha256(_ path: String) async throws -> String {
            let key = "\(path)|\(ReadOnce<String>.stamp(path))"
            if let sha = lock.withLock({ known[key] }) { return sha }
            let sha = try await Downloader.sha256(path)
            lock.withLock {
                if known.count >= 16 { known.removeAll() }
                known[key] = sha
            }
            return sha
        }
    }

    /// The detail of a file refused because it ends before its data: the app says it in a sentence of its own (`Problem`).
    package static let incomplete = "the file ends before its last tensor"

    /// **What the file is, read no further than its header**: a model of a family, a LoRA of one, a text encoder or a VAE
    /// (the first family that reads it). Refused by
    /// name otherwise (`importRefused`, the closest family's missing tensors said; a LoRA's own refusals).
    /// `sha256`: the file's digest when its publisher already said it (`HubImport.examine`, on a file whose data is
    /// not there to hash).
    /// `chosen`: the family a LoRA several could be of is taken as (`LoRAFile.family(chosen:)`).
    /// `among`: the files users bring (`brought`).
    package static func recognize(_ file: String, sha256: String? = nil, chosen: Family? = nil,
                                  among: [BroughtFile] = brought) async throws(EngineError) -> (Kind, Family) {
        try await EngineError.boundary {
            let name = (file as NSString).lastPathComponent
            guard FileManager.default.fileExists(atPath: file) else { throw EngineError.fileMissing(path: file) }
            // One file, the one copied: a shards' index would be read through its shards, then copied alone.
            guard WeightsFile.isWeights(name) else {
                throw EngineError.importRefused(file: name, detail: "an import takes one .safetensors or .gguf file, not a model published in shards")
            }
            // By its bytes alone, before anything of it is read.
            if let found = try await broughtFile(file, among: among, sha256: sha256) { return (.published, found.card.family) }
            let map: MapWeights
            do { map = try MapWeights(dit: file) } catch {
                throw EngineError.importRefused(file: name, detail: SafeTensors.isCutShort(file) ? incomplete : "\(error)")
            }
            if let family = family(shape: map.shape) {
                let hash: (String) async throws -> String = sha256.map { said in { _ in said } } ?? Hashes.shared.sha256
                try await refuseBase(file, family, hash: hash)
                return (.model, family)
            }
            if let family = families(.text, of: map).first { return (.text, family) }
            if let family = families(.vae, of: map).first { return (.vae, family) }
            if let family = unreadVAE(shape: map.ownShape) {
                throw EngineError.importUnreadNames(file: name, model: ModelCard.of(family).id)
            }
            if map.keys.contains(where: LoRAFile.adapts) {
                let lora = try LoRAFile(file)
                if let family = lora.family(chosen: chosen) { return (.lora, family) }
                throw lora.refused()
            }
            var closest: (whose: String, lacking: [String], of: Int)?
            for c in [Component.dit, .text, .vae] {
                for f in Family.allCases {
                    let tensors = tensors(of: f, c)
                    guard !tensors.isEmpty else { continue }
                    let lacks = lacking(f, c, shape: c == .dit ? map.shape : map.ownShape)
                    guard closest.map({ lacks.count * $0.of < $0.lacking.count * tensors.count }) ?? true else { continue }
                    closest = (f.rawValue + ["'s", "'s text encoder's", "'s VAE's"][c == .dit ? 0 : c == .text ? 1 : 2], lacks, tensors.count)
                }
            }
            // A file that shares tensors with a family is said how far from it it is; one that shares none, nothing more.
            let detail = closest.flatMap { c -> String? in
                guard c.lacking.count < c.of else { return nil }
                // Every tensor, and still not the family's: a text encoder told apart by its vision tower (`families`).
                guard !c.lacking.isEmpty else { return "it has every tensor of \(c.whose) \(c.of), but not the vision tower that tells it from another" }
                return "neither a LoRA nor a model: \(c.lacking.count) of \(c.whose) \(c.of) tensors are not in it, e.g. " + c.lacking.prefix(2).joined(separator: ", ")
            }
            throw EngineError.importRefused(file: name, detail: detail ?? "neither a LoRA nor a model of a family this app renders")
        }
    }

    /// **Imports a file**: recognized, then copied as it is into its family's folder. Another file of the same
    /// name is kept beside it (`place`). A model whose family is not installed is refused before a byte is copied. `cancellation`
    /// raised (« Stop »), the copy — a model's or a LoRA's — stops where it is and throws `cancelled`: the library is
    /// as it was before (`copyIn`).
    package static func importFile(_ file: String, in b: Library, chosen: Family? = nil, among: [BroughtFile] = brought,
                                   cancellation: Cancellation? = nil) async throws(EngineError) -> Outcome {
        try cancellation.check()
        let (kind, family) = try await recognize(file, chosen: chosen, among: among)
        try cancellation.check()
        let name = (file as NSString).lastPathComponent, stem = (name as NSString).deletingPathExtension
        if kind == .published {
            return try await EngineError.boundary {
                guard let found = try await broughtFile(file, among: among) else { throw EngineError.fileMissing(path: file) }
                return try lay(found, from: file, in: b, cancellation: cancellation)
            }
        }
        if kind == .lora {
            let card = try b.importLoRA(file, chosen: chosen, cancellation: cancellation)
            return Outcome(kind: .lora, family: family, families: [family], name: card.name, path: card.path, identifier: nil)
        }
        if let component: Component = [.text: .text, .vae: .vae][kind] {
            let readers = component == .text ? try b.admitEncoder(file) : families(component, at: file)
            return try EngineError.boundary {
                let folder = b.importedFolder(family, component), target = place(stem, of: file, in: folder)
                try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
                // An import changes no render: what each family reads stays read, by name, before the newcomer is beside it.
                for f in readers { try b.holdChoice(ModelCard.of(f), component) }
                if !target.held { try copyIn(file, to: target.path, cancellation: cancellation) }
                return Outcome(kind: kind, family: family, families: readers, name: target.stem,
                               path: target.path, identifier: nil, borrowing: component == .text ? b.borrowing(target.path, readers) : [])
            }
        }
        guard b.isReady(family) else {
            // All that is missing is the publisher's own file, and this is not it: a download gone wrong, most often.
            if let card = family.models.first(where: b.awaitsOnlyBrought), let page = b.awaited(card).first?.downloadPage {
                throw EngineError.importRefused(file: name, detail: "it is not byte for byte one of the files \(card.name) takes from its publisher: download it again from \(page.absoluteString)")
            }
            throw EngineError.importNeedsFamily(file: name, model: ModelCard.of(family).id)
        }
        return try EngineError.boundary {
            let folder = b.importedFolder(family), target = place(stem, of: file, in: folder)
            try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
            if !target.held { try copyIn(file, to: target.path, cancellation: cancellation) }
            return Outcome(kind: .model, family: family, families: [family], name: target.stem, path: target.path,
                           identifier: "\(family.rawValue)/\(target.stem)", beside: beside(target.path))
        }
    }

    /// **A file copied into the library whole, or not at all**: the file itself, not a link to it (what the library
    /// holds must outlive where it came from), copied beside `target` under a `.partiel` name, then renamed over it.
    /// A copy cut short — the app killed, the disk full — leaves the file `target` was, never a truncated one listed
    /// as a model or a LoRA; what it leaves is a `.partiel`, which `Installer.clean` throws away. Nothing is done when
    /// `file` already is `target`.
    ///
    /// **Stopped** (`cancellation` raised), the copy quits between two of its blocks — `copyfile`'s progress callback —, its
    /// `.partiel` is removed, and it throws `EngineError.cancelled`: `target` stays what it was, and `file`, the user's, is
    /// only ever read. `COPYFILE_CLONE` makes the copy a clone on the same APFS volume (instant, no space taken), as
    /// `FileManager.copyItem` did; a clone never calls back, so the token is checked once more before the rename.
    ///
    /// **A file locked in the Finder** gives its lock to its copy, which could then neither take its name nor be removed: the
    /// copy's is taken off, the user's file keeps its own.
    static func copyIn(_ file: String, to target: String, cancellation: Cancellation? = nil) throws {
        let fm = FileManager.default
        let source = URL(fileURLWithPath: file).resolvingSymlinksInPath().path
        guard source != URL(fileURLWithPath: target).resolvingSymlinksInPath().path else { return }
        let partial = Downloader.partial(target)
        func unlock() {
            var info = stat()
            let locks = UInt32(UF_IMMUTABLE | UF_APPEND)
            if lstat(partial, &info) == 0, info.st_flags & locks != 0 { lchflags(partial, info.st_flags & ~locks) }
        }
        unlock()
        try? fm.removeItem(atPath: partial)
        func fail(_ code: Int32) -> Error {
            unlock()
            try? fm.removeItem(atPath: partial)
            return code == ECANCELED ? EngineError.cancelled : NSError(domain: NSPOSIXErrorDomain, code: Int(code), userInfo: [NSFilePathErrorKey: target])
        }
        try cancellation.check()
        let state = copyfile_state_alloc()
        defer { copyfile_state_free(state) }
        if let cancellation {
            let callback: copyfile_callback_t = { what, stage, _, _, _, context in
                guard what == COPYFILE_COPY_DATA, stage == COPYFILE_PROGRESS, let context else { return COPYFILE_CONTINUE }
                return Unmanaged<Cancellation>.fromOpaque(context).takeUnretainedValue().isCancelled ? COPYFILE_QUIT : COPYFILE_CONTINUE
            }
            copyfile_state_set(state, UInt32(COPYFILE_STATE_STATUS_CB), unsafeBitCast(callback, to: UnsafeRawPointer.self))
            copyfile_state_set(state, UInt32(COPYFILE_STATE_STATUS_CTX), Unmanaged.passUnretained(cancellation).toOpaque())
        }
        // The token lives through the call (`withExtendedLifetime`): the callback reads it unretained.
        let copied = withExtendedLifetime(cancellation) { copyfile(source, partial, state, copyfile_flags_t(COPYFILE_CLONE)) }
        guard copied == 0 else { throw fail(errno) }
        guard cancellation?.isCancelled != true else { throw fail(ECANCELED) }
        unlock()
        guard rename(partial, target) == 0 else { throw fail(errno) }
    }

    /// **Removes an imported model**: its file. The family's own files stay.
    package static func remove(_ card: ModelCard, in b: Library) throws(EngineError) {
        guard let map = card.map else { throw EngineError.notAnImportedModel(model: card.id) }
        try EngineError.boundary { try FileManager.default.removeItem(atPath: b.map(map)) }
    }
}

extension LoRAFile {
    /// The file refused, no family being its own (`family`): several fit and it names none of theirs, or none fits.
    func refused() -> EngineError {
        let file = (path as NSString).lastPathComponent
        return fitting.isEmpty ? .importRefused(file: file, detail: refusal()) : .unsupportedLoRA(file: file, reason: .unknownBase)
    }

    /// Why no family applies the file: the closest one's modules it does not reach — a family reaching none of them is
    /// not close (all missing all, the first one would be named: issue 17, a LoRA of one family refused as another's).
    func refusal() -> String {
        let closest = Family.allCases.map { ($0, unapplied(by: LoRAStack.modules(of: $0))) }.min { $0.1.count < $1.1.count }
        guard let closest, closest.1.count < modules.count else {
            return "none of its \(modules.count) modules is one a family adapts, e.g. \(modules.keys.sorted().prefix(2).joined(separator: ", "))"
        }
        return "\(closest.1.count) of its \(modules.count) modules are not \(closest.0.rawValue)'s, e.g. \(closest.1.prefix(2).joined(separator: ", "))"
    }
}

extension Library {
    /// Where the library keeps a family's imported models: `store/importes/<family>/`, each the file its author wrote.
    package func importedFolder(_ family: Family) -> String { map("importes/\(family.rawValue)") }

    /// **The imported models**, by family then by name: each a card of its family's first model — its license, its steps, its
    /// formats — under its file's name (`ModelCard.imported`). Read from the folder's names alone; a file that no longer reads is said when
    /// the model is built (`ModelCard.missing(in:)`).
    package func importedCards() -> [ModelCard] {
        Family.allCases.flatMap { family -> [ModelCard] in
            let names = (try? FileManager.default.contentsOfDirectory(atPath: importedFolder(family))) ?? []
            return names.filter(WeightsFile.isWeights).sorted().map { file in
                let stem = (file as NSString).deletingPathExtension
                return .imported(id: "\(family.rawValue)/\(stem)", name: stem.replacingOccurrences(of: "_", with: " "), family: family,
                                 map: "importes/\(family.rawValue)/\(file)")
            }
        }
    }

    /// The card of an identifier: a published model's, or an imported one's.
    package func card(_ id: String) -> ModelCard? { cards().first { $0.id == id } }
}
