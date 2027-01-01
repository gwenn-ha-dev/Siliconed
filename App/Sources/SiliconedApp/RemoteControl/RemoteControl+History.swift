// The history's commands: `history`, `save`, `vary`, `enlarge`, and the image a command names by its ordinal.

import AppKit
import Foundation
import Measurement
import Observation
import SiliconedKit
import SilicontrolHelp

extension RemoteControl {
    func history(_ arguments: [String]) throws -> [String: Any] {
        var n = Int.max
        let words = try Self.flags(arguments).allWords
        guard words.count <= 1 else { throw Refusal("usage", "history [N]") }
        if let a = words.first {
            guard let v = Int(a), v >= 1 else { throw Refusal("usage", String(localized: "history [N]: N an integer ≥ 1, not \"\(a)\"")) }
            n = v
        }
        return ["ok": true, "images": app.history.prefix(n).map { json($0) }]
    }

    /// **`save i7 [i8 …] DEST [--format F]`**: « Save… » and « Export… » without the panel. One image to a file takes its format from the
    /// file's extension (.png, .jpg/.jpeg, .heic), as the panel's Format pop-up does; into a folder, each image under its export name, in `--format`
    /// (PNG by default). Only PNG keeps the prompt, the seed and the model.
    /// A video leaves in the format of its render, or in the one `--format` names (hevc, h264, prores) or its extension asks (.mov: ProRes),
    /// made from it (`Movie.File.converted`); to a `.wav` or an `.m4a`, its sound alone.
    func save(_ arguments: [String], cwd: String) async throws -> [String: Any] {
        // A file or a folder whose name begins with `--` goes after a lone `--`.
        let flags = try Self.flags(arguments, valued: ["--format"])
        var kind = ExportFormat.png, codec: Movie.Format?
        if let v = flags.value("--format") {
            if let k = ExportFormat(extension: v) { kind = k } else if let f = Movie.Format(rawValue: v.lowercased()) { codec = f } else {
                throw Refusal("usage", String(localized: "--format expects png, jpeg or heic, or for a video hevc, h264 or prores, not \"\(v)\""))
            }
        }
        let arguments = flags.allWords
        guard arguments.count >= 2, let destination = arguments.last else {
            throw Refusal("usage", "save <i7> [i8 …] <file.png|file.jpg|file.heic|file.mp4|file.mov|file.wav|file.m4a|folder> [--format png|jpeg|heic|hevc|h264|prores]")
        }
        let entries = try arguments.dropLast().map { a -> Entry in
            guard let e = image(a) else {
                throw Refusal("unknown_image", String(localized: "no image \"\(a)\" in the history"), help: "silicontrol history")
            }
            return e
        }
        let target = absolute(destination, cwd)
        let ext = (target as NSString).pathExtension.lowercased()
        var files: [[String: Any]] = []
        var isFolder: ObjCBool = false
        let existingFolder = FileManager.default.fileExists(atPath: target, isDirectory: &isFolder) && isFolder.boolValue
        // **A name with an extension is a file**, unless it is a folder already there: a kind Siliconed does not write is
        // refused, never made into a folder of that name (`x.gif/` holding a PNG).
        if !ext.isEmpty, !existingFolder {
            let movies = ["mp4", "mov", "wav", "m4a"]
            guard ExportFormat(extension: ext) != nil || movies.contains(ext) else {
                throw Refusal("usage", String(localized: "Siliconed doesn’t write .\(ext) files"),
                              help: String(localized: "an image as .png, .jpg or .heic, a video as .mp4 or .mov, its sound as .wav or .m4a, or a folder"))
            }
            guard entries.count == 1 else {
                throw Refusal("usage", String(localized: "several images go to a folder, not to one file"), help: "save i7 i8 <folder>")
            }
            if movies.contains(ext), entries[0].movie == nil {
                throw Refusal("usage", String(localized: "\(entries[0].name) is an image, not a video: save it as .png, .jpg or .heic"))
            }
        }
        if entries.count == 1, !ext.isEmpty, !existingFolder {
            // A named file: written, or replaced — it is « Save as »; the path said is the one written, its extension the codec's.
            let sound = ["wav", "m4a"].contains(ext)
            if sound, entries[0].movie?.sound == nil {
                throw Refusal("no_sound", String(localized: "\(entries[0].name) has no sound"))
            }
            try createFolder((target as NSString).deletingLastPathComponent)
            if sound {
                do { try await app.writeSound(entries[0], to: URL(fileURLWithPath: target)) } catch { throw Refusal("write", Self.said(error)) }
                files.append(["image": entries[0].name, "path": target])
            } else {
                files.append(["image": entries[0].name, "path": try await writeFile(entries[0], target, as: codec ?? Self.codec(of: entries[0], to: ext))])
            }
        } else {
            try createFolder(target)
            for e in entries {
                guard let movie = e.movie, let codec, codec != movie.format else {
                    files.append(["image": e.name, "path": try write(e, in: target, as: kind)])
                    continue
                }
                let path = AppState.freeURL(in: URL(fileURLWithPath: target), base: app.exportName(e), ext: codec.fileExtension).path
                files.append(["image": e.name, "path": try await writeFile(e, path, as: codec)])
            }
        }
        return ["ok": true, "files": files]
    }

    /// The format a video's named file asks for: its own when the extension fits it, else ProRes for a `.mov`, HEVC for an `.mp4`.
    static func codec(of e: Entry, to ext: String) -> Movie.Format {
        guard let own = e.movie?.format, ["mp4", "mov"].contains(ext), own.fileExtension != ext else { return e.movie?.format ?? .hevc }
        return ext == "mov" ? .proRes : .hevc
    }

    // ── vary ──

    /// **`vary i7 subtle|strong [--batch N]`**: variations of a history image, the line left as it is — N
    /// jobs (the line's « N images » by default) with its settings and seed, each turned by a variation
    /// seed drawn at random.
    func vary(_ arguments: [String]) async throws -> [String: Any] {
        let (e, amount, count) = try varyRequest(arguments)
        if let reason = app.libraryBlocker { throw Refusal("library_absent", reason, help: String(localized: "connect the disk, then retry")) }
        if let reason = app.installBlocker { throw Refusal("busy", reason, help: String(localized: "retry once the installation is done (silicontrol models)")) }
        guard app.canVary(e) else {
            throw Refusal("model", String(localized: "\(e.name) has no variations: an enlargement or a crop, or its model is not ready"),
                          help: "silicontrol models")
        }
        guard app.queued + count <= AppState.maxQueueLength else {
            throw Refusal("queue_full", String(localized: "the queue is full (\(AppState.maxQueueLength) jobs)"),
                          help: "silicontrol wait, then retry")
        }
        return ["ok": true, "jobs": try await app.vary(e, amount, count: count).map { json($0) }]
    }

    /// What `vary` is asked: the image, the amount, how many — read the same on this Mac and on a mirror.
    func varyRequest(_ arguments: [String]) throws -> (entry: Entry, amount: Variation.Amount, count: Int) {
        let flags = try Self.flags(arguments, valued: ["--batch"])
        var count = app.batch
        if let v = flags.value("--batch") {
            guard let n = Int(v), AddOrder.batches.contains(n) else {
                throw Refusal("usage", String(localized: "--batch expects an integer from 1 to 8, not \"\(v)\""))
            }
            count = n
        }
        let words = flags.allWords
        guard words.count == 2, let amount = Variation.Amount(rawValue: words[1]) else {
            throw Refusal("usage", "vary <i7> subtle|strong [--batch N]")
        }
        guard let e = image(words[0]) else {
            throw Refusal("unknown_image", String(localized: "no image \"\(words[0])\" in the history"), help: "silicontrol history")
        }
        return (e, amount, count)
    }

    /// `enlarge i7 [--download]`: « Enlarge ×4 », answered once the enlarged image is in the history.
    /// `--detailed`, `--factor`, `--creativity`: by a restorer, a job of the queue (`enlargeDetailed`).
    func enlarge(_ arguments: [String], cwd: String, _ c: Connection) throws {
        if arguments.contains(where: { ["--detailed", "--factor", "--creativity"].contains($0) }) { return finish(c, try enlargeDetailed(arguments, cwd: cwd)) }
        let (e, download) = try enlargeRequest(arguments)
        Task {
            do {
                let result = try await app.enlarged(e, download: download)
                finish(c, ["ok": true, "image": json(result)])
            } catch EnlargeFailure.refused(let sentence) {
                finish(c, Response.failure("refused", sentence))
            } catch EnlargeFailure.downloadRequired {
                finish(c, Response.failure("download_required",
                                           String(localized: "macOS does not have Apple’s enlargement model yet"),
                                           help: "silicontrol enlarge \(e.name) --download"))
            } catch EnlargeFailure.download {
                finish(c, Response.failure("download_failed", String(localized: "The enlargement model could not be downloaded")))
            } catch {
                finish(c, Response.failure("internal", String(localized: "This image could not be enlarged")))
            }
        }
    }

    /// `i7`, or a file: an image brought in, as one of the line is.
    func enlargeDetailed(_ arguments: [String], cwd: String) throws -> [String: Any] {
        let r = Restorer.all[0]
        let flags = try Self.flags(arguments, valued: ["--factor", "--creativity"], switches: ["--detailed"])
        guard flags.allWords.count == 1, let name = flags.allWords.first else {
            throw Refusal("usage", "enlarge <i7|FILE> --detailed [--factor 1|2|4] [--creativity 0-8]")
        }
        func value(_ flag: String, _ among: [Int], _ standard: Int) throws -> Int {
            guard let v = flags.value(flag) else { return standard }
            guard let n = Int(v), among.contains(n) else {
                throw Refusal("usage", String(localized: "\(flag) expects one of \(among.map(String.init).joined(separator: ", ")), not \"\(v)\""))
            }
            return n
        }
        let factor = try value("--factor", AppState.factors(r), 2), strength = try value("--creativity", Array(AppState.creativities(r)), app.creativity)
        let source: DetailedEnlargement.Source
        if let e = image(name) { source = .entry(e) }
        else if name.first == "i", Int(name.dropFirst()) != nil {
            throw Refusal("unknown_image", String(localized: "no image \"\(name)\" in the history"), help: "silicontrol history")
        } else { source = .brought(try fileImage(name, cwd: cwd)) }
        if let refusal = app.detailedRefusal(source) { throw Refusal("refused", refusal) }
        guard app.enlarges(with: r) else {
            throw Refusal("model", String(localized: "\(r.name) is not installed"), help: "silicontrol install \(r.id)")
        }
        return ["ok": true, "job": json(app.enqueue(source, by: r, factor: factor, strength: strength))]
    }

    /// What `enlarge` is asked: the image, and whether macOS may download its model — read the same on this Mac and on a mirror.
    func enlargeRequest(_ arguments: [String]) throws -> (entry: Entry, download: Bool) {
        let flags = try Self.flags(arguments, switches: ["--download"])
        guard flags.allWords.count == 1, let name = flags.allWords.first else { throw Refusal("usage", "enlarge <i7> [--download]") }
        guard let e = image(name) else {
            throw Refusal("unknown_image", String(localized: "no image \"\(name)\" in the history"), help: "silicontrol history")
        }
        return (e, flags.has("--download"))
    }

    // ── Tools ──

    /// `t3` → 3; `3` too.
    static func ordinal(_ text: String, prefix: Character) -> Int? {
        Int(text.first == prefix ? String(text.dropFirst()) : text)
    }

    func image(_ name: String) -> Entry? {
        guard let n = Self.ordinal(name, prefix: "i"), name.first == "i" else { return nil }
        return app.history.first { $0.ordinal == n }
    }

    func createFolder(_ path: String) throws {
        do { try FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true) } catch {
            let detail = error.localizedDescription
            throw Refusal("write", String(localized: "folder cannot be created: \(path) (\(detail))"))
        }
    }

    /// In a folder, under the app's export name (`AppState.exportName`: the model, the LoRAs, the steps
    /// if they are not the model's, the format, the seed). Never over an existing file (`-2`, `-3`…).
    func write(_ e: Entry, in folder: String, as kind: ExportFormat = .png) throws -> String {
        let path = AppState.freeURL(in: URL(fileURLWithPath: folder), base: app.exportName(e), ext: e.movie == nil ? kind.fileExtension : e.fileExtension).path
        return try writeFile(e, path)
    }

    /// The same, a video in `codec`.
    private func writeFile(_ e: Entry, _ path: String, as codec: Movie.Format) async throws -> String {
        do { return try await app.write(e, to: URL(fileURLWithPath: path), movie: codec).path } catch { throw Refusal("write", Self.said(error)) }
    }

    /// The path written.
    private func writeFile(_ e: Entry, _ path: String) throws -> String {
        do { return try app.write(e, to: URL(fileURLWithPath: path)).path } catch {
            throw Refusal("write", Self.said(error))
        }
    }
}
