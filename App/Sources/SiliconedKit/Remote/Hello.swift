import Foundation

/// **The first message of a session, each way**: who is there, on which machine, with which version.
/// One version lives: two Macs talk only when their apps are the same build, so that both ends of
/// every message were compiled together. A refusal says which side to update, never "try anyway".

package struct Hello: Codable, Equatable, Sendable {
    /// The shape of the frames, of `PairingMessage` and of `SessionMessage`; moves only when they do (2: the machine without its capacity map;
    /// 3: a job carries the asking Mac's margin from the model's arithmetic; 4: every series published, its sheet drawn by
    /// the borrower; 5: a pairing carries the borrower's id, an enlargement's refusal names its image; 6: a borrower
    /// removes the lender's imported models and LoRAs; 7: the margin a job carries is exact or ane; 8: a full disk says
    /// what it stopped, `EngineError.diskFull(writing:)`; 9: a lent render follows the lender's Neural Engine switch, the
    /// job carries no margin, and a render gone wrong says its stage, `EngineError.nonFiniteImage(stage:)`; 10: an installation's
    /// plan says what is left to download apart from the room it takes, `RemotePlan.toDownload`, and a job carries its starting
    /// image, `RemoteJob.start`; a model deeper than its family is refused by name, `EngineError.importDeeperModel`; 11: a stage's
    /// footprint carries the Neural Engine's share looked for in a model's first render; 12: it carries its block's cycles in every
    /// render, with their TFLOP/s, `Engine.Cycle`, in its place; 13: a cycle carries its end and the Neural Engine's part of its
    /// FLOP, and the memory series what the stages hold in time, `Engine.MemoryLevel`; 14: a stage carries what its calls
    /// executed, `Engine.Held.work`, and under Debug Live its trace, `Engine.Held.traces`, `Engine.Cycle.occupancy`; 15: a video,
    /// its movie after its first frame's PNG, `RemoteEntry.movie`, its last image, `RemoteJob.end`, `Origin.endOf`, a model that
    /// holds its frames, `RemoteTraits.holdsStartImage`, and a video's crop refused, `AppRefusal.cropVideo`; 16: a video's codec,
    /// `RemoteJob.videoFormat`, `RemoteEntry.Movie.format`, and its sound's WAV after its movie, `RemoteEntry.Movie.sound`;
    /// 17: an edit's area refused names the model's, `AppRefusal.editSurface(surface:)`, and a model's traits carry it,
    /// `RemoteTraits.editingSurface`; 18: refusals the queue makes before a job enters, an edit's text past its encoder,
    /// `EngineError.textTooLong`, a canvas side too short, `FormatRefusal.sideTooShort`, a group that repeats an alternative,
    /// `PromptRefusal.repeatedAlternative`; 19: the memory series becomes the machine's, the calls' FLOP in time beside the
    /// footprint, `Engine.MachineSeries.compute`, `RemoteMeasures.series`; 20: the Prompt Lab's writer lent, `write`, `writing`,
    /// `stopWriting` (`Writing.swift`), and the catalog says whether the lender has one, `MirrorCatalog.writes`; 21: Detail
    /// retired, from a render's settings, a job, a grid's axes, a model's traits and the refusals; 22: a job carries its
    /// family's workaround, `RemoteJob.workaround`; 23: the plan's evaluations of each image of a call,
    /// `RemoteMeasures.evaluations`; 24: a model deeper than its family renders at its file's depth, `importDeeperModel`
    /// retired; 25: a job's guidance scale, `RemoteJob.guidance`, and a model's own, `RemoteTraits.guidance`; 26: no count
    /// of references, `RemoteTraits.readsReferences`, `AppRefusal.tooManyReferences` retired; 27: the writer lent retired,
    /// `write`, `writing`, `stopWriting`, `MirrorCatalog.writes`; 28: a picture too elongated for the vision tower,
    /// `EngineError.imageTooElongated`; 29: a family's stacks and its components' files in place of its versions,
    /// `RemoteLibrary.Part`, `RemotePlan`, `RemoteInstall`, `RemoteLicense.places`; 30: a component's file
    /// chosen, `RemoteLibraryRequest.use`, those of a model, `RemoteTraits.weights`, and a job’s, `RemoteJob.weights`;
    /// 31: a published model by its id in place of its family, `RemoteLibrary.Part`, `RemoteInstall`, `RemoteLibraryRequest.use`,
    /// `uninstall`; 32: a job's `modelPrompt` without subjects; 33: a crop's refusal by its image, `cropRefused`, and what an
    /// imported checkpoint holds that is not read, `RemoteLibrary.Imported.beside`; 34: a catalog's LoRAs by family, their
    /// paths alone, `MirrorCatalog.loraNames` retired; 35: a message's prompts each written once, then named by their rank,
    /// `SharedText`, and a message too long for a frame refused, `AppRefusal.tooLarge`; 36: a model's
    /// turbo LoRA downloaded, `RemoteInstall.turbo`, `RemoteLibraryRequest.installTurbo`,
    /// `RemoteLibraryJob.Task.downloadingTurbo`; 37: a job whose seed was kept on purpose, `RemoteJob.keepsSeed`;
    /// 38: an axis of variations, `RenderGrid.Axis.variations`; 39: a JSON caption that does not read,
    /// `PromptRefusal.unreadableJSON`; 40: a queue's stage lights, a session's counts and a quote's memory retired;
    /// 41: the files a model awaits from its user, `RemoteLibrary.Part.awaited`, and the LoRAs that no longer read,
    /// `RemoteLibrary.unreadable`; 42: a video's length, `RemoteJob.videoLength`, and one refused,
    /// `EngineError.videoLengthUnsupported`; 43: the writer lent again, its call alone crossing, `write`, `writing`, `stopWriting`
    /// (`Writing.swift`), `MirrorCatalog.writes`, and the library's tools, `RemoteLibrary.tools`, a detailed
    /// enlargement asked as a job, `RemoteJob.enlargement`, `RemoteEntry.brought`, `Origin.broughtTo`, and a
    /// launch's place in the queue, `RemoteJob.place`; 44: a model's module names and a queue's last refusal, which nothing
    /// read, retired; 45: a shared file not the published one behind a linked folder, `EngineError.linkedFileCorrupt`;
    /// 46: a grid's edit without a format, its sides 0, takes its first image's as a render's does, `RemoteGridRequest.job`;
    /// 47: the lender's writer waits for another program's render, `PromptWriter.Event.waiting`).
    package static let protocolVersion = 47

    package let protocolVersion: Int
    /// The Mac's name, as the user knows it ("Mac mini de Gwenn").
    package let name: String
    /// What the other side lists before choosing: chip, memory, macOS, and the app's version
    /// (`Mac.version`, short version and build).
    package let machine: Mac
    /// **The lender's launch** (in its `welcome`): a number drawn once per process, so that a borrower
    /// that finds another one knows the lender restarted — the ordinals it holds (`i7`, `t3`) were numbered
    /// by a process that is gone, and the new one starts again from 1. `nil` where it does not apply.
    package var launch: UInt64?
    /// **What the borrower still holds of that lender** (in its `join`): lets a rejoin skip the images it
    /// already has instead of sending the whole history again. `nil`: nothing, send everything.
    package var held: Held?

    package struct Held: Codable, Equatable, Sendable {
        /// The `launch` the ordinals below were numbered under; the lender trusts them only if it is its own.
        package var launch: UInt64
        /// The `i` ordinals of the history images whose PNG came whole.
        package var entries: [Int]
        package init(launch: UInt64, entries: [Int]) { self.launch = launch; self.entries = entries }
    }

    /// Drawn once per process; `OtherMacs` puts it in the Hello it gives both roles.
    package static let thisLaunch = UInt64.random(in: 1...UInt64.max)

    package init(name: String, machine: Mac, protocolVersion: Int = Hello.protocolVersion,
                 launch: UInt64? = nil, held: Held? = nil) {
        self.protocolVersion = protocolVersion; self.name = name; self.machine = machine
        self.launch = launch; self.held = held
    }

    package enum Mismatch: Error, Codable, Equatable, Sendable {
        case protocolVersion(mine: Int, theirs: Int)
        /// The two apps are different builds: the older one is to be updated.
        case appVersion(mine: String, theirs: String)
    }

    /// `nil` when the two can talk.
    package func mismatch(with theirs: Hello) -> Mismatch? {
        if protocolVersion != theirs.protocolVersion {
            return .protocolVersion(mine: protocolVersion, theirs: theirs.protocolVersion)
        }
        if machine.version != theirs.machine.version {
            return .appVersion(mine: machine.version, theirs: theirs.machine.version)
        }
        return nil
    }
}

/// **What a session says**, once the TLS handshake proved the client holds one of the server's keys.
///
///     server: challenge(c) ──▶                       ◀── client: join(hello, identity, HMAC(key, "session" ‖ c))
///     server: welcome(hello) ──▶     or     mismatch ──▶ and close
///
/// **Why a proof inside TLS.** The server's listener holds every paired Mac's key, and its TLS reads
/// back all of them, not the one the handshake used (`sec_protocol_metadata_access_pre_shared_keys`,
/// measured): it cannot tell which Mac came in. The client proves it here, with the key filed under
/// the identity it names — so one paired Mac cannot pass for another, and forgetting a Mac on the server
/// shuts out that Mac alone. After `welcome`, the mirror's messages.
package enum SessionMessage: Codable, Equatable, Sendable {
    case challenge(Data)
    case join(hello: Hello, identity: Data, proof: Data)
    case welcome(Hello)
    /// The two builds differ: said, then the server closes; the client does not retry.
    case mismatch(Hello.Mismatch)

    // The mirror (`Mirror.swift`): lender → borrower
    case catalog(MirrorCatalog)
    case queue(RemoteQueue)
    /// Its PNG is the blob `entry.png`, which follows.
    case entry(RemoteEntry)
    case removed([Int])
    /// The preview is the blob `id` (a PNG); `nil`: no preview now.
    case preview(UInt32?)
    /// A `render` the lender did not queue, in its words.
    case refused(RemoteRefusal)
    case quoted(RemoteQuoteAnswer)
    case answer(request: Int, RemoteAnswer)
    case ended(RemoteEnded)
    /// Enlarging this image needs Apple's model, not yet on the lender: the borrower asks the user.
    case enlargeNeedsDownload(Int)
    /// Enlarging this image was refused, or failed: whoever waits for that image is told (`silicontrol enlarge`).
    case enlargeRefused(Int, RemoteRefusal)
    /// The crop asked of the image `i` was refused, or failed: said to its asker alone.
    case cropRefused(Int, RemoteRefusal)
    /// One of this client's series, new or changed (`RemoteSeries`).
    case series(RemoteSeries)
    /// What the Statistics window reads for this client (`Statistics.swift`).
    case statistics(RemoteStatistics)
    /// The license this client's waiting job needs, to be accepted on its screen; `nil`: none waits.
    case licensing(RemoteLicense?)
    /// First after `catalog` at each join (see `RemoteSync`).
    case synced(RemoteSync)
    /// The lender's machine and its ready models (`Machine.swift`): at each join, then when one changes.
    case machine(RemoteMachine)
    /// The lender's library, an installation under way (`Installing.swift`).
    case libraryNews(RemoteLibraryNews)
    /// An upload offered (`Upload.swift`): taken or refused before its first byte, then verified or failed.
    case uploadAnswer(id: UInt32, UploadAnswer)
    case uploadResult(id: UInt32, UploadResult)
    /// The writer's word on a `write`, by its number, until its end (`Writing.swift`).
    case writing(Int, RemoteWriting)
    /// The lender's timings, by their number, and its word on a short prompt (`Measuring.swift`).
    case measured(Int, RemoteMeasured)
    case writesOut(Int, Bool)

    // borrower → lender
    case render(RemoteJob)
    case quote(RemoteQuote)
    case enlarge(Int, download: Bool)
    case crop(Int, Crop.Box)
    case grid(RemoteGridRequest)
    case cancel
    case removeJob(Int)
    case stopAll
    case clearQueue
    case deleteImages([Int])
    case answerLicense(RemoteLicenseAnswer)
    /// « Undo » of a deletion: the images (by `i` ordinal) back in the history, in their place.
    case restoreImages([Int])
    /// Install, remove, stop: the lender's library is common to its clients (`Installing.swift`).
    case libraryAsk(RemoteLibraryRequest)
    /// A file of the borrower to import on the lender: offered, then streamed (`Upload.swift`) if the answer is yes.
    case uploadOffer(UploadOffer)
    case uploadCancel(UInt32)
    /// A Rewrite or a Describe, written by the lender's writer (`Writing.swift`).
    case write(RemoteWrite)
    case stopWriting(Int)
    /// The lender's timings of this Mac's last render there; whether a prompt will be written out (`Measuring.swift`).
    case measure(Int, RemoteMeasure)
    case stopMeasuring(Int)
    case shortPrompt(RemoteShortPrompt)

    package static func proof(_ key: PairedKey, challenge: Data) -> Data {
        Pairing.proof(key.key, side: "session", transcript: challenge)
    }

    package static func checks(_ proof: Data, _ key: PairedKey, challenge: Data) -> Bool {
        Pairing.checks(proof, key.key, side: "session", transcript: challenge)
    }
}

extension SessionMessage {
    /// **What stands for this message once it is too long to be sent**: the answer to the request it carried, its refusal
    /// otherwise.
    var tooLarge: SessionMessage {
        let request: Int? = switch self {
        case .render(let r): r.ordinal
        case .grid(let g): g.request
        default: nil
        }
        return request.map { .answer(request: $0, .refused(.app(.tooLarge))) } ?? .refused(.app(.tooLarge))
    }
}
