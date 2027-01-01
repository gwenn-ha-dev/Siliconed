import Foundation

/// **A refusal or a failure as it crosses**, so that it is said in the language of the Mac that reads it,
/// not of the one that wrote it. The engine's own errors cross as themselves (`EngineError` is `Codable`:
/// its case and its parameters, translated by `Problem(EngineError)` on the borrowing side); the app's own
/// sentences as `AppRefusal`, a code with its parameters; `text` is what has neither — the lending Mac's
/// words, shown as they come.
package enum RemoteRefusal: Codable, Equatable, Sendable, ExpressibleByStringLiteral {
    case engine(EngineError)
    case app(AppRefusal)
    case text(String)

    package init(stringLiteral text: String) { self = .text(text) }
}

/// **The sentences only the app says**, by code. Parameters are identifiers or numbers, never a phrase of
/// the sender's language: a model by its id (its name is read where the sentence is made).
package enum AppRefusal: Codable, Equatable, Sendable {
    /// An image of the history asked for by its `i` ordinal, no longer there.
    case imageGone(Int)
    /// `surface`: the denoiser's (`DenoisingModule.editingSurface`), in pixels.
    case editSurface(width: Int, height: Int, surface: Int)
    /// `name`: the LoRA's file name without its path or suffix.
    case loraNotInstalled(name: String)
    case seedCount
    /// The lender's queue has no room for what was asked (`AppState.maxQueueLength`).
    case queueFull
    /// The waiting render to change has started, or is gone.
    case renderStarted
    /// Past what one message carries (`Frame.maximumPayload`): a request, or the queue or the series it would make.
    case tooLarge
    case enlargeModelDownload, enlargeFailed
    case cropNeeds(side: Int), cropSmallest(side: Int)
    /// The image does not read, or its part could not be written.
    case cropFailed
    /// A video: its poster is no picture to cut.
    case cropVideo
    /// A crop's frame that leaves the image (its size), or that is the whole image (`CropSpec.resolve`).
    case cropOutside(width: Int, height: Int), cropWhole
    /// A restore asked for images the session's trash no longer holds (it holds 64 per Mac, and empties when this Mac quits).
    case imagesNotRestorable
    /// A license accepted from a text that is not this Mac's own (`LicenseDigest`).
    case licenseMismatch(model: String)
    /// A render whose named subjects came without their rewritten prompt, or without their images.
    case subjectsIncomplete
    /// A change of the library while a render or an installation runs there.
    case libraryBusy
    /// The library's disk is not connected.
    case libraryUnreachable
    /// A family or a version the lender does not offer (`family` or `family/version`).
    case familyUnknown(String)
    /// A render with a solver its model does not offer (`Family.traits`): by the model's id.
    case solverNotOffered(model: String, solver: String)
    /// A removal the lender's user declined, one nobody answered, and one asked while another waits there.
    case removalDeclined, removalUnanswered, removalPending
}
