import CryptoKit
import Foundation

/// **A license the lender asks of a client**, whose job waits for it (`RemoteQueue.awaitingLicense`).
/// The sheet opens on the borrowing Mac, built from the same card (both apps are one build); what it
/// cannot know is which files the lender renders with, which decide the links (`places`).
///
/// **The acceptance is the app's, never `silicontrol`'s**, and carries the digest of what was shown: the
/// lender accepts only if it is the digest of its own text, so that a click can never accept words other
/// than the ones in front of the user. The first answer wins: the lender publishes `nil` when none waits.
package struct RemoteLicense: Codable, Equatable, Sendable {
    package var model: String
    /// The file the lender's render reads for each component (`Library.places`).
    package var places: [Component: String]
    package var digest: Data
    package init(model: String, places: [Component: String], digest: Data) { self.model = model; self.places = places; self.digest = digest }
}

/// The borrower's word. `digest` is the borrower's own, of the text it showed; none when declining.
package struct RemoteLicenseAnswer: Codable, Equatable, Sendable {
    package var model: String
    package var accepted: Bool
    package var digest: Data?
    package init(model: String, accepted: Bool, digest: Data?) { self.model = model; self.accepted = accepted; self.digest = digest }
}

package enum LicenseDigest {
    /// A restorer's: its license and its pages.
    package static func of(_ r: Restorer) -> Data {
        let lines = ["license/2", r.id, r.license.text] + r.licensePages.map(\.absoluteString)
        return Data(SHA256.hash(data: Data(lines.joined(separator: "\n").utf8)))
    }

    /// **SHA-256 of what the license sheet states**, language-independent: the card's license (its name,
    /// the commercial and filter flags, every link at its pinned revision), the family and the files it
    /// applies to, whether the DiT is imported, and the family's Agreement whole when it is shown. The sheet's
    /// own sentences are fixed by the build, which both Macs share; these are the parts that vary. `turbo`: the model's turbo
    /// LoRA is accepted with it, its pages shown too.
    package static func of(_ card: ModelCard, places: [Component: String], turbo: Bool = false) -> Data {
        var lines = ["license/2", card.id, card.family.rawValue, card.isImported ? "imported" : "published",
                     card.license.text, "commercial=\(card.license.commercial)", "filter=\(card.license.requiredFilter)"]
        lines += Component.allCases.map { "\($0.rawValue)=\(places[$0] ?? "")" }
        lines += Installer.licensePages(card, card.files(places)).map(\.absoluteString)
        if turbo, let t = card.turbo { lines += ["turbo=\(t.file.place)"] + t.pages.map(\.absoluteString) }
        if let agreement = card.traits.agreement { lines += [agreement.notice, agreement.text] }
        return Data(SHA256.hash(data: Data(lines.joined(separator: "\n").utf8)))
    }
}
