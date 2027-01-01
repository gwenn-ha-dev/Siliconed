import Foundation

/// **A component of a model**: weights that come in a format of their own, read in their file's header
/// (`WeightFormat.read`), several formats side by side in the library, one of them read by a render (`Library.weights`).
package enum Component: String, CaseIterable, Sendable, Codable, CodingKeyRepresentable {
    /// The text encoder.
    case text
    case dit
    /// The VAE, whose file also holds the image encoder.
    case vae
}

/// **A stack this app provides**: one file a component, installed together and judged together against the references.
/// Never what a render reads: a render reads one file a component, whichever they are (`FamilyFrontierTests`).
package enum Stack: String, CaseIterable, Sendable, Codable {
    /// The publisher's weights, in the publisher's float format.
    case float
    /// 8-bit weights as published (int8, a scale a row), for each component where one is published.
    case int8
}

/// **A component's weights in one format, as published**: the place in `store/` a render opens, and the files there.
package struct ComponentWeights: Sendable, Hashable {
    package let place: String
    package let files: [PublishedFile]
    package init(place: String, files: [PublishedFile]) { (self.place, self.files) = (place, files) }
}

extension ModelCard {
    /// The weights published of `c`, one entry a format: its own DiT's, its family's text encoder's and VAE's.
    package func weights(_ c: Component) -> [ComponentWeights] { traits.weights[c] ?? [] }

    /// The files read whatever the components' formats: the tokenizers, a soundtrack's decoder.
    package var common: [PublishedFile] { traits.common }

    /// The place of each component in `stack`; empty where the model has no such stack.
    package func places(_ stack: Stack) -> [Component: String] { traits.stacks[stack] ?? [:] }

    /// **Every file a render reads with one file a component, `places`**, the common ones included; a place no published
    /// file takes brings none.
    package func files(_ places: [Component: String]) -> [PublishedFile] {
        Component.allCases.flatMap { c in weights(c).filter { $0.place == places[c] }.flatMap(\.files) } + common
    }
    package func files(_ stack: Stack) -> [PublishedFile] { places(stack).isEmpty ? [] : files(places(stack)) }

    /// Every published file the model may read, each once, whatever its format.
    package var allFiles: [PublishedFile] { Component.allCases.flatMap { weights($0).flatMap(\.files) } + common }

    /// The stack `places` are, where they are one whole; `nil`, a mix.
    package func stack(_ places: [Component: String]) -> Stack? { stacks.first { self.places($0) == places } }
}

extension Family {
    /// The weights published of `c` for any of its models.
    package func weights(_ c: Component) -> [ComponentWeights] { c == .dit ? models.flatMap { $0.weights(c) } : traits.weights[c] ?? [] }

    /// Every published file of its models, each once, whatever its format.
    package var allFiles: [PublishedFile] { Component.allCases.flatMap { weights($0).flatMap(\.files) } + traits.common }
}
