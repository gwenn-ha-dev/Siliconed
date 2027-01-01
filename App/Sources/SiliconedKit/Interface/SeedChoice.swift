/// **The seed of the next image**: one drawn at the click, or the one in the line, typed or the image's — the same recipe then gives the
/// same image. The raw values are the words of `silicontrol set seed`.
package enum SeedChoice: String, CaseIterable, Sendable {
    case random, same
}
