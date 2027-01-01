import Foundation

// **The settings of a request, held to its words.** The size and the solver are read in it by the app, never asked of the writer: a field more
// unsettled the others (« square » became a size of its own making, 29/12). A figure or a LoRA the writer wrote and the request does not say is
// left out: it set 20 steps and a guidance of 7.5 nobody had asked for.
extension Assistant {
    /// The size and the solver `request` says, as `silicontrol set` takes them.
    static func settings(saidIn request: String) -> [[String]] {
        let text = plain(request)
        var said: [[String]] = []
        if let size = size(in: text) { said.append(["size", "\(size.1)x\(size.2)"]) }
        if let solver = solver(saidIn: text) { said.append(["solver", solver.rawValue]) }
        return said
    }

    /// **What the writer reads of `request`**: without the size and the solver, already taken. It made steps, a guidance and an enlargement of the
    /// figures of a size (29/12). A request about the size or the solver itself is read whole.
    package static func toSort(_ request: String) -> String {
        let text = plain(request)
        guard !text.contains(aSize), !text.contains(aSolver) else { return request }
        let rest = without(request)
        return rest.isEmpty ? request : rest
    }

    /// `text` without its size and its solver, which a prompt would be written with. Folded, a text may change length: it is cut where it reads as it is.
    static func without(_ text: String) -> String {
        var rest = text
        if let size = size(in: rest) { rest.removeSubrange(size.range) }
        if solver(saidIn: plain(text)) != nil, let named = rest.firstMatch(of: solverNamed) { rest.removeSubrange(named.range) }
        guard rest != text else { return text }
        return rest.replacing(#/\s*([,、，])(?:\s*[,、，])+/#) { $0.1 }.replacing(#/\s{2,}/#, with: " ")
            .trimmingCharacters(in: .whitespaces.union(.init(charactersIn: ",、，")))
    }

    /// A crop to the figures of a size, where the request speaks of the size: the setting, called by another name.
    static func isSize(_ call: Call, of request: String) -> Bool {
        guard call.skill == .crop, let size = size(in: plain(request)), plain(request).contains(aSize) else { return false }
        return call.ratio?.split(whereSeparator: { !$0.isNumber }) == [size.1, size.2]
    }

    /// Whether `request` says what `setting` sets.
    static func says(_ request: String, _ setting: [String]) -> Bool {
        let text = without(plain(request))
        switch setting[0] {
        case "seed" where Double(setting[1]) == nil: return text.contains(aSeed)
        case "lora":
            let words = plain(setting[1]).split { !$0.isLetter && !$0.isNumber }.filter { $0.count > 2 }
            return text.contains("lora") || text.contains("ローラ") || words.contains { text.contains($0) }
        default: return says(text, number: setting[1])
        }
    }

    /// `setting` as the request says it: a LoRA's strength of the writer's own making is left to the app.
    static func held(_ setting: [String], to request: String) -> [String]? {
        guard says(request, setting) else { return nil }
        guard setting[0] == "lora", let strength = Double(setting[2]) else { return setting }
        let text = without(plain(request))
        return says(text, number: setting[2]) || says(text, number: String(format: "%g", locale: posix, strength * 100)) ? setting : ["lora", setting[1], "on"]
    }

    /// Whether `request` may ask for an image without launching it: « later » was written of images asked for at once (29/12). Wide, for it only lets
    /// the writer's word pass.
    static func mayWait(_ request: String) -> Bool { plain(request).contains(aWait) }

    private static let posix = Locale(identifier: "en_US_POSIX")

    /// Without case, accents nor full-width figures.
    private static func plain(_ text: String) -> String { text.folding(options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive], locale: posix) }

    /// Two sides, and the word that brings them in.
    private static var sizes: Regex<(Substring, Substring, Substring)> {
        #/(?:\b(?:in|at|en|de|a|auf|mit|con)\s+)?(\d{3,4})\s*(?:px|pixels?)?\s*(?:[x×*✕]|by|sur|par|mal|por|per|乘|かける)\s*(\d{3,4})(?!\d)(?:\s*(?:pixeles|pixels?|px|ピクセル|像素))?(?:で|の)?/#.ignoresCase()
    }

    private static var aSize: Regex<Substring> { #/\bsize|\btaille|grosse|tamano|dimension|サイズ|尺寸|大小/# }
    private static var aSolver: Regex<Substring> { #/solve[ur]|sampler|echantillonneur|loser|risolutore|campionatore|muestreador|ソルバー|サンプラー|求解器|采样器/# }
    private static var aSeed: Regex<Substring> {
        #/seed|graine|samen|semilla|\bseme\b|シード|种子|種子|random|alea|hasard|tirage|zufall|azar|casual|ランダム|随机|\bsame|\bmeme|gleich|\bmism|\bstess|同/#
    }
    private static var aWait: Regex<Substring> {
        #/prepar|ready|set up|later|\bdon.?t\b|\bnot\b|without|myself|\bi.ll\b|\bi will\b|launch|start|wait|\bpret|\bsans\b|\bpas\b|plus tard|moi-meme|lance|attend|bereit|spater|\bnicht\b|\bohne\b|selbst|\blist[ao]|mas tarde|\bsin\b|\bno\b|yo mism|\bpront[ao]|\bdopo\b|\bnon\b|\bsenza\b|io stess|準備|用意|あとで|後で|自分|ないで|准备|稍后|以后|自己|不要|别/#
    }
    /// Its name, with the words around it that say what it is.
    private static var solverNamed: Regex<Substring> {
        #/(?:\b(?:with|using|avec|mit|con|en|in)\s+)?(?:\b(?:the|le|dem|el|il)\s+)?(?:\b(?:solver|sampler|solveur|löser)\s+)?\b(?:uni-?pc|dpm(?:pp|\+\+)(?:[ -]?2m)?|euler(?:[ -]ancestral|[ -]a\b)?)(?:\s+(?:solver|sampler|solveur|löser)\b)?/#.ignoresCase()
    }

    /// The first, and not the end of a longer figure.
    private static func size(in text: String) -> Regex<(Substring, Substring, Substring)>.Match? {
        text.matches(of: sizes).first { $0.range.lowerBound == text.startIndex || !text[text.index(before: $0.range.lowerBound)].isNumber }
    }

    /// Euler alone is a person too: a solver beside a word that says so.
    private static func solver(saidIn text: String) -> Solver? {
        let isSaid = text.contains(aSolver)
        if text.contains(#/\buni-?pc\b/#) { return .unipc }
        if text.contains(#/\bdpm(?:pp|\+\+)/#) { return .dpmpp2m }
        if text.contains(#/\beuler[ -]ancestral/#) || isSaid && text.contains(#/\beuler[ -]a\b/#) { return .eulerAncestral }
        return isSaid && text.contains(#/euler/#) ? .euler : nil
    }

    /// In figures, or in letters in a language the app speaks.
    private static func says(_ text: String, number: String) -> Bool {
        guard let value = Double(number) else { return false }
        if text.matches(of: #/\d+(?:[.,]\d+)?/#).contains(where: { Double($0.output.replacing(",", with: ".")) == value }) { return true }
        let words = text.replacing("-", with: " ")
        return ["en", "fr", "de", "es", "it", "ja", "zh-Hans"].contains { language in
            let speller = NumberFormatter()
            (speller.numberStyle, speller.locale) = (.spellOut, Locale(identifier: language))
            return speller.string(from: value as NSNumber).map { words.contains(plain($0).replacing("-", with: " ").replacing("\u{ad}", with: "")) } ?? false
        }
    }
}
