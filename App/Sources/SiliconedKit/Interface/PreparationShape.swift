// **What a render compiles for**, one set of functions at a time, and whether the app has had them prepared
// (`AppState+Prepare.swift`): a choice made while an image renders is prepared after it, and the window says so.

/// **One render's shape**: what changes its functions. The steps, the seed, the solver and the strengths change none.
package struct PreparationShape: Hashable, Sendable {
    package var model: String
    package var width, height: Int
    package var loras: [String]
    package var neuralEngine, start, end: Bool
    package var references: [[Int]]
    package var budget: Int?
    package var catalog: Int
    /// The DiT's file: a format's functions are its own.
    package var file: String?
    /// A video's frames, when they are not its family's shortest.
    package var frames: Int?

    package init(model: String, width: Int, height: Int, loras: [String], neuralEngine: Bool, start: Bool, end: Bool,
                 references: [[Int]], budget: Int?, catalog: Int, file: String?, frames: Int? = nil) {
        (self.model, self.width, self.height, self.loras) = (model, width, height, loras)
        (self.neuralEngine, self.start, self.end, self.references) = (neuralEngine, start, end, references)
        (self.budget, self.catalog, self.file, self.frames) = (budget, catalog, file, frames)
    }

    /// **Every shape a series takes**, `self` first: the stack alone and with each LoRA compared added to it, each on the
    /// form's file and on each file compared.
    package func series(comparedLoRAs: [String], files: [String]) -> [PreparationShape] {
        let stacks = [loras] + Self.added(comparedLoRAs, to: loras).map { loras + [$0] }
        let others = files.filter { $0 != file }
        return stacks.flatMap { stack in
            ([file] + others).map { f in
                var s = self
                (s.loras, s.file) = (stack, f)
                return s
            }
        }
    }

    /// The LoRAs a comparison adds to `stack`, each once: not the cell without (`""`), nor one the stack already holds.
    package static func added(_ compared: [String], to stack: [String]) -> [String] {
        var seen = Set(stack + [""])
        return compared.filter { seen.insert($0).inserted }
    }
}

/// **When what the form asks for will be prepared**, while a render holds the engine: nothing compiles beside it.
package enum PreparationWait: String, Sendable {
    case image, queue

    /// `nil` when nothing renders here, or when every shape the form takes was already asked for. Behind a queue the
    /// preparation runs once the queue is through: the renders are sent one after the other, ahead of it.
    package static func of(_ form: [PreparationShape], known: Set<PreparationShape>, rendering: Bool, queued: Int) -> PreparationWait? {
        guard rendering, !known.isSuperset(of: form) else { return nil }
        return queued == 0 ? .image : .queue
    }
}
