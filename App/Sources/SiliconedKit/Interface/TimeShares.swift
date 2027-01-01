// **The lengths of the stages' bars** in an image's information (`InformationPanel`).

package enum TimeShares {
    /// The seconds each stage's bar stands for. A finished render: its own counts. Under way, `elapsed` since it began:
    /// the running stage has what the others left of it, so that it shows before its first count — a denoising counts
    /// at its first step only, and the finished text encoder alone then took the whole length.
    package static func lengths(_ stages: [(seconds: Double?, running: Bool)], elapsed: Double) -> [Double] {
        let done = stages.reduce(0) { $0 + ($1.running ? 0 : $1.seconds ?? 0) }
        return stages.map { $0.running ? max($0.seconds ?? 0, elapsed - done) : $0.seconds ?? 0 }
    }
}
