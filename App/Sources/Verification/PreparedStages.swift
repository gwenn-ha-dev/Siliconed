import Foundation
import SiliconedKit
import SiliCore
import Synchronization

// **A render prepared compiles nothing** — `silicheck <model> prepared [--size 1024]`.
//
// What this process specialized erased (`Functions.eraseSpecializations`: the command line's alone, never the app's
// engine's), the render's preparation (`Engine.prepare`) run front by front (`Preparation.run`) — its functions specialized, a stage of bands
// this Mac never read read once (`Preparation`) —, then the render itself: each of its stages must say no second of Core
// AI's compilation (`Engine.Held.compilation`). What a stage still compiles is a shape the preparation did not foresee — a
// share move, a palier, a decoder's band. Each engine stage of the render said: its name (a decoder's bands), its
// footprint at its most, its P, its seconds.
//
//     the preparation   a DiT's format measured where this Mac has none (its ratio, the format prepared alone), its
//                       specializations and readings in the order they ran, and their seconds — said, not judged: the
//                       order is `Preparation.ordered`'s, held by the engine's pure tests
//     each stage        0 s compiled at the render                       its function was prepared
enum PreparedStages {
    static let all: [CheckedStage] = ModelCard.allCards.map(stage)

    static func stage(_ card: ModelCard) -> CheckedStage {
        CheckedStage(
            model: card.id, name: "prepared",
            proves: "a render prepared ahead compiles nothing: this process's specializations erased, the render's preparation specialized, then the render's stages each at 0 s of Core AI compilation",
            sizes: MemoryStages.sizes(card), oracle: nil, weights: ["text encoder", "DiT", "VAE"],
            rule: "every stage of the render compiles 0 s once its preparation is specialized"
        ) { invocation in
            let report = Report(title: "\(card.id) prepared \(invocation.size)")
            let model = try Model.named(card.id, in: Library.processWide)
            let request = Request(MemoryStages.prompt(card), width: invocation.width, height: invocation.height)
            Functions.eraseSpecializations(of: [ProcessInfo.processInfo.processName])
            let began = Date()
            let pieces = try await Engine().prepare(request, model: model)
            let planned = Date().timeIntervalSince(began)
            let ran = Mutex<[Preparation]>([])
            var failure: (any Error)?
            await Preparation.run(pieces, began: { piece, _ in ran.withLock { $0.append(piece) } }, failed: { failure = failure ?? $1 })
            if let failure { throw failure }
            let all = ran.withLock { $0 }
            for case .format(let m) in all {
                guard let r = m.ratio else { continue }
                print(String(format: "%@: the ratio f16 / the file's format %.3f, %@ prepared alone", m.name, r,
                             m.chosen(r).description))
            }
            let units = all.compactMap { s -> String? in
                switch s {
                case .format, .bands: return nil
                default: break
                }
                return s.unit == .neuralEngine ? "ane" : s.unit == nil ? "read" : "gpu"
            }
            let specialized = Date().timeIntervalSince(began) - planned
            print(String(format: "prepared: %d of the ANE's, %d of the GPU's, %d stage(s) of bands read; planned in %.1f s, specialized and read in %.1f s",
                         units.filter { $0 == "ane" }.count, units.filter { $0 == "gpu" }.count, units.filter { $0 == "read" }.count,
                         planned, specialized))
            print("in order: " + units.joined(separator: " "))
            let watch = StageWatch()
            let render: Engine.Render
            do { render = try await Engine().render(request, model: model) } catch { watch.stop(); throw error }
            watch.stop()
            print(String(format: "render: %.1f s", render.timings.total))
            for e in watch.heard {
                print(String(format: "%@: %.2f GiB at its most, P %.2f GiB; %.2f s", e.name, MemoryStages.gib(e.peak), MemoryStages.gib(e.p), e.seconds))
            }
            for h in render.footprints.stages {
                report.add(Judge.bound("\(h.stage.rawValue) compiled", h.compilation, 0, unit: "s"))
            }
            return report
        }
    }
}
