import Foundation
import SiliCore
import Synchronization

/// **A published module's neutral graph** (`NeutralGraph`), shipped with the app: `Graphs/<recipe>.<program>.<hash>.json`
/// as the reader names it (the reader is not in this repository), its hash that of its text. A graph is updated by
/// writing it again with the reader and copying it here in place of the old one: one file a program.
package enum PublishedGraph {
    /// **The graph of `program`** (`zimage.dit`), from the app's resources: the one file of that program.
    /// Read once a process.
    package static func named(_ program: String) throws -> NeutralGraph {
        if let graph = kept.withLock({ $0[program] }) { return graph }
        let bundle = try PublishedPipeline.resources()
        let urls = (bundle.urls(forResourcesWithExtension: "json", subdirectory: "Graphs") ?? [])
            .filter { $0.deletingPathExtension().deletingPathExtension().lastPathComponent == program }
        guard urls.count == 1 else { throw ProgramError("\(urls.count) graphs of \(program) among the app's resources, not one") }
        let graph = try NeutralGraph(Data(contentsOf: urls[0]))
        kept.withLock { $0[program] = graph }
        return graph
    }
    private static let kept = Mutex<[String: NeutralGraph]>([:])

    /// **What another tool calls the weights of `program`**, to the graph's own name (`NeutralGraph.tracedNames`): the
    /// table a file under those names is opened with. Read once a process: it matches every weight against every rule,
    /// and a pass's candidates open their file at each render.
    package static func otherNames(_ program: String) throws -> [String: String] {
        if let names = others.withLock({ $0[program] }) { return names }
        let names = try named(program).tracedNames()
        others.withLock { $0[program] = names }
        return names
    }
    private static let others = Mutex<[String: [String: String]]>([:])

    /// **What the module `program` was traced from calls its weights**, to the published name (`otherNames` the other way),
    /// and what another tool's file does (`NeutralGraph.alsoNames`): the table a DiT's file under those names (a diffusers
    /// repository's, a quantizer's) is opened with, its blocks asked by the published ones. Read once a process.
    package static func moduleNames(_ program: String) throws -> [String: String] {
        if let names = modules.withLock({ $0[program] }) { return names }
        let names = Dictionary(try otherNames(program).map { ($0.value, $0.key) }) { a, _ in a }
            .merging(try named(program).alsoNames()) { a, _ in a }
        modules.withLock { $0[program] = names }
        return names
    }
    private static let modules = Mutex<[String: [String: String]]>([:])

    /// **The parts of `program`'s fused matrices** (`NeutralGraph.partNames`), by the published name: what a file that keeps
    /// q, k and v apart is opened with. Read once a process.
    package static func partNames(_ program: String) throws -> [String: [String]] {
        if let names = parts.withLock({ $0[program] }) { return names }
        let names = try named(program).partNames()
        parts.withLock { $0[program] = names }
        return names
    }
    private static let parts = Mutex<[String: [String: [String]]]>([:])
}
