@testable import SiliCore
import Testing

/// **A mark holds what runs in it**: it begins with the first call inside it, not when it is made, and ends with the last
/// one once nothing more comes in it, however late; a mark in which nothing ran leaves no interval and holds nothing
/// back; one ended twice ends once.
@Test func aMarkBeginsAndEndsWithItsCalls() throws {
    let run = try #require(Mark(.run, "s")), pass = try #require(Mark(.pass, in: run, "a over p")), empty = try #require(Mark(.pass, in: run, "b over p"))
    let gpu = try #require(Mark(.call, in: pass, "gpu s, 64 rows")), ane = try #require(Mark(.call, in: pass, "ane s, 512 rows"))
    #expect(run.phase == .waiting && pass.phase == .waiting && gpu.phase == .waiting)
    gpu.begin()
    #expect(run.phase == .running && pass.phase == .running && gpu.phase == .running && ane.phase == .waiting)
    ane.begin()
    pass.end()
    empty.end()
    run.end()
    #expect(empty.phase == .ended(ran: false) && pass.phase == .running && run.phase == .running)
    gpu.end()
    gpu.end()
    #expect(gpu.phase == .ended(ran: true) && pass.phase == .running && run.phase == .running)
    ane.end()
    #expect(ane.phase == .ended(ran: true) && pass.phase == .ended(ran: true) && run.phase == .ended(ran: true))
}
