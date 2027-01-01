import Foundation
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **The queue's door, off the window's thread** (`AppState.admit`): what happens to the queue while a request is judged.
@MainActor struct QueueDoorTests {
    static func job(_ ordinal: Int) -> Job { MirrorProjection.job(MirrorStateTests.job(ordinal), ordinal: ordinal) }

    /// The window goes on while a request waits at the door, its jobs counted in the queue's room; requests are answered in
    /// the order they came, and one refused leaves nothing.
    @Test func requestsAreJudgedInTheirOrder() async {
        let app = AppState(library: MirrorStateTests.library())
        let (gate, opened) = AsyncStream<Void>.makeStream()
        app.door = Task { for await _ in gate {}; return nil }
        var answered: [Int] = []
        let requests = [1, 2].map { n in
            Task {
                // No model in this library: the door refuses.
                await #expect(throws: EngineError.self) { try await app.enqueue([Self.job(n)]) }
                answered.append(n)
            }
        }
        while app.judging.count < 2 { await Task.yield() }
        #expect(app.file.isEmpty && app.queued == 2 && app.busy && answered.isEmpty)
        opened.finish()
        for r in requests { await r.value }
        #expect(answered == [1, 2])
        #expect(app.queued == 0 && !app.busy && app.completed.isEmpty)
    }

    /// A prompt's refusal is said once, in the line, and no longer once the prompt changes; a render's own stays.
    @Test func aRefusedPromptIsNoLongerSaidOnceChanged() {
        let app = AppState(library: MirrorStateTests.library())
        app.prompt = "far too long"
        app.say(EngineError.promptTooLong(tokens: 600, max: 512))
        #expect(app.problem != nil && app.toast == nil)
        app.prompt = "far too long"
        #expect(app.problem != nil)
        app.prompt = "too long"
        #expect(app.problem == nil)
        app.galleryOpen = true
        app.say(EngineError.promptTooLong(tokens: 600, max: 512))
        #expect(app.toast != nil, "no line to say it in")
        app.galleryOpen = false
        app.problem?.render = "t3"
        app.prompt = "short"
        #expect(app.problem != nil)
        app.say(EngineError.cancelled)
        app.prompt = "shorter"
        #expect(app.problem != nil)
    }

    /// The queue emptied, or a job removed, while the door judges: those jobs end removed, the others take their place.
    @Test func whatIsRemovedAtTheDoorDoesNotEnter() {
        let app = AppState(library: MirrorStateTests.library()), jobs = [1, 2, 3].map(Self.job)
        // A render under way: nothing that enters starts.
        app.currentJob = Self.job(9)
        app.judging = Array(jobs.prefix(2))
        app.remove(jobs[0])
        app.enter(Array(jobs.prefix(2)), .last)
        #expect(app.file.map(\.ordinal) == [2] && app.judging.isEmpty)
        app.judging = [jobs[2]]
        app.clearQueue()
        app.enter([jobs[2]], .last)
        #expect(app.file.isEmpty && app.judging.isEmpty)
        #expect(app.completed.keys.sorted() == [1, 2, 3])
        #expect(app.completed.values.allSatisfy { if case .removed = $0.issue { true } else { false } })
    }

    /// Another Mac's renders enter one after the other, each answered, whatever came while the first was judged.
    @Test func anotherMacsRendersAreAllAnswered() async {
        let app = AppState(library: MirrorStateTests.library()), server = MirrorStateTests.server(app)
        for n in 1...3 { server.handle(.render(MirrorStateTests.job(n)), from: MirrorStateTests.client) }
        await server.releasing?.value
        #expect(server.held.isEmpty && server.releasing == nil && app.queued == 0)
    }
}
