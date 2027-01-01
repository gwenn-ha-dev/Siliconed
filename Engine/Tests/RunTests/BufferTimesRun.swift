import CoreAI
import Foundation
import Metal
import Testing
@testable import SiliCore

/// **The GPU's own times of Core AI's calls** (`BufferTimes`).
extension Runs {
    /// Products put on the stream back to back, one in flight a function: every call's command buffers are heard, done
    /// before the stream's wait returns, in the calls' order, within the run.
    @Test(.enabled(if: metalEnabled))
    func everyCallsCommandBuffersAreHeard() async throws {
        let bench = try await Bench()
        let queue = try #require(bench.device.makeCommandQueue()), stream = SerialStream(commandQueue: queue)
        let n = 2048
        var functions: [InferenceFunction] = []
        for name in ["f", "g"] {
            var m = Aicode.Module(arguments: [("x", Aicode.tensor([n, n], .f16)), ("w", Aicode.tensor([n, n], .f16))])
            m.outputs = [("y", m.body.matmul(m.argument("x"), m.argument("w"), result: Aicode.tensor([n, n], .f16)))]
            functions.append(try await Functions.load(try Functions.asset(m, "buffer-times-\(name)")))
        }
        let arena = try Arena(bench.device, bytes: 3 * Arena.aligned(n * n * 2))
        let v = (0..<3).map { _ in View(buffer: arena.buffer(arena.take(n * n * 2)), type: .float16, shape: [n, n]) }
        for f in functions { _ = try await Run.encode(f, stream, inputs: ["x": v[0], "w": v[2]], outputs: [("y", v[1])]) }
        await Run.finish(stream)
        for ahead in [false, true] {
            var calls: [(times: BufferTimes, encoded: UInt64, done: Task<UInt64, Never>)] = [], late = 0
            for i in 0..<200 {
                if ahead, i >= 2 { _ = await calls[i - 2].done.value }
                let times = BufferTimes(), (x, y) = i % 2 == 0 ? (v[0], v[1]) : (v[1], v[0])
                _ = try await Run.encode(functions[i % 2], stream, inputs: ["x": x, "w": v[2]], outputs: [("y", y)], mark: nil, times: times)
                calls.append((times, DispatchTime.now().uptimeNanoseconds, stream.done()))
                if !ahead { _ = await calls[i].done.value; await times.finished(); if times.spans == nil { late += 1 } }
            }
            await Run.finish(stream)
            for c in calls { await c.times.finished() }
            #expect(late == 0, "\(late) calls not heard")
            let spans = calls.compactMap(\.times.spans)
            #expect(spans.count == calls.count)
            var before: UInt64 = 0, end: UInt64 = 0, past: [Double] = []
            for (c, s) in zip(calls, spans) {
                end = await c.done.value
                // Two clocks, the GPU's converted by Metal and the CPU's: 3.5 µs apart once in some 400 calls (the M5 Pro).
                if s.last!.end > end + 10_000 { past.append(Double(s.last!.end - end) / 1e3) }
                #expect(s.last!.end > before)
                before = s.last!.end
            }
            // The GPU starts a call up to 60 µs before the one before it ends (the M5 Pro): the time counted once.
            let busy = BufferTimes.joined(spans.flatMap(\.self)).reduce(0) { $0 + Double($1.end - $1.start) / 1e9 }
            let run = Double(end - spans[0][0].start) / 1e9
            print(String(format: "buffer times, ahead %@: %d calls, the GPU busy %.4f s of %.4f, %.1f %%; buffers a call %.2f", "\(ahead)", calls.count, busy, run,
                         100 * busy / run, Double(spans.map(\.count).reduce(0, +)) / Double(spans.count)))
            #expect(past.isEmpty, "ends told after the wait returned, by µs: \(past)")
            #expect(busy > 0.3 * run && busy <= run)
        }
    }

    /// **A buffer let go by its maker while another ends stops nothing**: one never committed calls its handlers as it goes,
    /// and they take the lock the other's end holds. The process stopped there, once in some 500 steps of a training.
    @Test(.enabled(if: metalEnabled))
    func aBufferLetGoWhileAnotherEndsStopsNothing() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice()), queues = try (0..<8).map { _ in try #require(device.makeCommandQueue()) }
        for q in queues { _ = BufferTimes.listen(q) }
        DispatchQueue.concurrentPerform(iterations: 8) { i in
            for k in 0..<20_000 {
                autoreleasepool {
                    let b = queues[i].makeCommandBuffer()!
                    if (k + i) % 2 == 0 { b.commit() }
                }
            }
        }
        await BufferTimes.all.finished()
    }

    /// **A buffer the GPU fails is thrown**: by the check, by the stream's next call, not by a stream made since. A buffer
    /// done that says it failed: the M5 Pro fails none asked to (a write where nothing is mapped, a buffer emptied under it),
    /// and what does fail one (its watchdog, its memory filled) would take the Mac with it.
    @Test(.enabled(if: metalEnabled))
    func aBufferTheGPUFailsIsThrown() async throws {
        let bench = try await Bench(), queue = try #require(bench.device.makeCommandQueue()), stream = SerialStream(commandQueue: queue)
        let before = GPUFault.count
        try #require(queue.makeCommandBuffer()).commit()
        try await GPUFault.check(since: before)
        let b = try #require(queue.makeCommandBuffer())
        Self.fail(b)
        b.commit()
        await #expect(throws: GPUFault.self) { try await GPUFault.check(since: before) }
        await #expect(throws: GPUFault.self) { try await stream.encode { _ in } }
        #expect(GPUFault.count == before + 1)
        try await SerialStream(commandQueue: try #require(bench.device.makeCommandQueue())).encode { _ in }
    }

    /// `buffer` says it failed, out of memory, whatever it computes.
    private static func fail(_ buffer: MTLCommandBuffer) {
        let base: AnyClass = object_getClass(buffer)!, c: AnyClass = objc_allocateClassPair(base, "SiliCoreFailed_\(UUID().uuidString)", 0)!
        let status: @convention(block) (AnyObject) -> UInt = { _ in MTLCommandBufferStatus.error.rawValue }
        let error: @convention(block) (AnyObject) -> NSError? = { _ in NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.outOfMemory.rawValue)) }
        for (name, block) in [("status", status as Any), ("error", error as Any)] {
            let selector = NSSelectorFromString(name)
            class_addMethod(c, selector, imp_implementationWithBlock(block), method_getTypeEncoding(class_getInstanceMethod(base, selector)!))
        }
        objc_registerClassPair(c)
        object_setClass(buffer, c)
    }

    /// What hearing a buffer adds to one: 4 000 near empty ones, by a queue of Metal's and by one heard, in turn.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["SILICORE_BENCH"] != nil))
    func hearingABufferCosts() throws {
        let device = try #require(MTLCreateSystemDefaultDevice()), bare = try #require(device.makeCommandQueue()), heard = try #require(device.makeCommandQueue())
        _ = BufferTimes.listen(heard)
        let event = try #require(device.makeSharedEvent()), n = 4000
        var value: UInt64 = 0
        func pass(_ queue: MTLCommandQueue) -> Double {
            let start = DispatchTime.now().uptimeNanoseconds
            var last: MTLCommandBuffer?
            for _ in 0..<n {
                autoreleasepool {
                    let b = queue.makeCommandBufferWithUnretainedReferences()!
                    value += 1
                    b.encodeSignalEvent(event, value: value)
                    b.commit()
                    last = b
                }
            }
            last!.waitUntilCompleted()
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e3 / Double(n)
        }
        _ = (pass(bare), pass(heard))
        let both = (0..<5).map { _ in (pass(bare), pass(heard)) }
        let added = both.map { $1 - $0 }.sorted()
        for (b, h) in both { print(String(format: "a buffer: bare %.2f µs, heard %.2f µs", b, h)) }
        print(String(format: "hearing a buffer adds %.2f µs (%.2f to %.2f)", added[2], added[0], added[4]))
    }

    /// Buffers made and never committed, their calls' times not read yet: the queue still makes the next one. It has 64 at
    /// once at most; the times once held each, and a block's format measured under the trace stopped there for ever.
    @Test(.enabled(if: metalEnabled))
    func buffersNeverCommittedLeaveTheirQueueFree() throws {
        let queue = try #require(MTLCreateSystemDefaultDevice()?.makeCommandQueue()), heard = BufferTimes.listen(queue)
        let times = (0..<200).map { _ in BufferTimes() }, ended = DispatchSemaphore(value: 0)
        // On a thread of its own: Metal's wait for a buffer cannot be cancelled.
        Thread.detachNewThread {
            for t in times { autoreleasepool { heard.during(t) { _ = queue.makeCommandBuffer() } } }
            ended.signal()
        }
        #expect(ended.wait(timeout: .now() + 10) == .success, "the queue has no buffer left")
    }
}
