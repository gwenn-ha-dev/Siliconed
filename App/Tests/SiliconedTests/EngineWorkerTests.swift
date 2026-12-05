import Darwin
import Foundation
import XCTest
@testable import Siliconed

/// **The engine lives in its own process** (`silicore-worker`): the app asks it, never plans a session itself, and what
/// crosses the pipe comes back as it left — a render's images bit for bit.
final class EngineWorkerTests: XCTestCase {
    private static let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("../../Sources").standardizedFileURL

    /// The app's code runs no engine: no session planned, no render or writer run in its process, no ledger read, no
    /// guard armed — all of it is the worker's (`EngineWorker`). Comments may name them.
    func testTheAppRunsNoEngine() throws {
        let pattern = #"\bimport\s+SiliCore\b|\bSessionPlan\b|\bCoreAI\.(plan|once|under)\b|\bEngine\(\)|\bLedger\b|\bStageLedger\b"#
            + #"|\bPromptWriter\(|\.renderBatch\(|\.renderBatchInTurn\(|\.traits\.render\b|MemoryBudget\.machineCeiling|Engine\.measuringThisMac"#
            + #"|\bQwen3VLGenerator\b|\bRenderCache\b"#
        let regex = try NSRegularExpression(pattern: pattern)
        let root = Self.sources.appendingPathComponent("SiliconedApp")
        let files = (FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? [])
            .filter { $0.pathExtension == "swift" }
        XCTAssertGreaterThan(files.count, 50)
        var hits: [String] = []
        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            for (i, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
                let code = String(line.range(of: "//").map { line[..<$0.lowerBound] } ?? line[...])
                if let m = regex.firstMatch(in: code, range: NSRange(code.startIndex..., in: code)) {
                    hits.append("\(file.lastPathComponent):\(i + 1): \((code as NSString).substring(with: m.range))")
                }
            }
        }
        XCTAssertTrue(hits.isEmpty, hits.joined(separator: "\n"))
    }

    private func image(_ w: Int, _ h: Int, alpha: Bool, seed: Float) -> ImageRGB {
        let pixels = (0..<(3 * w * h)).map { Float($0 % 97) / 48 - 1 + seed * 1e-7 }
        let rgba: [UInt8]? = alpha ? (0..<(4 * w * h)).map { UInt8($0 % 251) } : nil
        return ImageRGB(pixels: pixels, height: h, width: w, rgba: rgba)
    }

    /// **Calls and replies through a real pipe**: written by `WorkerPipe`, read back by `WorkerInbox` in pieces of any
    /// size, each message with the blobs it names, whole.
    private func through<M: Encodable & Sendable, R: Decodable>(_ message: M, blobs: [(UInt32, Data)], as: R.Type,
                                                     names: (R) -> [UInt32]) throws -> (R, [UInt32: Data]) {
        var fds: [Int32] = [0, 0]
        XCTAssertEqual(pipe(&fds), 0)
        defer { close(fds[0]) }
        let (writeEnd, writer) = (fds[1], WorkerPipe(fd: fds[1]))
        let thread = Thread { writer.send(message, blobs: blobs); close(writeEnd) }
        thread.start()
        var inbox = WorkerInbox()
        var buffer = [UInt8](repeating: 0, count: 7919)   // a prime: frames cut anywhere
        var messages: [Data] = []
        while true {
            let n = read(fds[0], &buffer, buffer.count)
            guard n > 0 else { break }
            messages += try inbox.receive(Data(buffer[0..<n]))
        }
        XCTAssertEqual(messages.count, 1)
        let reply = try JSONDecoder().decode(R.self, from: messages[0])
        return (reply, inbox.take(names(reply)))
    }

    func testARenderOrderComesBackAsItLeft() throws {
        var request = Request("a lighthouse, {dawn|dusk}", width: 64, height: 48, seed: 7, steps: 6,
                              loras: [LoRAEntry("/a/flat.safetensors", strength: 0.8)],
                              image: image(64, 48, alpha: false, seed: 1), strength: 0.55, previews: true)
        request.references = [image(32, 40, alpha: true, seed: 2), image(16, 16, alpha: false, seed: 3)]
        request.solver = .dpmpp2m
        request.variations = [Variation(seed: 9, strength: 0.25)]
        request.rewrite = "Write it out."
        request.videoFormat = .proRes
        request.workaround = true
        let library = Library(root: URL(fileURLWithPath: "/tmp/models"), local: URL(fileURLWithPath: "/tmp/mac"))
        let (order, blobs) = RenderOrder.of(request, cells: [Request.Cell(seed: 7), Request.Cell(seed: 8, solver: .unipc, strength: 0.4)], model: "some-model", library: library,
                                            neuralEngine: true, firstBlob: 40)
        XCTAssertEqual(blobs.map(\.0), [40, 41, 42])
        let (call, received) = try through(WorkerCall.render(id: 3, order), blobs: blobs, as: WorkerCall.self) {
            if case .render(_, let o) = $0 { return o.blobs }
            return []
        }
        guard case let .render(id, back) = call else { return XCTFail("\(call)") }
        XCTAssertEqual(id, 3)
        XCTAssertEqual(back, order)
        XCTAssertEqual(back.cells, [Request.Cell(seed: 7), Request.Cell(seed: 8, solver: .unipc, strength: 0.4)])
        XCTAssertEqual(back.library.library.root, library.root)
        XCTAssertEqual(back.library.library.local, library.local)
        XCTAssertTrue(back.neuralEngine)
        let again = try back.request(received)
        XCTAssertEqual(again, request)
    }

    /// **A render's key is what it compiles** (`RenderOrder.preparationKey`, `WorkerServer`'s prepared keys): the form's
    /// preparation (no seed, no steps) and its render (cells, steps, a solver, previews, other blob numbers) share it;
    /// another prompt, size, LoRA, image size, Neural Engine switch or version of the model does not.
    func testAPreparationKeyIsWhatARenderCompiles() throws {
        let library = Library(root: URL(fileURLWithPath: "/tmp/models"), local: URL(fileURLWithPath: "/tmp/mac"))
        let compact = WeightFormats(dit: .int8, text: .int8, vae: .bf16), standard = WeightFormats(dit: .bf16, text: .bf16, vae: .bf16)
        func key(_ request: Request, cells: [Request.Cell] = [], neuralEngine: Bool = true, formats: WeightFormats? = nil, firstBlob: UInt32 = 1) -> String {
            RenderOrder.of(request, cells: cells, model: "some-model", library: library, neuralEngine: neuralEngine, firstBlob: firstBlob)
                .order.preparationKey(formats ?? compact)
        }
        let loras = [LoRAEntry("/a/flat.safetensors", strength: 0.8)]
        let form = Request("a lighthouse", width: 64, height: 48, loras: loras, image: image(64, 48, alpha: false, seed: 1), strength: 0.55)
        var render = Request("a lighthouse", width: 64, height: 48, seed: 7, steps: 8, loras: loras, image: image(64, 48, alpha: false, seed: 1),
                             strength: 0.4, previews: true)
        render.solver = .dpmpp2m
        let prepared = key(form)
        XCTAssertEqual(key(render, cells: [Request.Cell(seed: 7), Request.Cell(seed: 8, solver: .unipc, strength: 0.3)], firstBlob: 40), prepared)
        var other = form
        other.prompt = "a lighthouse at dusk, rain on the glass"
        XCTAssertNotEqual(key(other), prepared)
        other = form
        other.width = 128
        XCTAssertNotEqual(key(other), prepared)
        other = form
        other.loras = []
        XCTAssertNotEqual(key(other), prepared)
        other = form
        other.image = image(32, 48, alpha: false, seed: 1)
        XCTAssertNotEqual(key(other), prepared)
        XCTAssertNotEqual(key(form, neuralEngine: false), prepared)
        XCTAssertNotEqual(key(form, formats: standard), prepared)
    }

    /// **A key is ready once its every piece ran** (`PreparationQueue`): its last piece ended, the pieces a format
    /// measured gave counted among them; not when a piece failed, nor when the form's next preparation dropped the rest
    /// of it (a render of the first prompt again would compile), nor when an erasure came while it ran.
    func testAKeyIsReadyOnceItsEveryPieceRan() throws {
        typealias Queue = PreparationQueue<String>
        func queue() -> Queue { Queue(ordered: { $0 }) }
        func run(_ q: inout Queue, gives: [String: [String]] = [:], failing: Set<String> = []) {
            while let (next, _, form) = q.take() {
                q.ended(next, form: form, more: gives[next.piece] ?? [], failed: failing.contains(next.piece))
            }
        }
        var q = queue()
        q.plan([.init(pieces: ["text", "dit"], key: "a", model: "m", version: "v", width: 64, height: 64)], background: false)
        q.plan([.init(pieces: ["text", "dit", "decoder"], key: "b", model: "m", version: "v", width: 128, height: 128)], background: true)
        run(&q, gives: ["dit": ["dit-int8", "dit-f16"]])
        XCTAssertTrue(q.isReady("a"))
        XCTAssertTrue(q.isReady("b"))

        q = queue()
        q.plan([.init(pieces: ["text", "dit"], key: "a", model: "m", version: "v", width: 64, height: 64)], background: false)
        run(&q, failing: ["text"])
        XCTAssertFalse(q.isReady("a"))
        q.plan([.init(pieces: ["text", "dit"], key: "a", model: "m", version: "v", width: 64, height: 64)], background: false)
        run(&q)
        XCTAssertTrue(q.isReady("a"), "planned again, it runs whole")

        // The prompt changed while the first piece of the first ran.
        q = queue()
        q.plan([.init(pieces: ["text", "dit", "decoder"], key: "a", model: "m", version: "v", width: 64, height: 64)], background: false)
        var (first, _, form) = try XCTUnwrap(q.take())
        q.plan([.init(pieces: ["text 2", "dit"], key: "c", model: "m", version: "v", width: 64, height: 64)], background: false)
        q.ended(first, form: form, more: [], failed: false)
        run(&q)
        XCTAssertFalse(q.isReady("a"))
        XCTAssertTrue(q.isReady("c"))

        // An erasure while a key ran: its pieces before are gone.
        q = queue()
        q.plan([.init(pieces: ["text", "dit"], key: "a", model: "m", version: "v", width: 64, height: 64)], background: true)
        (first, _, form) = try XCTUnwrap(q.take())
        q.ended(first, form: form, more: [], failed: false)
        q.erase()
        run(&q)
        XCTAssertFalse(q.isReady("a"))
        q.plan([.init(pieces: ["text", "dit"], key: "a", model: "m", version: "v", width: 64, height: 64)], background: true)
        run(&q)
        XCTAssertTrue(q.isReady("a"))
        q.erase()
        XCTAssertFalse(q.isReady("a"))

        // The form's renders, its own then its workaround's: queued in that order, each ready once its own pieces ran;
        // the form's next preparation drops both.
        q = queue()
        q.plan([.init(pieces: ["text", "dit"], key: "a", model: "m", version: "v", width: 64, height: 64),
                .init(pieces: ["text w", "dit w"], key: "w", model: "m", version: "v", width: 64, height: 64)], background: false)
        var order: [String] = []
        for _ in 0..<2 {
            let (next, _, form) = try XCTUnwrap(q.take())
            order.append(next.piece)
            q.ended(next, form: form, more: [], failed: false)
        }
        XCTAssertEqual(order, ["text", "dit"])
        XCTAssertTrue(q.isReady("a"))
        XCTAssertFalse(q.isReady("w"))
        q.plan([.init(pieces: ["text 2"], key: "b", model: "m", version: "v", width: 64, height: 64)], background: false)
        run(&q)
        XCTAssertFalse(q.isReady("w"), "dropped by the form's next preparation")
        XCTAssertTrue(q.isReady("b"))
    }

    /// **A model is said prepared once its background preparation ran whole** (`PreparationQueue.ended`): not when a
    /// piece failed, nor when an erasure came while it ran — marked, it was never prepared again; planned again, it is.
    func testAModelIsPreparedOnceItsBackgroundRanWhole() {
        typealias Queue = PreparationQueue<String>
        func run(_ q: inout Queue, failing: Set<String> = [], erase: String? = nil) -> [String] {
            var said: [String] = []
            while let (next, _, form) = q.take() {
                if next.piece == erase { q.erase() }
                if q.ended(next, form: form, more: [], failed: failing.contains(next.piece)) { said.append(next.model) }
            }
            return said
        }
        func plan(_ q: inout Queue) {
            q.plan([.init(pieces: ["text", "dit"], key: "a", model: "m", version: "v", width: 64, height: 64),
                    .init(pieces: ["text n", "dit n"], key: "b", model: "n", version: "v", width: 64, height: 64)], background: true)
        }
        var q = Queue(ordered: { $0 })
        plan(&q)
        XCTAssertEqual(run(&q), ["m", "n"])
        plan(&q)
        XCTAssertEqual(run(&q, failing: ["text"]), ["n"])
        plan(&q)
        XCTAssertEqual(run(&q, erase: "text"), [], "an erasure while m's first piece ran: every piece queued before it prepares nothing")
        plan(&q)
        XCTAssertEqual(run(&q), ["m", "n"], "planned again, both whole")
        q.plan([.init(pieces: ["text"], key: "a", model: "m", version: "v", width: 64, height: 64)], background: false)
        XCTAssertEqual(run(&q), [], "the form's preparation says no model")
    }

    /// **The form's renders, to prepare** (`Request.formRenders`): its own alone, or its own then the same with the
    /// family's workaround, where the form offers it.
    func testTheFormPreparesItsWorkaroundAfterItsOwn() {
        let request = Request("a lighthouse", width: 64, height: 48)
        XCTAssertEqual(request.formRenders(offeringWorkaround: false), [request])
        let both = request.formRenders(offeringWorkaround: true)
        XCTAssertEqual(both.map(\.workaround), [false, true])
        var back = both[1]
        back.workaround = false
        XCTAssertEqual(back, request, "the workaround's render differs by its switch alone")
    }

    /// **A preparation's order** (`WorkerCall.prepare`): its request and its images as a render's, no seed, whether it
    /// goes after the form's; and the compilation it tells outside any call (`WorkerReply.preparing`).
    func testAPreparationComesBackAsItLeft() throws {
        var request = Request("a lighthouse", width: 64, height: 48, loras: [LoRAEntry("/a/flat.safetensors", strength: 0.8)],
                              image: image(64, 48, alpha: false, seed: 1), strength: 0.55)
        request.references = [image(32, 40, alpha: true, seed: 2)]
        let library = Library(root: URL(fileURLWithPath: "/tmp/models"), local: URL(fileURLWithPath: "/tmp/mac"))
        let (order, blobs) = RenderOrder.of(request, cells: [], model: "some-model", library: library, neuralEngine: true, firstBlob: 7)
        for background in [false, true] {
            var workaround = Request("a lighthouse", width: 64, height: 48)
            workaround.workaround = true
            let (second, more) = RenderOrder.of(workaround, cells: [], model: "some-model", library: library, neuralEngine: true, firstBlob: 7 + UInt32(blobs.count))
            let (call, received) = try through(WorkerCall.prepare(id: 4, [order, second], background: background), blobs: blobs + more, as: WorkerCall.self) {
                if case .prepare(_, let o, _) = $0 { return o.flatMap(\.blobs) }
                return []
            }
            guard case let .prepare(id, back, later) = call else { return XCTFail("\(call)") }
            XCTAssertEqual(id, 4)
            XCTAssertEqual(later, background)
            XCTAssertEqual(back, [order, second])
            XCTAssertEqual(try back[0].request(received), request)
            XCTAssertEqual(try back[1].request(received), workaround)
        }
        for told in [WorkerPreparation(model: "anima", width: 1024, height: 768, at: 12, of: 133, next: ["z-image", "krea2"]), nil] {
            let back = try WireJSON.decode(WorkerReply.self, from: WireJSON.encode(WorkerReply.preparing(told)))
            guard case .preparing(let c) = back else { return XCTFail("\(back)") }
            XCTAssertEqual(c, told)
        }
        let prepared = try WireJSON.decode(WorkerReply.self, from: WireJSON.encode(WorkerReply.prepared(model: "anima", version: "int8/bf16/bf16")))
        guard case let .prepared(model, version) = prepared, model == "anima", version == "int8/bf16/bf16" else { return XCTFail("\(prepared)") }
    }

    func testEveryEventComesBackAsItLeft() throws {
        let rendered = Engine.Render(
            model: "m", prompt: "p", seed: 42, steps: 8, loras: [LoRAEntry("x.safetensors", strength: 0.5)],
            image: image(24, 16, alpha: false, seed: 4), evaluations: 8, strength: 0.6, startStep: 2, startSigma: 0.7,
            timings: { var t = Engine.Timings(); t.text = 1.25; t.denoising = 3.5; t.total = 5; return t }(),
            footprints: { var f = Engine.Footprints(); var h = Engine.Held(stage: .denoising); h.held = 7; h.ring = 2
                h.cycles = [Engine.Cycle(rows: 2560, shareable: 4096, unit: 512, seconds: 8.39, tflops: 6.1, neuralEngine: 3.4, gpu: 4.2),
                            Engine.Cycle(rows: 0, shareable: 4096, unit: 512, zero: true, seconds: 9.1, tflops: 5.6)]
                f.stages = [h]; f.neuralEngine = 0.25; return f }(),
            tokens: 12, typed: "a lighthouse", solver: .dpmpp2m, workaround: true, variations: [Variation(seed: 1, strength: 0.5)], modelName: "M",
            isImportedModel: true, loraOrigins: [.init(name: "x", sha256: "ab")])
        // Every field of a stage's held filled: its cycles' occupancy, its work, its traces and their runs.
        var held = Engine.Held(stage: .denoising)
        (held.held, held.counted, held.budget, held.process, held.ring) = (1 << 30, 3 << 29, 12 << 30, 5 << 30, 2)
        (held.groups, held.kept, held.compilation, held.compiling, held.neuralEngine) = (30, 12, 4.5, true, 0.375)
        var occupancy = Engine.Occupancy(seconds: 2.25, ane: 1.5, gpu: 2)
        (occupancy.aneIdle.acrossAlone, occupancy.aneIdle.atGroups, occupancy.aneIdle.between, occupancy.aneIdle.outside) = (0.25, 0.125, 0.0625, 0.5)
        (occupancy.gpuIdle.between, occupancy.copyWait, occupancy.unread) = (0.03125, 0.015625, 3)
        occupancy.steps = [.init(unit: "ane", name: "ffn", calls: 30, rows: 61_440, seconds: 1.25, tflops: 7.5),
                           .init(unit: "alone", name: "heads", calls: 30, rows: 0, seconds: 0.5, tflops: 2.25)]
        held.cycles = [Engine.Cycle(rows: 2560, shareable: 4096, unit: 512, seconds: 2.25, tflops: 6.1, neuralEngine: 3.4, gpu: 4.2,
                                    end: 3.5, occupancy: occupancy),
                       Engine.Cycle(rows: 0, shareable: 4096, unit: 512, zero: true, seconds: 2.5, tflops: 5.6, end: 6)]
        held.work = [Engine.Work(tflops: 5.75, seconds: 4.75, end: 6, aneFraction: 0.25), Engine.Work(tflops: 1, seconds: 0.5)]
        var trace = Engine.StageTrace(name: "dit")
        (trace.opened, trace.closed) = (0.75, 6.25)
        trace.opening = [.init(name: "arena", seconds: 0.01), .init(name: "functions", seconds: 0.125)]
        trace.closing = [.init(name: "let go", seconds: 0.002)]
        trace.runs = [occupancy]
        held.traces = [trace, Engine.StageTrace(name: "decoder")]
        let events: [Engine.Event] = [
            .start(Engine.Plan(images: [DenoisingPlan(startStep: 2, startSigma: 0.7, evaluations: 6), DenoisingPlan(startStep: 3, startSigma: 0.6, evaluations: 5)], stages: [.text, .image, .denoising, .decoding])),
            .stage(.denoising, image: 1),
            .stage(.writing, image: 0),
            .written("A lighthouse at dawn, seen from the shore."),
            .text(tokens: 12, tokenizer: 0.01, encoder: 0.99, cached: true),
            .encoding(seconds: 0.3),
            .step(image: 1, index: 3, total: 6, sigma: 0.123456789, seconds: 1.5, latentGridHeight: 2, latentGridWidth: 3),
            .preview(Engine.Preview(image: 0, index: 1, total: 6, height: 2, width: 3, rgba: (0..<24).map { UInt8($0 * 10) })),
            .decoding(seconds: 0.4),
            .image(index: 1, rendered),
            .image(index: 2, { var r = rendered
                r.movie = Movie.File(data: Data((0..<301).map { UInt8($0 % 251) }), frames: 22, framesPerSecond: 24, format: .proRes,
                                     sound: Data((0..<97).map { UInt8($0 * 3 % 256) }))
                return r }()),
            .image(index: 3, { var r = rendered
                r.movie = Movie.File(data: Data(repeating: 7, count: 64), frames: 5, framesPerSecond: 24, format: .h264, sound: nil)
                return r }()),
            .warning("a fallback"),
            .held([held]),
            .series(Engine.MachineSeries(memory: [.init(index: 2, low: 1 << 30, high: 2 << 30)], compute: [.init(index: 2, ane: 1e9, gpu: 3e9)],
                                         marks: [.init(stage: .text, at: 0.25)])),
        ]
        for (n, event) in events.enumerated() {
            let (wire, blob) = WorkerEvent.of(event, blob: UInt32(100 + n))
            let (reply, blobs) = try through(WorkerReply.event(id: 9, wire), blobs: blob.map { [(wire.blob!, $0)] } ?? [],
                                             as: WorkerReply.self) {
                if case .event(_, let e) = $0 { return e.blob.map { [$0] } ?? [] }
                return []
            }
            guard case let .event(id, back) = reply else { return XCTFail("\(reply)") }
            XCTAssertEqual(id, 9)
            XCTAssertEqual("\(try back.event(blobs))", "\(event)", "event \(n)")
            if case .held(let sent) = event, case .held(let came) = try back.event(blobs) { XCTAssertEqual(came, sent) }
            if case .image(_, let r) = try back.event(blobs) {
                // Bit for bit: the app makes the PNG from these floats.
                XCTAssertEqual(r.image, rendered.image)
                XCTAssertEqual(try r.png(), try rendered.png())
                // A video's movie and its WAV after the image's pixels, each its own bytes again.
                if case .image(_, let sent) = event { XCTAssertEqual(r.movie, sent.movie) }
            }
        }
    }

    func testFailuresAndTheWritersEventsCross() throws {
        let failures: [WorkerFailure] = [
            .engine(.insufficientMemory(needed: 9 << 30, budget: 4 << 30)),
            .engine(.engineStopped(budget: 4 << 30, detail: "held")),
            .writer(.promptTooLong(tokens: 3000, limit: 2048)),
            .writer(.notInstalled),
        ]
        for f in failures {
            let back = try WireJSON.decode(WorkerReply.self, from: WireJSON.encode(WorkerReply.failed(id: 1, f)))
            guard case .failed(1, let g) = back else { return XCTFail("\(back)") }
            XCTAssertEqual(g, f)
        }
        XCTAssertEqual(WorkerFailure(PromptWriter.Failure.notInstalled), .writer(.notInstalled))
        XCTAssertEqual(WorkerFailure(CancellationError()), .engine(.cancelled))
        for e: PromptWriter.Event in [.loading(0.5), .text("so far"), .finished(text: "all", tokens: 3), .cancelled] {
            let back = try WireJSON.decode(WorkerReply.self, from: WireJSON.encode(WorkerReply.written(id: 2, e)))
            guard case .written(2, let f) = back else { return XCTFail("\(back)") }
            XCTAssertEqual(f, e)
        }
    }

    /// A float that is not finite crosses the wire as itself (the default encoder refused it, and the message was
    /// dropped); a message without one is the default encoder's JSON. Compared as JSON values, not bytes: two encodings
    /// of one value may order its keys differently (failed 1 run in 3 as bytes, 21/11).
    func testWireCarriesFloatsThatAreNotFinite() throws {
        let back = try WireJSON.decode([Double].self, from: WireJSON.encode([Double.nan, .infinity, -.infinity, 1.5]))
        XCTAssertTrue(back[0].isNaN)
        XCTAssertEqual(Array(back.dropFirst()), [.infinity, -.infinity, 1.5])
        let reply = WorkerReply.written(id: 3, .loading(0.25))
        func value(_ data: Data) throws -> NSObject { try JSONSerialization.jsonObject(with: data) as! NSObject }
        XCTAssertEqual(try value(WireJSON.encode(reply)), try value(JSONEncoder().encode(reply)))
    }

    // MARK: - A worker that does not answer as it should

    private func folder() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("engine-worker-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    /// **A stand-in for `silicore-worker`**: `/bin/sh` running `script`, `$0` a file holding a hello of `version` as the
    /// worker writes it.
    private func standIn(hello version: Int, _ script: String, silence: TimeInterval = EngineWorker.silence) throws -> EngineWorker {
        let hello = try folder().appendingPathComponent("hello")
        try Frame(kind: .message, payload: JSONEncoder().encode(WorkerHello(protocolVersion: version))).bytes.write(to: hello)
        return EngineWorker(executable: URL(fileURLWithPath: "/bin/sh"), arguments: ["-c", script, hello.path], silence: silence)
    }

    /// What a call ends with: its error, `nil` when it finished.
    private func ending(_ worker: EngineWorker) async throws -> Error? {
        let library = Library(root: try folder())
        do {
            for try await _ in worker.write(rewrite: "a lighthouse", instruction: "shorter", library: library) {}
            return nil
        } catch { return error }
    }

    /// A worker of another protocol is refused before any call: the call fails with the mismatch, both versions said.
    func testAWorkerOfAnotherBuildIsRefused() async throws {
        let worker = try standIn(hello: WorkerHello.version + 1, #"cat "$0"; exec cat >/dev/null"#)
        let error = try await ending(worker)
        XCTAssertEqual(error as? EngineError, .engineMismatch(app: WorkerHello.version, engine: WorkerHello.version + 1))
        // A worker from before the hello: its first message is no hello.
        let older = EngineWorker(executable: URL(fileURLWithPath: "/bin/sh"), arguments: ["-c", #"printf '\000\000\000\000\000\002{}'; exec cat >/dev/null"#])
        let olderError = try await ending(older)
        XCTAssertEqual(olderError as? EngineError, .engineMismatch(app: WorkerHello.version, engine: nil))
    }

    /// The worker refuses an app of another protocol: it says its own version first, then exits (status 66) on the
    /// app's hello. The real `silicore-worker`, built beside the tests.
    func testTheWorkerRefusesAnAppOfAnotherBuild() throws {
        let url = Bundle(for: Self.self).bundleURL.deletingLastPathComponent().appendingPathComponent("silicore-worker")
        guard FileManager.default.isExecutableFile(atPath: url.path) else { throw XCTSkip("no silicore-worker at \(url.path)") }
        let process = Process(), input = Pipe(), output = Pipe(), errors = Pipe()
        process.executableURL = url
        process.standardInput = input; process.standardOutput = output; process.standardError = errors
        try process.run()
        let theirs = Frame(kind: .message, payload: try JSONEncoder().encode(WorkerHello(protocolVersion: WorkerHello.version + 1)))
        try input.fileHandleForWriting.write(contentsOf: theirs.bytes)
        let out = try output.fileHandleForReading.readToEnd() ?? Data()
        let said = String(decoding: try errors.fileHandleForReading.readToEnd() ?? Data(), as: UTF8.self)
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 66, said)
        XCTAssertTrue(said.contains("refused"), said)
        var reader = FrameReader()
        reader.append(out)
        let first = try XCTUnwrap(try reader.next())
        XCTAssertEqual(first.kind, .message)
        XCTAssertEqual(WorkerHello.version(of: first.payload), WorkerHello.version)
    }

    /// The app and its worker of the same build talk: a writer's gesture in an empty library fails as the writer says.
    /// Then, idle past its silence, the worker lives on: its clock runs only with a call in hand.
    ///
    /// The silence covers Core AI's first call: the worker's queue begins with it (`WorkerServer.witness`), ahead of the
    /// call, and it took 1.36 s on its own on the M1 Pro (26/11) — a silence of 1 s killed the worker before it answered.
    func testTheWorkerOfThisBuildAnswers() async throws {
        let url = Bundle(for: Self.self).bundleURL.deletingLastPathComponent().appendingPathComponent("silicore-worker")
        guard FileManager.default.isExecutableFile(atPath: url.path) else { throw XCTSkip("no silicore-worker at \(url.path)") }
        let silence: TimeInterval = 5
        let worker = EngineWorker(executable: url, silence: silence)
        defer { worker.stop() }
        let error = try await ending(worker)
        XCTAssertEqual(error as? PromptWriter.Failure, .notInstalled, "\(String(describing: error))")
        let pid = try XCTUnwrap(worker.pid)
        try await Task.sleep(for: .seconds(silence + 1))
        XCTAssertEqual(worker.pid, pid)
    }

    /// **A worker that says nothing**, a call in hand, is killed past its silence: the call fails with it, and the next
    /// call starts another worker.
    func testASilentWorkerIsStopped() async throws {
        let worker = try standIn(hello: WorkerHello.version, #"cat "$0"; exec cat >/dev/null"#, silence: 0.4)
        let start = Date()
        let error = try await ending(worker)
        XCTAssertEqual(error as? EngineError, .engineSilent(seconds: 0))
        XCTAssertLessThan(Date().timeIntervalSince(start), 5)
        XCTAssertNil(worker.pid, "killed")
        // Another worker for the next call, watched the same.
        let again = try await ending(worker)
        XCTAssertEqual(again as? EngineError, .engineSilent(seconds: 0))
    }

    /// **The fuse's last line reaches the app**: still on its way on the standard error when the worker's end is seen,
    /// it says the stop was past B, not a crash. Here it comes 0.3 s late, written by a child of the stand-in that
    /// holds its standard error (its standard output closed): the app reads that pipe to its end before saying why.
    func testTheFusesLastLineIsDelivered() async throws {
        let script = #"cat "$0"; (exec 1>&-; sleep 0.3; echo "SiliCore: the footprint 9.0 MiB past 1.0 MiB: stopped" >&2) & exit 3"#
        let worker = try standIn(hello: WorkerHello.version, script)
        let error = try await ending(worker)
        guard case let .engineStopped(budget?, detail)? = error as? EngineError else { return XCTFail("\(String(describing: error))") }
        XCTAssertEqual(budget, MemoryBudget.budget)
        XCTAssertTrue(detail.contains("past 1.0 MiB"), detail)
    }

    // MARK: - A decoding the fuse stopped

    /// **The latents a render keeps between its DiT and its decoder** come back as they left, bit for bit, and each
    /// image leaves the file once handed over. Four latents of 1 MiB (16 × 128 × 128, a 1024² image) are timed.
    func testKeptLatentsComeBackAndLeaveOneByOne() throws {
        let url = try folder().appendingPathComponent("1.latents")
        var t = Engine.Timings(); t.text = 1.5; t.denoising = 60
        let images = (0..<4).map { n in
            KeptLatents.Image(index: n, latent: (0..<(16 * 128 * 128)).map { Float($0 % 977) * 1e-3 - 0.4 + Float(n) }, timings: t, elapsed: 61.5 + Double(n))
        }
        var kept = KeptLatents(tokens: 12, images: images + [KeptLatents.Image(index: 4, latent: [.nan, .infinity, -0.0], timings: t, elapsed: 1)])
        let start = Date()
        try kept.write(to: url)
        let wrote = Date().timeIntervalSince(start)
        let back = try XCTUnwrap(KeptLatents.read(url))
        let read = Date().timeIntervalSince(start) - wrote
        print(String(format: "kept latents: written in %.2f ms, read back in %.2f ms", wrote * 1e3, read * 1e3))
        XCTAssertEqual(back.tokens, 12)
        XCTAssertEqual(Array(back.images.prefix(4)), images)
        XCTAssertEqual(back.images[4].latent.map(\.bitPattern), [Float.nan, .infinity, -0.0].map(\.bitPattern))
        kept.hand(0, to: url)
        kept.hand(4, to: url)
        let left = try XCTUnwrap(KeptLatents.read(url))
        XCTAssertEqual(left.images.map(\.index), [1, 2, 3])
        XCTAssertEqual(left.handed, 2)
        try Data("not latents".utf8).write(to: url)
        XCTAssertNil(KeptLatents.read(url))
    }

    /// A stand-in worker for renders: its hello, then — when the call's latents are kept (`$1`) — the replies of
    /// `replies` (`$2`) and silence; else the latents `$3` laid as the call's (its DiT done) and the fuse's words, exit 3.
    private func renderStandIn(_ folder: URL, replies: [(WorkerReply, [(UInt32, Data)])], latents: KeptLatents?, always fuse: Bool = false) throws -> (EngineWorker, URL) {
        let hello = folder.appendingPathComponent("hello"), answers = folder.appendingPathComponent("replies")
        let given = folder.appendingPathComponent("given"), kept = folder.appendingPathComponent("latents")
        try Frame(kind: .message, payload: JSONEncoder().encode(WorkerHello())).bytes.write(to: hello)
        FileManager.default.createFile(atPath: answers.path, contents: nil)
        let handle = try FileHandle(forWritingTo: answers)
        let pipe = WorkerPipe(fd: handle.fileDescriptor)
        for (r, blobs) in replies { _ = pipe.send(r, blobs: blobs) }
        try handle.close()
        if let latents { try latents.write(to: given) }
        let call = kept.appendingPathComponent("1.latents").path
        let script = #"echo run >> "$3.runs"; "# + (fuse ? "" : #"if [ -e "$1" ]; then cat "$0" "$2"; exec cat >/dev/null; fi; "#)
            + #"cat "$0"; [ -e "$3" ] && cp "$3" "$1"; echo "SiliCore: the footprint 10244.5 MiB past 10240.0 MiB: stopped, under a decoder" >&2; exit 3"#
        let worker = EngineWorker(executable: URL(fileURLWithPath: "/bin/sh"), arguments: ["-c", script, hello.path, call, answers.path, given.path],
                                  latents: kept)
        return (worker, URL(fileURLWithPath: call))
    }

    /// The workers the stand-in started.
    private func runs(_ folder: URL) -> Int {
        ((try? String(contentsOf: folder.appendingPathComponent("given.runs"), encoding: .utf8)) ?? "").split(separator: "\n").count
    }

    private func events(_ worker: EngineWorker, _ folder: URL) async -> (events: [Engine.Event], error: Error?) {
        var seen: [Engine.Event] = []
        do {
            for try await e in worker.render(Request("a lighthouse", width: 64, height: 64), cells: [Request.Cell(seed: 1)], model: "m", library: Library(root: folder)) {
                seen.append(e)
            }
            return (seen, nil)
        } catch { return (seen, error) }
    }

    private var rendered: Engine.Render {
        Engine.Render(model: "m", prompt: "a lighthouse", seed: 1, steps: 8, loras: [], image: ImageRGB(pixels: [Float](repeating: 0.5, count: 3 * 8 * 8), height: 8, width: 8),
                      evaluations: 8, startStep: 0, startSigma: 1, timings: Engine.Timings(), footprints: Engine.Footprints(), tokens: 3,
                      solver: .euler, variations: [], modelName: "M", isImportedModel: false)
    }

    /// **The guarantee**: a worker the fuse stopped once its DiT was done hands the call to the next worker, which
    /// decodes the latents kept: the image is delivered, the call ends without error, and its latents are gone.
    func testADecodingTheFuseStoppedIsDecodedByTheNextWorker() async throws {
        let folder = try folder()
        let (wire, data) = WorkerEvent.of(.image(index: 0, rendered), blob: 900)
        let latents = KeptLatents(tokens: 3, images: [KeptLatents.Image(index: 0, latent: [0.25], timings: Engine.Timings(), elapsed: 60)])
        let (worker, kept) = try renderStandIn(folder, replies: [(.event(id: 1, .decoding(seconds: 0.5)), []), (.event(id: 1, wire), [(900, data!)]), (.finished(id: 1), [])],
                                             latents: latents)
        defer { worker.stop() }
        let (seen, error) = await events(worker, folder)
        XCTAssertNil(error, "\(String(describing: error))")
        XCTAssertEqual(seen.count, 2)
        guard case .image(0, let r)? = seen.last else { return XCTFail("\(seen)") }
        XCTAssertEqual(r.seed, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: kept.path), "the latents removed with the call")
        XCTAssertEqual(runs(folder), 2)
    }

    /// Stopped before its DiT was done (no latents kept), the call fails with the fuse, as before: nothing is run again.
    func testAStopBeforeTheLatentsFailsTheCall() async throws {
        let folder = try folder()
        let (worker, _) = try renderStandIn(folder, replies: [(.finished(id: 1), [])], latents: nil)
        defer { worker.stop() }
        let (_, error) = await events(worker, folder)
        guard case .engineStopped(_?, let detail)? = error as? EngineError else { return XCTFail("\(String(describing: error))") }
        XCTAssertTrue(detail.contains("past 10240.0 MiB"), detail)
        XCTAssertEqual(runs(folder), 1)
    }

    /// Handed on once: a decoding the fuse stops again fails the call, its latents removed.
    func testADecodingStoppedTwiceFailsTheCall() async throws {
        let folder = try folder()
        let latents = KeptLatents(tokens: 3, images: [KeptLatents.Image(index: 0, latent: [0.25], timings: Engine.Timings(), elapsed: 60)])
        let (worker, kept) = try renderStandIn(folder, replies: [], latents: latents, always: true)
        defer { worker.stop() }
        let (_, error) = await events(worker, folder)
        guard case .engineStopped(_?, _)? = error as? EngineError else { return XCTFail("\(String(describing: error))") }
        XCTAssertFalse(FileManager.default.fileExists(atPath: kept.path))
        XCTAssertEqual(runs(folder), 2)
    }
}
