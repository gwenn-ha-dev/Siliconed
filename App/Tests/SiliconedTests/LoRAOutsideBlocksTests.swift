import Accelerate
import CoreAI
import Foundation
import XCTest
@testable import SiliCore
@testable import SiliconedKit

/// **A LoRA on the products outside the DiT's blocks** (Anima's edges; MOSS-Image's edges and its text blocks; H3-Image's
/// modulations and head; FLUX.2 klein's edges and its double blocks): no real LoRA adapts them yet, so a synthetic one does, without weights of a model and without
/// the GPU. Three claims, a family at a time:
///
///   - the file's key lands on its product: the family recognizes the file, one module lands there, the drawn function
///     that reads the weight of that key takes the factors of that product, the weight laid `[in, out]`;
///   - the factors as written are `B` and `A` transposed, to the bit, each column of `down` times a power of two and the
///     row of `up` divided by it: `down · up = (scale · B · A)ᵀ`, exactly;
///   - the function drawn from the graph, run by Core AI on the CPU: `W` with the factors gives what `W + scale · B · A`
///     gives without them. The weights are dyadic, so the merged one is exact in the weight's element; the outputs are
///     compared within a tolerance, the path rounding its change apart from the product (bf16: two roundings, one merged).
///
/// The weights, biases and inputs are drawn from a seed: the files hold shapes alone. The tests run on a
/// cooperative thread: MOSS-Image's DiT is drawn there, its CPU tables evaluated on a stack of their own
/// (`HostInterpreter`), where a recursion once passed the thread's in a debug build.
final class LoRAOutsideBlocksTests: XCTestCase {
    private var root: URL!
    private var assets: [URL] = []

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-lora-outside-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        for url in assets + [root!] { try? FileManager.default.removeItem(at: url) }
    }

    /// A product outside the blocks: the module's name as a LoRA's file writes it, the widths its factors must have.
    private struct Target {
        let key: String, inn: Int, out: Int
        init(_ key: String, _ inn: Int, _ out: Int) { (self.key, self.inn, self.out) = (key, inn, out) }
    }

    func testAnimasEdges() async throws {
        try await check(.anima, sizes: ["height": 32, "width": 32], edges: [
            Target("x_embedder.proj.1", 68, 2048),
            Target("t_embedder.1.linear_1", 2048, 2048),
            Target("t_embedder.1.linear_2", 2048, 6144),
            Target("final_layer.adaln_modulation.1", 2048, 256),
            Target("final_layer.adaln_modulation.2", 256, 4096),
            Target("final_layer.linear", 2048, 64),
        ])
    }

    func testMossImagesEdgesAndTextBlocks() async throws {
        let text = (0..<2).flatMap { b -> [Target] in
            let p = "text_embedder.blocks.\(b)."
            return [Target(p + "qkv", 3072, 9216), Target(p + "proj", 3072, 3072), Target(p + "ffn_up", 3072, 8192),
                    Target(p + "ffn_gate", 3072, 8192), Target(p + "ffn_down", 8192, 3072)]
        }
        try await check(.mossImage, sizes: ["height": 32, "width": 32, "caption": 128], edges: [
            Target("video_embedder", 128, 3072),
            Target("text_embedder.proj", 4096, 3072),
            Target("time_embedding.0", 256, 3072),
            Target("time_embedding.2", 3072, 3072),
            Target("shared_block_modulation", 3072, 18432),
            Target("video_head_modulation", 3072, 6144),
            Target("final_linear_video", 3072, 128),
        ], others: text)
    }

    /// The first and the last block's modulation: each its own factors.
    func testH3ImagesModulationsAndHead() async throws {
        let tags = HostTensor(element: "bool", shape: [48], real: [Double](repeating: 1, count: 48))
        try await check(.h3Image, sizes: ["height": 32, "width": 32, "references": 0, "caption": 48], values: ["tags": tags],
                        metadata: ["ss_base_model_version": "minimax_h3_image"], edges: [
            Target("video_patch_proj", 96, 5376),
            Target("final_layer.adaln_proj.linear", 8, 10752),
            Target("final_layer.video_out", 5376, 576),
        ], others: [0, 49].map { Target("blocks.\($0).adaln_proj.linear", 8, 96768) })
    }

    /// **A difference of bias on one block's modulation, in the DiT a render opens** (`GraphDenoiser.Opening.plan`): its
    /// file gives the bias changed, the other blocks' as they were, and every block keeps the function it shared.
    func testADifferenceOfBiasIsReadByTheDiTARenderOpens() async throws {
        let key = "blocks.49.adaln_proj.linear", out = 96768, tags = HostTensor(element: "bool", shape: [48], real: [Double](repeating: 1, count: 48))
        let difference = (0..<out).map { Float($0 % 7) * 0x1p-12 }
        let path = try loraFile([("diffusion_model.\(key).lora_A.weight", [1, 8], [Float](repeating: 1, count: 8)),
                                 ("diffusion_model.\(key).lora_B.weight", [out, 1], [Float](repeating: 1, count: out)),
                                 ("diffusion_model.\(key).diff_b", [out], difference)], metadata: ["ss_base_model_version": "minimax_h3_image"])
        let file = try dit(.h3Image), kind = Family.h3Image.ditKind, sizes = ["height": 32, "width": 32, "references": 0, "caption": 48]
        let stack = try LoRAStack([LoRAEntry(path, strength: 0.5)], on: .h3Image)
        let frames = try kind.dit.frames.map { try GraphDiT.Frames($0, text: 48, references: [], pictures: []) }
        let changed = try GraphDenoiser.Opening(kind, file: file, loras: stack, frames: frames).plan(latentHeight: 32, latentWidth: 32, textRows: [48]).file
        XCTAssertEqual(try changed.floats(key + ".bias"), difference.map { 0.5 * $0 })
        XCTAssertEqual(try changed.floats("blocks.0.adaln_proj.linear.bias"), [Float](repeating: 0, count: out))
        func functions(_ file: SafeTensors) throws -> [Block.Listed] {
            let drawn = try kind.drawn(sizes, values: ["tags": tags], file: file)
            let plan = try GraphDiT.Plan(kind, file: file, drawn: drawn, about: "", loras: stack)
            return try Block.functions(try plan.declaration(.file(codes: false, .gpu)), files: [file], share: .gpu)
        }
        let before = try functions(file), after = try functions(changed)
        XCTAssertEqual(after.map(\.calls.count).sorted(), before.map(\.calls.count).sorted())
    }

    /// FLUX.2 klein's, and its double blocks': a LoRA of the text's rows alone, another of the image's, each beside the
    /// product of its rows by the function both read (`Block.Form.beyond`).
    func testFlux2sEdgesAndEachStreamsProducts() async throws {
        try await check(.flux2Klein4B, sizes: ["height": 32, "width": 32, "caption": 128], edges: [
            Target("img_in", 128, 3072),
            Target("txt_in", 7680, 3072),
            Target("time_in.in_layer", 256, 3072),
            Target("time_in.out_layer", 3072, 3072),
            Target("double_stream_modulation_img.lin", 3072, 18432),
            Target("double_stream_modulation_txt.lin", 3072, 18432),
            Target("single_stream_modulation.lin", 3072, 9216),
            Target("final_layer.adaLN_modulation.1", 3072, 6144),
            Target("final_layer.linear", 3072, 128),
        ], others: [Target("double_blocks.1.txt_attn.qkv", 3072, 9216), Target("double_blocks.1.txt_mlp.2", 9216, 3072),
                    Target("double_blocks.2.img_attn.proj", 3072, 3072), Target("double_blocks.2.img_mlp.0", 3072, 18432)])
    }

    // MARK: - The check

    private static let rank = 2
    private static let strength = 0.5

    /// `edges`: every product the drawn DiT adapts at its edges, no more, no fewer; `others`: those inside its groups.
    private func check(_ family: Family, sizes: [String: Int], values: [String: HostTensor] = [:], metadata: [String: String] = [:],
                       edges: [Target], others: [Target] = []) async throws {
        let targets = edges + others, r = Self.rank
        var random = Random(state: 0x10A)
        // B [out, r] of ±1/8 and A [r, in] of ±1: with a strength of 1/2, a change of -1/8, 0 or 1/8 an entry.
        var a: [String: [Float]] = [:], b: [String: [Float]] = [:], tensors: [(String, [Int], [Float])] = []
        for t in targets {
            a[t.key] = (0..<r * t.inn).map { _ in random.below(2) == 0 ? -1 : 1 }
            b[t.key] = (0..<t.out * r).map { _ in random.below(2) == 0 ? -0.125 : 0.125 }
            tensors.append(("diffusion_model.\(t.key).lora_A.weight", [r, t.inn], a[t.key]!))
            tensors.append(("diffusion_model.\(t.key).lora_B.weight", [t.out, r], b[t.key]!))
        }
        let path = try loraFile(tensors, metadata: metadata)

        // The file is the family's, its every key a module of its width, landing alone on the product of its name.
        let lora = try LoRAFile(path), modules = LoRAStack.modules(of: family)
        XCTAssertEqual(lora.family(), family)
        XCTAssertEqual(lora.unapplied(by: modules), [])
        let stack = try LoRAStack([LoRAEntry(path, strength: Self.strength)], on: family)
        for t in targets {
            XCTAssertNil(modules[t.key]?.product, t.key)
            XCTAssertEqual(modules[t.key].map { [$0.inn, $0.out] }, [t.inn, t.out], t.key)
            let landings = stack.landings(on: t.key, modules: modules)
            XCTAssertEqual(landings.map(\.module.down), ["diffusion_model.\(t.key).lora_A.weight"], t.key)
            XCTAssertEqual(landings.map(\.row), [0], t.key)
            XCTAssertEqual(landings.map(\.scale), [Self.strength], t.key)
        }

        // The DiT drawn from its graph, as a render declares it under this stack.
        let file = try dit(family)
        let drawn = try family.ditKind.drawn(sizes, values: values)
        XCTAssertEqual(Set(try drawn.adapted().filter { $0.prefix.isEmpty }.flatMap { $0.products.map(\.key) }), Set(edges.map(\.key)),
                       "the edges' products")
        let ranks = try stack.ranks(drawn, on: family)
        let declaration = try GraphDiT.Plan(family.ditKind, file: file, drawn: drawn, about: "", ranks: ranks).declaration(.file(codes: false, .gpu))
        let listed = try Block.functions(declaration, files: [file], share: .gpu)

        // The factors written as the render writes them.
        var factors: [String: [UInt8]] = [:]
        for t in declaration.tensors where t.name.hasSuffix("_down") || t.name.hasSuffix("_up") {
            factors[t.name] = [UInt8](repeating: 0xFF, count: t.bytes)
        }
        var places: [String: UnsafeMutableRawBufferPointer] = [:]
        defer { places.values.forEach { $0.deallocate() } }
        for (name, bytes) in factors {
            let p = UnsafeMutableRawBufferPointer.allocate(byteCount: bytes.count, alignment: 64)
            p.copyBytes(from: bytes)
            places[name] = p
        }
        try stack.write(drawn, on: family, ranks: ranks, element: .bfloat16) { places[$0]!.baseAddress! }
        for (name, p) in places { factors[name] = [UInt8](p) }

        // Where each target's factors lie, by the drawn DiT: its group's prefix and its name.
        var tensor: [String: String] = [:]
        for g in try drawn.adapted() { for p in g.products where a[p.key] != nil { tensor[p.key] = g.prefix + p.name } }
        XCTAssertEqual(Set(tensor.keys), Set(targets.map(\.key)), "every target a product of the drawn DiT")

        for t in targets {
            guard let at = tensor[t.key], let down = factors[at + "_down"], let up = factors[at + "_up"] else {
                XCTFail("\(t.key): no factors declared")
                continue
            }
            factorsAreTheFiles(t, down: bfloats(down), up: bfloats(up), a: a[t.key]!, b: b[t.key]!)
        }

        // Each drawn function that reads a target's weight: its factors beside it, its output that of the merged weight.
        var reached = Set<String>()
        for function in listed {
            // A call by a call: one function serves the groups of a list, each its own weights and factors.
            for call in function.calls {
                // Argument of the weight → target, by what the call binds: the weight by its file's key, the factors by
                // the product's tensors.
                var mine: [String: Target] = [:]
                for t in targets where !reached.contains(t.key) {
                    for (argument, bound) in call.bound where bound.hasPrefix("weight \(t.key).weight ") {
                        XCTAssertEqual(call.bound[argument + "_down"], "tensor \(tensor[t.key]!)_down", t.key)
                        XCTAssertEqual(call.bound[argument + "_up"], "tensor \(tensor[t.key]!)_up", t.key)
                        mine[argument] = t
                    }
                }
                guard !mine.isEmpty else { continue }
                mine.values.forEach { reached.insert($0.key) }
                try await runs(function, mine, factors: factors, tensor: tensor, a: a, b: b, random: &random)
            }
        }
        XCTAssertEqual(reached.sorted(), targets.map(\.key).sorted(), "every target's factors in a drawn function that reads its weight")
    }

    /// `down [in, R]` is `Aᵀ`, each column times a power of two; `up [R, out]` is `(scale · B)ᵀ`, each row divided by it;
    /// past the file's rank, zeros. To the bit.
    private func factorsAreTheFiles(_ t: Target, down: [Float], up: [Float], a: [Float], b: [Float]) {
        let r = Self.rank, R = LowRank.padded(r), scale = Float(Self.strength)
        guard down.count == t.inn * R, up.count == R * t.out else {
            return XCTFail("\(t.key): down of \(down.count), up of \(up.count), at a rank of \(R) on [\(t.inn), \(t.out)]")
        }
        var wrong = 0
        for j in 0..<R {
            let c: Float = j < r ? down[j] / a[j * t.inn] : 0
            if j < r { XCTAssert(c > 0 && c.significand == 1, "\(t.key): column \(j) times \(c), no power of two") }
            for k in 0..<t.inn where down[k * R + j] != (j < r ? c * a[j * t.inn + k] : 0) { wrong += 1 }
            for o in 0..<t.out where up[j * t.out + o] != (j < r ? scale * b[o * r + j] / c : 0) { wrong += 1 }
        }
        XCTAssertEqual(wrong, 0, "\(t.key): values of the factors that are not the file's")
    }

    private func runs(_ function: Block.Listed, _ mine: [String: Target], factors: [String: [UInt8]], tensor: [String: String],
                      a: [String: [Float]], b: [String: [Float]], random: inout Random) async throws {
        let signature = Block.Signature(function.module), r = Self.rank
        var inputs: [String: [UInt8]] = [:]
        for (name, shape, type) in signature.inputs {
            let count = shape.reduce(1, *)
            if let weight = mine.keys.first(where: { name == $0 + "_down" || name == $0 + "_up" }) {
                let suffix = String(name.dropFirst(weight.count))
                inputs[name] = factors[tensor[mine[weight]!.key]! + suffix]!
            } else if let t = mine[name] {
                // Laid `[in, out]`, a bias's two rows after the inputs'.
                XCTAssert(shape == [t.inn, t.out] || shape == [t.inn + 2, t.out], "\(t.key): a weight of \(shape)")
                // k / 64, |k| ≤ 16.
                inputs[name] = drawn(count, type, of: 16, &random)
            } else if name == "mask" {
                inputs[name] = [UInt8](repeating: 0, count: count * (type == .float32 ? 4 : 2))
            } else {
                inputs[name] = drawn(count, type, of: 64, &random)
            }
        }

        var merged = inputs
        for (argument, t) in mine {
            let (_, shape, type) = signature.inputs.first { $0.0 == argument }!
            var w = floats(inputs[argument]!, type)
            // w[in, out] += scale · (B · A)ᵀ on its first `in` rows (a bias's rows after them stay).
            let (rows, columns, rank) = (vDSP_Length(t.inn), vDSP_Length(shape[1]), vDSP_Length(r))
            var product = [Float](repeating: 0, count: t.inn * shape[1]), turned = product
            vDSP_mmul(b[t.key]!, 1, a[t.key]!, 1, &product, 1, columns, rows, rank)
            vDSP_mtrans(product, 1, &turned, 1, rows, columns)
            for i in turned.indices { w[i] += Float(Self.strength) * turned[i] }
            merged[argument] = bytes(w, type)
            XCTAssertEqual(floats(merged[argument]!, type), w, "\(t.key): the merged weight exact in \(type)")
            for suffix in ["_down", "_up"] { merged[argument + suffix] = [UInt8](repeating: 0, count: inputs[argument + suffix]!.count) }
        }

        let f = try await cpu(function)
        let with = try await call(f, signature, inputs), whole = try await call(f, signature, merged)
        for (name, value) in with {
            let error = distance(value, from: whole[name]!)
            XCTAssertLessThan(error, 1e-2, "\(function.name), \(name): W with the factors against W + B·A, \(mine.values.map(\.key).sorted())")
        }
        // Each factor alone taken away moves an output: the comparison above is of something.
        for (argument, t) in mine {
            var without = inputs
            without[argument + "_up"] = [UInt8](repeating: 0, count: inputs[argument + "_up"]!.count)
            let off = try await call(f, signature, without)
            let moved = with.map { distance(off[$0.key]!, from: $0.value) }.max()!
            XCTAssertGreaterThan(moved, 5e-2, "\(function.name): \(t.key), its factors change nothing")
        }
    }

    // MARK: - Core AI on the CPU

    private func cpu(_ function: Block.Listed) async throws -> InferenceFunction {
        // Named by its bytes: an asset of a name already written is read again, not written.
        let asset = try Functions.asset(function.module, try Functions.named(function.module, prefix: "test-lora-outside"))
        assets.append(asset)
        let model = try await AIModel(contentsOf: asset, options: .cpuOnly)
        return try XCTUnwrap(try model.loadFunction(named: "main"))
    }

    /// A function's array as its asset declares it (`Aicode.Module.trimmed`: trailing unit axes dropped, short trailing
    /// ones fused): the same elements in the same row-major order.
    private static func declared(_ d: InferenceValue.Descriptor?, _ shape: [Int]) throws -> [Int] {
        guard case .ndArray(let a)? = d, a.shape.reduce(1, *) == shape.reduce(1, *) else { throw Failure("no array of \(shape)") }
        return a.shape
    }

    private func call(_ f: InferenceFunction, _ signature: Block.Signature, _ inputs: [String: [UInt8]]) async throws -> [String: [Float]] {
        var arrays: [String: NDArray] = [:]
        for (name, shape, type) in signature.inputs {
            var array = NDArray(shape: try Self.declared(f.descriptor.inputDescriptor(of: name), shape), scalarType: type)
            let source = inputs[name]!, size = source.count / shape.reduce(1, *)
            array.mutableRawView().withUnsafeMutableBytes { p, shape, strides in
                source.withUnsafeBytes { s in
                    Self.rows(shape, strides) { at, i, n in (p + at * size).copyMemory(from: s.baseAddress! + i * size, byteCount: n * size) }
                }
            }
            arrays[name] = array
        }
        var outputs = try await f.run(inputs: arrays)
        var all: [String: [Float]] = [:]
        for (name, shape, type) in signature.outputs {
            let array = try XCTUnwrap(outputs.remove(name)?.ndArray)
            let size = type == .float32 ? 4 : 2
            var raw = [UInt8](repeating: 0, count: shape.reduce(size, *))
            array.rawView().withUnsafeBytes { p, shape, strides in
                raw.withUnsafeMutableBytes { r in
                    Self.rows(shape, strides) { at, i, n in (r.baseAddress! + i * size).copyMemory(from: p + at * size, byteCount: n * size) }
                }
            }
            all[name] = floats(raw, type)
        }
        return all
    }

    /// Each row (the last axis) of an array of `shape` laid with `strides` (in elements): its first element's place there,
    /// its row-major index, its length. The whole array at once where it lies row-major.
    private static func rows(_ shape: Span<Int>, _ strides: Span<Int>, _ body: (_ at: Int, _ index: Int, _ count: Int) -> Void) {
        var extents: [Int] = [], steps: [Int] = []
        for d in 0..<shape.count {
            extents.append(shape[d])
            steps.append(strides[d])
        }
        let total = extents.reduce(1, *)
        if steps == Layout.rowMajor(extents) { return body(0, 0, total) }
        precondition(steps.last == 1, "rows not contiguous: \(extents) at \(steps)")
        let width = extents.removeLast()
        steps.removeLast()
        var place = [Int](repeating: 0, count: extents.count)
        for i in 0..<total / width {
            body(zip(place, steps).reduce(0) { $0 + $1.0 * $1.1 }, i * width, width)
            var d = extents.count - 1
            while d >= 0 {
                place[d] += 1
                if place[d] < extents[d] { break }
                place[d] = 0
                d -= 1
            }
        }
    }

    private func distance(_ x: [Float], from y: [Float]) -> Double {
        var d = 0.0, n = 0.0
        for (u, v) in zip(x, y) {
            d += Double(u - v) * Double(u - v)
            n += Double(v) * Double(v)
        }
        return n > 0 ? (d / n).squareRoot() : d.squareRoot()
    }

    /// `count` values k / 64, |k| ≤ `limit`, in `type`: a window of a pool of a prime length, taken at a drawn place.
    private func drawn(_ count: Int, _ type: NDArray.ScalarType, of limit: Int, _ random: inout Random) -> [UInt8] {
        let pool = bytes((0..<65_521).map { _ in Float(random.below(2 * limit + 1) - limit) / 64 }, type)
        let size = pool.count / 65_521
        var all = [UInt8](repeating: 0, count: count * size)
        var at = random.below(65_521) * size, done = 0
        all.withUnsafeMutableBytes { to in
            pool.withUnsafeBytes { from in
                while done < to.count {
                    let n = min(from.count - at, to.count - done)
                    (to.baseAddress! + done).copyMemory(from: from.baseAddress! + at, byteCount: n)
                    (done, at) = (done + n, 0)
                }
            }
        }
        return all
    }

    private func bytes(_ values: [Float], _ type: NDArray.ScalarType) -> [UInt8] {
        switch type {
        case .float32: values.withUnsafeBytes { Array($0) }
        case .bfloat16: values.map { BFloat16Bits.rounded($0) }.withUnsafeBytes { Array($0) }
        default: preconditionFailure("an argument in \(type)")
        }
    }

    private func floats(_ bytes: [UInt8], _ type: NDArray.ScalarType) -> [Float] {
        switch type {
        case .float32: bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        case .bfloat16: bfloats(bytes)
        default: preconditionFailure("a value in \(type)")
        }
    }

    private func bfloats(_ bytes: [UInt8]) -> [Float] {
        bytes.withUnsafeBytes { $0.bindMemory(to: UInt16.self).map { BFloat16Bits.widened($0) } }
    }

    // MARK: - The files

    /// SplitMix64.
    private struct Random {
        var state: UInt64
        mutating func below(_ n: Int) -> Int {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return Int((z ^ (z >> 31)) % UInt64(n))
        }
    }

    /// A safetensors of f32 tensors with their values.
    private func loraFile(_ tensors: [(String, [Int], [Float])], metadata: [String: String]) throws -> String {
        var header: [String: Any] = [:], data = Data()
        for (key, shape, values) in tensors {
            header[key] = ["dtype": "F32", "shape": shape, "data_offsets": [data.count, data.count + 4 * values.count]]
            data.append(contentsOf: values.withUnsafeBytes { Array($0) })
        }
        if !metadata.isEmpty { header["__metadata__"] = metadata }
        let json = try JSONSerialization.data(withJSONObject: header)
        let path = root.appendingPathComponent("outside.safetensors").path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + data).write(to: URL(fileURLWithPath: path))
        return path
    }

    /// **A DiT's header from its graph** (every weight by its published name, its shape and element), its data a hole.
    private func dit(_ family: Family) throws -> SafeTensors {
        let graph = try family.ditKind.graph
        var header: [String: Any] = [:], at = 0
        for variant in graph.variants {
            for w in variant.weights {
                var shape = try w.tensor.shape([:])
                var key = graph.published(w.name)
                let located = graph.file(w.name)
                if let fused = located.fused, let of = located.of { (key, shape[0]) = (graph.published(fused), shape[0] * of) }
                if header[key] != nil { continue }
                let single = w.tensor.element == "float32", n = shape.reduce(single ? 4 : 2, *)
                header[key] = ["dtype": single ? "F32" : "BF16", "shape": shape, "data_offsets": [at, at + n]]
                at += n
            }
        }
        let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        let url = root.appendingPathComponent("dit-header.safetensors")
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json).write(to: url)
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: UInt64(8 + json.count + at))
        try handle.close()
        return try SafeTensors(url.path)
    }
}

extension NeutralGraph {
    fileprivate func published(_ w: String) -> String { Self.published(w, names) }
    fileprivate func file(_ w: String) -> (fused: String?, part: Int?, of: Int?) { Self.located(w, names) }
}
