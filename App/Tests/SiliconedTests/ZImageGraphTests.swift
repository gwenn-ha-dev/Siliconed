import SiliCore
import os
import XCTest
@testable import SiliconedKit

/// **Z-Image's neutral graph as the app ships it** (`PublishedGraph`): read whole, and at the sizes a render asks its
/// classes say the rows the published model computes — the image's padded to 32, the caption's, the sequence's.
final class ZImageGraphTests: XCTestCase {
    /// The published model's rows at a latent `h × w` and a caption of `n` tokens: the image's tokens (one a 2 × 2
    /// patch), each sequence padded to a multiple of 32, the image's first.
    struct Geometry {
        let imageTokens, imagePadded, capPadded: Int
        var sequence: Int { imagePadded + capPadded }
        init(_ h: Int, _ w: Int, _ n: Int) {
            let padded = { (k: Int) in (k + 31) / 32 * 32 }
            imageTokens = (h / 2) * (w / 2)
            (imagePadded, capPadded) = (padded(imageTokens), padded(n))
        }
    }

    func testTheGraphOfTheDiTIsShippedAndItsRowsAreTheDeclarations() throws {
        let graph = try PublishedGraph.named("zimage.dit")
        XCTAssertEqual(graph.published, "bfloat16")
        XCTAssertEqual(Set(graph.sizes.keys), ["height", "width", "caption"])
        // 1024² and 832 × 1216, a short caption and a long one within the graph's domain.
        for (h, w, n) in [(128, 128, 48), (104, 152, 48), (128, 128, 500), (128, 128, 32)] {
            let g = Geometry(h, w, n)
            let sizes = ["height": h, "width": w, "caption": n], v = try graph.variant(sizes)
            XCTAssertEqual(Set(v.classes.keys), ["layers", "noise_refiner", "context_refiner"])
            func rows(_ c: String) throws -> Int { try v.classes[c]!.inputs.first { $0.rows == [1] }!.shape(sizes)[1] }
            XCTAssertEqual(try rows("noise_refiner"), g.imagePadded, "\(sizes)")
            XCTAssertEqual(try rows("context_refiner"), g.capPadded, "\(sizes)")
            XCTAssertEqual(try rows("layers"), g.sequence, "\(sizes)")
        }
    }

    /// **The engine reads the three classes of blocks**: the modulation (one product, its
    /// four rows, the gates `tanh`, the scales `1 + m`), the norm and its scale, the parts of `qkv`, the heads' norms and
    /// rotations in f32, the attention, the output and the stream's gated update, the feed-forward; the context refiner
    /// the same unmodulated.
    func testTheEngineReadsTheThreeClassesOfBlocks() throws {
        let graph = try PublishedGraph.named("zimage.dit")
        let modulated = """
            v0 = products[biases ["C.{i}.adaLN_modulation.0.bias"]](in0, C.{i}.adaLN_modulation.0.weight)
            v1 = reshape[1, 1, 15360](v0)
            v3 = slice[axis 2, 0..<3840](v1)
            v4 = slice[axis 2, 3840..<7680](v1)
            v5 = slice[axis 2, 7680..<11520](v1)
            v6 = slice[axis 2, 11520..<15360](v1)
            v7 = tanh(v4)
            v8 = tanh(v6)
            v9 = shifted[1.0](v3)
            v10 = shifted[1.0](v5)
            v18 = rmsNorm[eps 1e-05, γ C.{i}.attention_norm1.weight](in1)
            v19 = modulate(v18, v9)
            v20, v21, v22 = parts[C.{i}.attention.qkv.weight / 3](v19)
            v25 = reshape[1, rows, 30, 128](v22)
            v33 = rmsNorm[eps 1e-05, γ C.{i}.attention.norm_q.weight, 30 heads](v20)
            v41 = rmsNorm[eps 1e-05, γ C.{i}.attention.norm_k.weight, 30 heads](v21)
            v49 = rope[pairs, f32](v33, in2)
            v57 = rope[pairs, f32](v41, in2)
            v62 = attention(v49, v57, v25)
            v63 = reshape[1, rows, 3840](v62)
            v64 = products(v63, C.{i}.attention.to_out.0.weight)
            v73 = rmsNorm[eps 1e-05, γ C.{i}.attention_norm2.weight](v64)
            v75 = update(in1, v73, v7)
            v83 = rmsNorm[eps 1e-05, γ C.{i}.ffn_norm1.weight](v75)
            v84 = modulate(v83, v10)
            v85, v86 = products(v84, C.{i}.feed_forward.w1.weight, C.{i}.feed_forward.w3.weight)
            v88 = swiGLU(v85, v86)
            v89 = products(v88, C.{i}.feed_forward.w2.weight)
            v97 = rmsNorm[eps 1e-05, γ C.{i}.ffn_norm2.weight](v89)
            v99 = update(v75, v97, v8)
            """
        let unmodulated = """
            v7 = rmsNorm[eps 1e-05, γ C.{i}.attention_norm1.weight](in0)
            v8, v9, v10 = parts[C.{i}.attention.qkv.weight / 3](v7)
            v13 = reshape[1, rows, 30, 128](v10)
            v21 = rmsNorm[eps 1e-05, γ C.{i}.attention.norm_q.weight, 30 heads](v8)
            v29 = rmsNorm[eps 1e-05, γ C.{i}.attention.norm_k.weight, 30 heads](v9)
            v37 = rope[pairs, f32](v21, in1)
            v45 = rope[pairs, f32](v29, in1)
            v50 = attention(v37, v45, v13)
            v51 = reshape[1, rows, 3840](v50)
            v52 = products(v51, C.{i}.attention.to_out.0.weight)
            v61 = rmsNorm[eps 1e-05, γ C.{i}.attention_norm2.weight](v52)
            v62 = update(in0, v61)
            v70 = rmsNorm[eps 1e-05, γ C.{i}.ffn_norm1.weight](v62)
            v71, v72 = products(v70, C.{i}.feed_forward.w1.weight, C.{i}.feed_forward.w3.weight)
            v74 = swiGLU(v71, v72)
            v75 = products(v74, C.{i}.feed_forward.w2.weight)
            v83 = rmsNorm[eps 1e-05, γ C.{i}.ffn_norm2.weight](v75)
            v84 = update(v62, v83)
            """
        for sizes in [["height": 128, "width": 128, "caption": 48], ["height": 104, "width": 152, "caption": 500]] {
            let v = try graph.variant(sizes)
            for (c, written, output) in [("layers", modulated, "v99"), ("noise_refiner", modulated, "v99"), ("context_refiner", unmodulated, "v84")] {
                let s = try graph.senses(of: c, in: v)
                XCTAssertEqual(s.senses.map(\.description), written.replacingOccurrences(of: "C.", with: c + ".").split(separator: "\n").map(String.init), "\(c) at \(sizes)")
                XCTAssertEqual(s.outputs, [output])
            }
        }
    }

    /// **The engine cuts the blocks into the steps the ANE and the GPU run**: the modulation an edge of one row writing the four
    /// values the steps read (the gates bounded); the attention's branch in four steps — the norm to the fused product,
    /// the heads on the GPU, the attention on the GPU reading k and v whole, the output and the update —, the
    /// feed-forward one step; the parts of `qkv` passed whole; the context refiner the same, without its edge.
    func testTheEngineCutsTheThreeClassesOfBlocks() throws {
        let graph = try PublishedGraph.named("zimage.dit")
        let v = try graph.variant(["height": 128, "width": 128, "caption": 48])
        typealias Named = NeutralGraph.Cut.Named
        func rows(_ n: String, _ w: Int) -> Named { Named(name: n, width: w, rows: true) }
        for c in ["layers", "noise_refiner", "context_refiner"] {
            let cut = try graph.senses(of: c, in: v).cut(form: "block")
            let modulated = c != "context_refiner"
            let (x, table) = modulated ? ("in1", "in2") : ("in0", "in1")
            let qkv = modulated ? "v20+v21+v22" : "v8+v9+v10"
            let (q, k, vv, o, mid, out) = modulated ? ("v49", "v57", "v25", "v63", "v75", "v99") : ("v37", "v45", "v13", "v51", "v62", "v84")
            XCTAssertEqual(cut.form.steps.map(\.name), ["0.before", "0.toward", "0.across", "0.after", "1"], c)
            XCTAssertEqual(cut.form.steps.map(\.unit), [.either, .gpu, .gpu, .either, .either], c)
            XCTAssertEqual(cut.form.steps.map(\.whole), [[], [], [k, vv], [], []], c)
            XCTAssertEqual(Set(cut.values), Set([rows(qkv, 11520), rows(q, 3840), rows(k, 3840), rows(vv, 3840), rows(o, 3840), rows(mid, 3840), rows(out, 3840)]), c)
            XCTAssertEqual(Set(cut.inputs), Set([rows(x, 3840), rows(table + ".real", 64), rows(table + ".imag", 64)] + (modulated ? [Named(name: "in0", width: 256, rows: false)] : [])), c)
            XCTAssertEqual(cut.tensors.map(\.name), modulated ? ["v9", "v7", "v10", "v8"] : [], c)
            XCTAssertEqual(cut.edge?.name, modulated ? "modulation" : nil, c)
        }
        let tapped = try graph.senses(of: "layers", in: v).cut(form: "block", taps: ["v0", "v19", "v88"])
        XCTAssertEqual(tapped.form.steps.map(\.taps), [true, false, false, false, true])
        XCTAssertNotNil(tapped.tapped)
    }

    /// **The engine sorts the program outside the classes** (`NeutralGraph.program`), with or without the image's padding
    /// (1024², 800²): the CPU's tables (the timestep's sinusoid, the two masks of padding, the image's, the caption's and
    /// the sequence's rotation tables, the image's first rows); an edge of one row (the timestep's two products, adaln
    /// and the final scale); the caption's edge, the image's, the final's; the calls and the sequence put together.
    func testTheEngineSortsTheProgramOutsideTheClasses() throws {
        let graph = try PublishedGraph.named("zimage.dit")
        for (h, w, n) in [(128, 128, 48), (100, 100, 48)] {
            let sizes = ["height": h, "width": w, "caption": n], v = try graph.variant(sizes)
            let p = try graph.program(in: v, at: sizes)
            let type = Dictionary(uniqueKeysWithValues: v.nodes.compactMap { n in
                if n.results.count == 1, case .tensor(let t)? = n.results[0] { (n.name, t) } else { nil } })
            XCTAssertEqual(p.crossing.map { type[$0]!.element }, ["float32", "bool", "complex64", "bool", "complex64", "complex64", "int64"], "\(sizes)")
            XCTAssertEqual(p.parts.map(\.rows), [false, true, true, true], "\(sizes)")
            XCTAssertEqual(p.parts.map(\.writes.count), [2, 1, 1, 1], "\(sizes)")
            let inputs = Set(v.inputs.map(\.name))
            XCTAssertEqual(p.parts.map { $0.reads.filter(inputs.contains) }, [[], ["cap"], ["x"], []], "\(sizes)")
            XCTAssertEqual(p.parts[0].reads, [p.crossing[0]], "\(sizes)")
            XCTAssertTrue(p.parts[3].reads.contains("call.layers.29"), "\(sizes)")
            XCTAssertEqual(p.parts[3].writes, v.outputs.compactMap { $0.value.named }, "\(sizes)")
            XCTAssertEqual(p.layout.filter { $0.op == "call" }.count, 34, "\(sizes)")
            XCTAssertEqual(p.layout.filter { $0.op != "call" }.map(\.op), ["select.int", "select.int", "cat.default", "stack.default"], "\(sizes)")
        }
    }

    /// **The engine reads the edges outside the blocks** (`NeutralGraph.senses(of:in:)`), at 1024² with a caption padded
    /// and at 800² with the image padded: the timestep's (the sinusoid rounded, the two products of the embedder, the
    /// final scale `1 + m`); the image's (the patches cut, the axes of size 1 dropped, the last patch repeated over the
    /// padding, the embedder, the pad token where the mask says); the caption's (the same over its padding, its RMS norm);
    /// the final (the layer norm without affine, the scale, the product, the image's first rows, the patches put back).
    /// Values named in order of appearance, inputs by their rank.
    func testTheEngineReadsTheEdgesOutsideTheBlocks() throws {
        let graph = try PublishedGraph.named("zimage.dit")
        let timestep = """
            v0 = cast[bfloat16](in0)
            v1 = products[biases ["t_embedder.mlp.0.bias"]](v0, t_embedder.mlp.0.weight)
            v2 = silu(v1)
            v3 = products[biases ["t_embedder.mlp.2.bias"]](v2, t_embedder.mlp.2.weight)
            v4 = silu(v3)
            v5 = products[biases ["all_final_layer.2-1.adaLN_modulation.1.bias"]](v4, all_final_layer.2-1.adaLN_modulation.1.weight)
            v6 = shifted[1.0](v5)
            v7 = reshape[1, 1, 3840](v6)
            """
        func image(_ hp: Int, _ wp: Int, padding: Int) -> String {
            let n = hp * wp, padded = padding == 0 ? "" : """
                v1 = slice[axis 0, \(n - 1)..<\(n)](v0)
                v2 = repeated[\(padding), 1](v1)
                v3 = concat[axis 0](v0, v2)

                """
            let e = padding == 0 ? 1 : 4
            return """
                v0 = rearrange[[16, \(hp), 2, \(wp), 2], [1, 3, 2, 4, 0]](in0)
                \(padded)v\(e) = products[biases ["all_x_embedder.2-1.bias"]](v\(e - 1), all_x_embedder.2-1.weight)
                v\(e + 1) = where(in1, x_pad_token, v\(e))
                v\(e + 2) = reshape[1, \(n + padding), 3840](v\(e + 1))
                """
        }
        func caption(_ n: Int, padding: Int) -> String {
            let padded = padding == 0 ? "" : """
                v0 = slice[axis 0, \(n - 1)..<\(n)](in0)
                v1 = repeated[\(padding), 1](v0)
                v2 = concat[axis 0](in0, v1)

                """
            let (e, x) = padding == 0 ? (0, "in0") : (3, "v2")
            return """
                \(padded)v\(e) = rmsNorm[eps 1e-05, γ cap_embedder.0.weight](\(x))
                v\(e + 1) = products[biases ["cap_embedder.1.bias"]](v\(e), cap_embedder.1.weight)
                v\(e + 2) = where(in1, cap_pad_token, v\(e + 1))
                v\(e + 3) = reshape[1, \(n + padding), 3840](v\(e + 2))
                """
        }
        func final(_ hp: Int, _ wp: Int, sequence: Int) -> String {
            """
            v0 = layerNorm[eps 1e-06](in0)
            v1 = modulate(v0, in1)
            v2 = products[biases ["all_final_layer.2-1.linear.bias"]](v1, all_final_layer.2-1.linear.weight)
            v3 = reshape[\(sequence), 64](v2)
            v4 = slice[axis 0, 0..<\(hp * wp)](v3)
            v5 = rearrange[[\(hp), \(wp), 2, 2, 16], [4, 0, 2, 1, 3]](v4)
            """
        }
        let cases = [(["height": 128, "width": 128, "caption": 48], image(64, 64, padding: 0), caption(48, padding: 16), final(64, 64, sequence: 4160)),
                     (["height": 100, "width": 100, "caption": 512], image(50, 50, padding: 28), caption(512, padding: 0), final(50, 50, sequence: 3040))]
        for (sizes, image, caption, final) in cases {
            let v = try graph.variant(sizes), p = try graph.program(in: v, at: sizes)
            var read: [String: [String]] = [:]
            for part in p.parts {
                let s = try graph.senses(of: part, in: p)
                var names = Dictionary(uniqueKeysWithValues: s.inputs.enumerated().map { ($0.element.name, "in\($0.offset)") })
                for (k, v) in s.senses.flatMap(\.values).enumerated() { names[v] = "v\(k)" }
                let edge = s.inputs.contains { $0.name == "cap" } ? "caption" : s.inputs.contains { $0.name == "x" } ? "image"
                    : s.inputs.contains { $0.name.hasPrefix("call.") } ? "final" : "timestep"
                read[edge] = s.senses.map { x in
                    "\(x.values.map { names[$0]! }.joined(separator: ", ")) = \(x.kind)(\(x.args.map { names[$0] ?? $0 }.joined(separator: ", ")))"
                }
                XCTAssertEqual(s.outputs.count, edge == "timestep" ? 2 : 1, "\(edge) at \(sizes)")
            }
            for (edge, written) in [("timestep", timestep), ("image", image), ("caption", caption), ("final", final)] {
                XCTAssertEqual(read[edge], written.split(separator: "\n").map(String.init), "\(edge) at \(sizes)")
            }
        }
    }

    /// **The edges drawn from the graph** (`NeutralGraph.edge`), the program sorted with the caption one row short of its
    /// palier: each edge's rows, the first row it reads, and what it reads, by the names of its function (`place`) — the
    /// timestep's sinusoid and the final scale it writes; the latent; the caption at its palier and its mask's complement;
    /// the main layers' result by the image's rows alone.
    func testTheEdgesDrawnFromTheGraph() throws {
        let graph = try PublishedGraph.named("zimage.dit")
        for (h, w, image) in [(128, 128, 4096), (100, 100, 2528)] {
            let sizes = ["height": h, "width": w, "caption": 511], p = try graph.program(in: try graph.variant(sizes), at: sizes)
            let edges = try p.parts.map { try graph.edge($0, in: p, paliers: ["caption": 512]) }
            func said(_ e: NeutralGraph.Edge) -> String {
                let reads = e.reads.map { "\(e.names[$0.key]!) \($0.value)" }.sorted().joined(separator: ", ")
                return "\(e.rows) from \(e.from): \(reads) → \(e.writes.map { e.names[$0]! }.joined(separator: ", "))"
            }
            let scale = p.parts[0].writes[1]
            XCTAssertEqual(edges.map(said), [
                "1 from 0: \(p.crossing[0]) table → noise_refiner.in0, \(scale)",
                "512 from 0: cap input, \(p.crossing[3]).keep keep(\"caption\") → context_refiner.in0",
                "\(image) from 0: x input → noise_refiner.in1",
                "\(image) from 0: layers.out rows, \(scale) value → y",
            ], "\(sizes)")
        }
    }

    /// **A fine-tune deeper than the model traced**: the main layers' calls prolonged to the 40 its file holds
    /// (`GraphBlock`'s `file`), in the cycle and in the factors of its LoRAs, at 1024² and 800²; a file of the traced depth
    /// changes nothing.
    func testADeeperFineTunesDeclarationDrawnFromTheGraph() throws {
        let ranks = ["adaLN_modulation.0.weight": LowRank.Layout(rank: 32), "feed_forward.w2.weight": LowRank.Layout(rank: 32)]
        let (deeper, traced) = (try Self.file(codes: false, layers: 40), try Self.file(codes: false))
        for (h, w) in [(128, 128), (100, 100)] {
            let kind = Family.zImage.ditKind
            let drawn = try kind.drawn(latentHeight: h, latentWidth: w, textRows: 48, file: deeper)
            XCTAssertEqual(drawn.cycle, ["noise_refiner.0", "noise_refiner.1"] + (0..<40).map { "layers.\($0)" })
            let d = try GraphDiT.declaration(kind, drawn, about: "\(h)×\(w)", .shared(.half, .gpu), ranks: ranks)
            XCTAssertEqual(d.cycle, drawn.cycle)
            XCTAssertEqual(d.groups.count, 44)
            XCTAssertEqual(d.tensors.first { $0.name == "layers.39.adaLN_modulation.0.weight_down" }?.bytes, 256 * 32 * 2)
            XCTAssertEqual(try kind.drawn(latentHeight: h, latentWidth: w, textRows: 48, file: traced).calls, try kind.drawn(latentHeight: h, latentWidth: w, textRows: 48).calls)
        }
    }

    /// **A file of the published model's header** (bf16, or int8 codes and their f32 scales
    /// `[out, 1]`, the rest in f32 as ComfyUI's int8 file holds it), its data a hole of its size: what a listing of the
    /// functions reads of a file.
    static func file(codes: Bool, layers: Int = 30) throws -> SafeTensors {
        try files.withLock { files in
            if let f = files["\(codes) \(layers)"] { return f }
            // The graph's tensors (`FamilyTraits.ditTensors`), layer 0's again for each layer past the traced 30; the codes
            // those of a block's products, the edges' kept in f32 as ComfyUI's file keeps them.
            let real = codes ? "F32" : "BF16", size = codes ? 4 : 2, modules = LoRAStack.modules(of: .zImage)
            var all = ModelImport.tensors(of: .zImage)
            for (key, shape) in all where key.hasPrefix("layers.0.") {
                for i in 30..<max(layers, 30) { all["layers.\(i)." + key.dropFirst("layers.0.".count)] = shape }
            }
            var tensors: [(String, String, [Int], Int)] = []
            for (key, shape) in all.sorted(by: { $0.key < $1.key }) {
                let module = String(key.dropLast(".weight".count)), block = ["noise_refiner.", "context_refiner.", "layers."].contains(where: key.hasPrefix)
                if block && key.hasSuffix(".weight") && modules[module]?.product == nil && modules[module] != nil {
                    tensors.append((key, codes ? "I8" : "BF16", shape, codes ? 1 : 2))
                    if codes { tensors.append((module + ".weight_scale", "F32", [shape[0], 1], 4)) }
                } else {
                    tensors.append((key, real, shape, size))
                }
            }
            var header: [String: Any] = [:], at = 0
            for (key, dtype, shape, bytes) in tensors {
                let n = shape.reduce(1, *) * bytes
                header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [at, at + n]]
                at += n
            }
            let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
            let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../.build/tests").standardizedFileURL
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let url = folder.appendingPathComponent("z-image-\(codes ? "int8" : "bf16")-\(layers)-header.safetensors")
            try (withUnsafeBytes(of: UInt64(json.count).littleEndian, { Data($0) }) + json).write(to: url)
            let h = try FileHandle(forWritingTo: url)
            try h.truncate(atOffset: UInt64(8 + json.count + at))
            try h.close()
            let f = try SafeTensors(url.path)
            files["\(codes) \(layers)"] = f
            return f
        }
    }
    private static let files = OSAllocatedUnfairLock<[String: SafeTensors]>(initialState: [:])

    /// **The CPU's tables a render writes, from the graph** (`NeutralGraph.Program.tables`, `GraphEdges`), with and
    /// without the image's padding, a caption padded and one that is not: the image's and the caption's rotation tables
    /// are rows of the sequence's, so that one table a row serves the three passes (`GraphBlock`); the masks of
    /// padding and the image's first rows are the geometry's; the caption's complement written at each prompt keeps
    /// its rows and masks the rest to the palier. Their values are judged against the oracle's (`check z-image`).
    func testTheCPUsTablesARenderWrites() throws {
        let graph = try PublishedGraph.named("zimage.dit")
        for (h, w, n) in [(128, 128, 48), (100, 100, 64), (104, 152, 500)] {
            let sizes = ["height": h, "width": w, "caption": n], p = try graph.program(in: try graph.variant(sizes), at: sizes)
            let g = Geometry(h, w, n)
            let tables = try p.tables(given: ["t": HostTensor(shape: [1], floats: [0.5])])
            let at = Dictionary(uniqueKeysWithValues: p.crossing.map { (p.place($0), tables[$0]!) })
            let sequence = at["layers.in2"]!
            XCTAssertEqual(sequence.shape, [1, g.sequence, 64], "\(sizes)")
            for (place, rows) in [("noise_refiner.in2", 0..<g.imagePadded), ("context_refiner.in1", g.imagePadded..<g.sequence)] {
                let x = at[place]!, cut = (rows.lowerBound * 64)..<(rows.upperBound * 64)
                XCTAssertEqual(x.shape, [1, rows.count, 64], "\(place) \(sizes)")
                XCTAssertEqual(x.real, Array(sequence.real[cut]), "\(place) \(sizes)")
                XCTAssertEqual(x.imaginary, Array(sequence.imaginary![cut]), "\(place) \(sizes)")
            }
            let masks = p.crossing.filter { tables[$0]!.element == "bool" }.map { tables[$0]!.bools }
            XCTAssertTrue(masks.contains((0..<g.imagePadded).map { $0 >= g.imageTokens }), "\(sizes)")
            XCTAssertTrue(masks.contains((0..<g.capPadded).map { $0 >= n }) || n % 32 == 0, "\(sizes)")
            XCTAssertTrue(p.crossing.contains { tables[$0]!.element == "int64" && tables[$0]!.ints == Array(0..<g.imageTokens) }, "\(sizes)")
            let kept = try Family.zImage.ditKind.drawn(latentHeight: h, latentWidth: w, textRows: n).edges.kept(at: sizes)
            XCTAssertEqual(kept.count, 1)
            XCTAssertEqual(kept.values.first, (0..<(try Family.zImage.ditKind.paliers(sizes)["caption"]!)).map { $0 < n ? 1 : 0 }, "\(sizes)")
        }
    }

    /// **The VAE's graphs cut into layers of bands** (`GraphBands`): the decoder, `conv_in`, two layers a resnet (the
    /// GroupNorm reads a plane that carries its statistics), the attention a layer whole, each ×2 a window of half the
    /// rows with one each side, `conv_out` to the picture: 34 layers. The encoder, `conv_in` on the picture's window,
    /// the resnets, each ↓ a window of twice the rows and the one after, the attention whole, the tail to the first 16
    /// channels: 26 layers.
    func testTheVAEsGraphsAreCutIntoLayersOfBands() throws {
        let decoder = try GraphBands(try PublishedGraph.named("zimage.vae_decode"), sizes: ["height": 64, "width": 48])
        XCTAssertEqual(decoder.layers.count, 34)
        XCTAssertEqual(decoder.layers.filter(\.whole).count, 1)
        XCTAssertEqual(decoder.layers[0].reads, [GraphBands.Read(plane: "z", before: true, after: true, per: 1, over: 1, statistics: false)])
        XCTAssertEqual(decoder.layers.filter { $0.reads.contains { $0.over == 2 && $0.before && $0.after } }.count, 3)
        XCTAssertEqual(decoder.planes[decoder.output], [1, 3, 512, 384])
        XCTAssertEqual(Set(decoder.statistics.values), [32])
        let encoder = try GraphBands(try PublishedGraph.named("zimage.vae_encode"), sizes: ["height": 512, "width": 384])
        XCTAssertEqual(encoder.layers.count, 26)
        XCTAssertEqual(encoder.layers.filter(\.whole).count, 1)
        XCTAssertEqual(encoder.layers.filter { $0.reads.contains { $0.per == 2 && !$0.before && $0.after } }.count, 3)
        XCTAssertEqual(encoder.planes[encoder.output], [1, 16, 64, 48])
    }

    /// **The VAE drawn from its graphs as stages of bands** (`GraphPlanes`, `GraphBands.plan`), under the guard as it
    /// renders: a picture as tall as it likes, each plane at least as tall as its band, the same functions by bands (the
    /// attention's layer whole aside: it reads every position), a taller one more calls; a plane shorter than its band,
    /// bands no taller than it, functions of their own; every function built at the shortest band; the latent in, the
    /// picture out (16 channels at an eighth), every weight a resident, none of the encoder's in the decoder's.
    func testTheVAEsGraphsAreStagesOfBands() throws {
        let decoder = try PublishedGraph.named("zimage.vae_decode"), encoder = try PublishedGraph.named("zimage.vae_encode")
        let emission = GraphPlanes.emission(for: .bf16)
        func banded(_ p: GraphBands.Plan) throws -> Set<Bands.Shaped> { Set(try p.bands.modules().keys.filter { $0.geometry.outputs.values.allSatisfy(\.masked) }) }
        let plans = try [512, 832, 1024, 1248].map { try GraphBands(decoder, sizes: ["height": $0 / 8, "width": 104]).plan(positions: GraphPlanes.candidates.last!, emission: emission) }
        XCTAssert(try plans.allSatisfy { try banded($0) == banded(plans[0]) })
        XCTAssertLessThan(plans[0].bands.callCount, plans[3].bands.callCount)
        // At the tallest band, a picture whose deepest plane is shorter than its band: bands no taller than that plane,
        // functions of their own.
        func tallest(_ height: Int) throws -> GraphBands.Plan {
            try GraphBands(decoder, sizes: ["height": height / 8, "width": 104]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        }
        XCTAssertNotEqual(try banded(tallest(512)), try banded(tallest(1024)))
        let encoders = try [512, 1024, 1248].map { try GraphBands(encoder, sizes: ["height": $0, "width": 832]).plan(positions: GraphPlanes.candidates.last!, emission: emission) }
        XCTAssert(try encoders.allSatisfy { try banded($0) == banded(encoders[0]) })
        for (graph, sizes) in [(decoder, ["height": 64, "width": 96]), (encoder, ["height": 512, "width": 768])] {
            let p = try GraphBands(graph, sizes: sizes).plan(positions: GraphPlanes.candidates.last!, emission: emission)
            XCTAssertEqual(try p.bands.modules().count, p.bands.functionCount, graph.name)
        }
        let d = try GraphBands(decoder, sizes: ["height": 128, "width": 96]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        XCTAssertEqual([d.input.channels, d.input.rows, d.input.width], [16, 128, 96])
        XCTAssertEqual([d.output.channels, d.output.rows, d.output.width], [3, 1024, 768])
        XCTAssert(d.residents.contains { $0.key == "decoder.conv_out.weight" })
        XCTAssertFalse(d.residents.contains { $0.key.hasPrefix("encoder.") })
        let e = try GraphBands(encoder, sizes: ["height": 1024, "width": 512]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        XCTAssertEqual([e.output.channels, e.output.rows, e.output.width], [16, 128, 64])
        print("zimage decoder: \(d.bands.functionCount) functions, \(d.bands.callCount) calls; encoder \(e.bands.functionCount), \(e.bands.callCount)")
    }
}
