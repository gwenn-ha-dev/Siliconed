import Foundation
import SiliCore
import SiliconedKit

extension GraphStages {
    static func ditLoRA(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.dit, let lora = check.lora else { return nil }
        if let change = lora.change { return ditLoRAChange(family, check, lora, change) }
        return CheckedStage(
            model: family.rawValue, name: "dit-lora",
            proves: "one evaluation of the DiT drawn from its graph under a user's LoRA read in its published file (--lora, the reference's; strength 1), the low-rank path beside each product, from the reference's latent, text and time: "
                + (lora.bare == true ? "the output per latent channel" : "the boundaries the reference writes and the output per latent plane"),
            sizes: lora.sizes, options: ["--map", "--lora"], oracle: lora.oracle, weights: ["DiT", "the LoRA"] + (lora.text == nil ? [] : ["the text's reference"]),
            rule: "the file recognized as this family's, every module applied; "
                + (lora.bare == true
                    ? "the output per latent channel against the fp32 reference under the LoRA: no further than the publisher's run in bf16 without the LoRA is from the fp32 one, + 25 %"
                    : "each boundary by the rule beside the publisher's run under the LoRA kept apart (in bf16; W8A8 for an int8 stack); the output per latent plane at the fp64 witness where one is written: no further than that run, + 25 %"
                        + (lora.text == nil ? "" : "; the text's graphs that read the DiT's file, under the LoRA from the text check's inputs, by the same rule"))
        ) { invocation in
            try await runDiTLoRA(family, check, lora, invocation)
        }
    }

    /// The LoRA's file name a reference writes: alone (Qwen-Image 2.1's), or followed by its strength (MOSS-Image's
    /// `lora.safetensors, strength 1`), or the `file` of where it was published (MiniMax H3's).
    static func loraName(_ written: Any) -> String? {
        guard let written = written as? String ?? (written as? [String: Any])?["file"] as? String else { return nil }
        return String(written.split(separator: ",", maxSplits: 1).first ?? "").trimmingCharacters(in: .whitespaces)
    }

    static func runDiTLoRA(_ family: Family, _ check: ModelManifest.DiTCheck, _ lora: ModelManifest.DiTCheck.LoRA, _ invocation: Invocation) async throws -> Report {
        guard let referenceFile = lora.reference, let halfRun = lora.half else { throw ProgramError("\(family.rawValue) dit-lora: a reference and its run") }
        let int8 = lora.stack == "int8"
        let report = Report(title: "\(family.rawValue) dit-lora\(int8 ? " int8" : "") \(invocation.size)", half: halfRun.int8 == true ? "W8A8" : "bf16")
        let reference = try invocation.goldens.open(sized(referenceFile, invocation) + ".safetensors")
        let witness = lora.witness.flatMap { invocation.goldens.optional(sized($0, invocation)) }
        let half = try half(halfRun, invocation)
        guard let expected = reference.float32(check.output) else { throw Skip("\(reference.path): no \(check.output)") }
        let written = try lora.file.flatMap { loraName(try value($0, invocation)) }
        guard let path = invocation.extras["--lora"] else { throw Skip("the reference's LoRA is not given: --lora <\(written ?? "its file")>") }
        if let written, (path as NSString).lastPathComponent != written { throw UsageError("--lora \(path): the reference's is \(written)") }
        let file = try LoRAFile(path)
        let unapplied = file.unapplied(by: LoRAStack.modules(of: family))
        report.add(Judge.holds("recognized", file.family() == family && unapplied.isEmpty,
                               note: "\(file.modules.count) modules, rank \(file.ranks.largest); \(unapplied.count) not applied"))
        let encoder = try check.prefix.map { try invocation.goldens.open(sized($0.text.file, invocation)) }
        let dit = try invocation.ditMap(of: family, int8: int8)
        let loras = LoRAStack(entries: [(file, 1)])
        if let name = lora.text {
            // The text's graphs that read the DiT's file, under the LoRA from the text check's own inputs.
            let module = try textModule(family, try model(family, int8: int8, path: dit))
            guard let made = try await textUnder(family, module, loras, version: int8 ? "int8" : "float", states: lora.states, invocation).last else {
                throw ProgramError("\(family.rawValue) dit-lora: no graph of its text reads the DiT's file")
            }
            report.add(reference, name, made.floats, half: half.float32(name).map(Array.init), columns: made.shape.last ?? 1)
        }
        let e = try await evaluation(family, check, reference: reference, path: dit,
                                     loras: loras, encoder: encoder, info: try invocation.goldens.manifest(sized(referenceFile, invocation)))
        if lora.bare == true {
            // The publisher's run is without the LoRA: its distance from the reference without it, on the worst latent channel.
            guard let float = check.stacks["float"] else { throw ProgramError("\(family.rawValue) dit-lora: the DiT's float reference") }
            let base = try invocation.goldens.open(sized(float.reference, invocation) + ".safetensors")
            guard let alone = base.float32(check.output), let halfAlone = half.float32(halfRun.tensor ?? check.output) else {
                throw Skip("\(base.path): no \(check.output), or its run's")
            }
            let tokens = e.over != nil
            let ours = tokens ? Latent.tokens(planes: e.output, channels: e.planes) : e.output
            let columns = tokens ? e.planes : e.height * e.width
            let bar = channelError(Array(halfAlone), alone, columns: columns).worst
            let moved = channelError(Array(alone), expected, columns: columns).worst
            let error = channelError(ours, expected, columns: columns), threshold = max(Judge.floor, 1.25 * bar)
            report.add(Measure(boundary: check.output, worst: error.worst, median: error.median, channel: error.channel, atWitness: nil,
                               threshold: threshold, passed: error.worst <= threshold,
                               note: String(format: "\(report.half) without the LoRA %.2e; the LoRA alone %.2e", bar, moved)))
            return report
        }
        // Each boundary the reference and the publisher's run both write (a run of the output alone judges it alone).
        judgeWalk(check, e.read, e.boundaries, e.streams, reference: reference, half: half,
                  named: { reference.tensors[$0] != nil && half.tensors[$0] != nil }, report)
        guard let exact = witness?.float32(check.output) else {
            // Without a witness, per plane against the reference, the publisher's run beside (the dit stage's).
            report.add(reference, check.output, e.output, half: half.float32(halfRun.tensor ?? check.output).map(Array.init), columns: e.height * e.width)
            return report
        }
        report.add(Judge.planes("\(check.output) per plane", engine: e.output, oracle: expected, witness: exact,
                                reference: half.float32(halfRun.tensor ?? check.output).map(Array.init), planes: e.planes))
        return report
    }

    // MARK: - The DiT under a LoRA, without a reference under it

    /// **The change a LoRA brings, the int8 stack's against the float stack's** (`ModelManifest.DiTCheck.LoRA.change`), for a
    /// model with no reference under a LoRA: on each stack, a run under the LoRA then one under it at strength 0 (the
    /// same functions, their factors zeros), each alone, the text's graphs beside the DiT under it from the text check's
    /// own inputs, the DiT given their text.
    static func ditLoRAChange(_ family: Family, _ check: ModelManifest.DiTCheck, _ lora: ModelManifest.DiTCheck.LoRA, _ bars: [String: Double]) -> CheckedStage {
        CheckedStage(
            model: family.rawValue, name: "dit-lora",
            proves: "one evaluation of the DiT at the reference's latent and time under a user's LoRA read in its published file (strength 1, every module applied, the text's graphs beside the DiT under it), the int8 stack's change against the float stack's: what the LoRA moves " + bars.keys.sorted().map { "in \($0), " }.joined() + "at each boundary and in the output",
            sizes: lora.sizes, options: ["--map", "--lora"], oracle: lora.oracle, weights: ["DiT", "the int8 stack's DiT", "the LoRA"],
            rule: "no reference under a LoRA: the change each stack brings (with − at strength 0), the int8 stack's against the float stack's; each output of the text it names within its bar; each boundary and the output within the floor two rounded runs leave, √(2 (ε_bf16² + ε_W8A8²)) · rms(out), each ε its version's reference's own deviation there; a boundary whose change stands under that floor is said, not judged"
        ) { invocation in
            try await runDiTLoRAChange(family, check, bars, invocation)
        }
    }

    static func runDiTLoRAChange(_ family: Family, _ check: ModelManifest.DiTCheck, _ bars: [String: Double], _ invocation: Invocation) async throws -> Report {
        let report = Report(title: "\(family.rawValue) dit-lora \(invocation.size)")
        guard let floatStack = check.stacks["float"], let int8Stack = check.stacks["int8"] else {
            throw ProgramError("\(family.rawValue) dit-lora: a change needs the DiT's references of both versions")
        }
        let int8Path = try invocation.ditMap(of: family, int8: true)
        let floatPath = try Library.processWide.map(family.judged(.dit, in: .float))
        guard FileManager.default.fileExists(atPath: floatPath) else { throw Skip("map missing: \(floatPath) — installed by the app") }
        let folder = Library.processWide.loraFolder(family)
        guard let path = invocation.extras["--lora"]
                ?? (try? FileManager.default.contentsOfDirectory(atPath: folder))?.filter({ $0.hasSuffix(".safetensors") }).sorted().first.map({ folder + "/" + $0 })
        else { throw Skip("no LoRA in \(folder): --lora FILE") }
        let file = try LoRAFile(path)
        let unapplied = file.unapplied(by: LoRAStack.modules(of: family))
        report.add(Judge.holds("recognized", file.family() == family && unapplied.isEmpty,
                               note: "\((path as NSString).lastPathComponent): \(file.modules.count) modules, rank \(file.ranks.largest); \(unapplied.count) not applied"))
        let float = try invocation.goldens.open(sized(floatStack.reference, invocation) + ".safetensors")
        let int8 = try invocation.goldens.open(sized(int8Stack.reference, invocation) + ".safetensors")
        let bf16 = try half(floatStack.half, invocation), w8a8 = try half(int8Stack.half, invocation)
        let names = check.boundaries.map(\.[0]).filter { float.tensors[$0] != nil } + [check.output]

        let loras = LoRAStack(entries: [(file, 1)]), zeroed = LoRAStack(entries: [(file, 0)])
        /// One run of the stack whose DiT lies at `dit`: the text's graphs beside it, then the evaluation from the
        /// float stack's latent and time (both references were written from them).
        func run(_ loras: LoRAStack, int8: Bool, dit: String) async throws -> [String: [Float]] {
            let module = try textModule(family, try model(family, int8: int8, path: dit))
            var (out, given) = try await textUnder(family, module, loras, version: "float", invocation)
            let e = try await evaluation(family, check, reference: float, path: dit, loras: loras, text: given)
            out[check.output] = e.output
            for (name, values) in e.read { out[name] = values }
            return out
        }
        func change(int8: Bool, dit: String) async throws -> [String: [Float]] {
            let adapted = try await run(loras, int8: int8, dit: dit), bare = try await run(zeroed, int8: int8, dit: dit)
            var out: [String: [Float]] = [:]
            for (n, a) in adapted { if let b = bare[n] { out[n] = zip(a, b).map { $0 - $1 } } }
            return out
        }
        let s = try await change(int8: false, dit: floatPath), c = try await change(int8: true, dit: int8Path)
        for n in bars.keys.sorted() + names {
            guard let cs = c[n], let ss = s[n], cs.count == ss.count else { report.add(Judge.missing(n + " change")); continue }
            var e = 0.0, m = 0.0
            for i in ss.indices { let x = Double(cs[i] - ss[i]); e += x * x; m += Double(ss[i]) * Double(ss[i]) }
            let error = (e / max(m, .leastNormalMagnitude)).squareRoot(), size = (m / Double(ss.count)).squareRoot()
            if let bar = bars[n] {
                report.add(Judge.bound(n + " change", error, bar, unit: "relative", note: String(format: "the change's rms %.3g on the float stack", size)))
                continue
            }
            guard let floor = changeFloor(n, float: float, bf16: bf16, int8: int8, w8a8: w8a8) else { throw Skip("\(n): missing from the DiT's references") }
            // In the change's own units: a wrong factor gives about 1, the floor's share of the change is the bar.
            if size <= floor {
                report.add(Judge.bound(n + " change, said", error, .infinity, unit: "relative",
                                       note: String(format: "the change's rms %.3g under the rounding floor %.3g: a wrong factor would not show", size, floor)))
            } else {
                report.add(Judge.bound(n + " change", error, floor / max(size, .leastNormalMagnitude), unit: "relative",
                                       note: String(format: "the change's rms %.3g on the float stack, the rounding floor %.3g", size, floor)))
            }
        }
        return report
    }

    /// **The text's graphs that read the DiT's file** (`GraphTextModule.adapted`), each under `loras` from the text check's
    /// own inputs (`version`'s where its graph is written apart): their outputs by the oracle's names, and the text the
    /// DiT reads where the last graph is one of them. A model with no text check: its last graph alone, given `states`.
    static func textUnder(_ family: Family, _ module: GraphTextModule, _ loras: LoRAStack, version: String,
                          states: ModelManifest.TrajectoryCheck.Tensor? = nil, _ invocation: Invocation) async throws -> (out: [String: [Float]], last: FloatTensor?) {
        let text = family.traits.manifest.checks?.text
        var out: [String: [Float]] = [:], given: FloatTensor?
        for (i, g) in module.text.graphs.enumerated() where module.adapted(g) {
            if text == nil, let states {
                guard i == module.text.graphs.count - 1, g.inputs.count == 1, let input = g.inputs.keys.first else {
                    throw ProgramError("\(g.graph): more than the states before it, or not the text's last")
                }
                let outputs = try await module.outputs(i, given: [input: try tensor(states.tensor, of: try invocation.goldens.open(states.file), masks: nil)], loras: loras)
                given = outputs[try GraphText.carried(g, outputs: outputs.keys.sorted())]
                continue
            }
            guard let text, i < text.graphs.count else { throw ProgramError("\(family.rawValue): the text check names no graph \(g.graph)") }
            let c = text.graphs[i]
            guard let inputs = c.stacks?[version]?.inputs ?? text.reference else { throw ProgramError("\(family.rawValue): no inputs of \(c.output) for the \(version)") }
            let source = try invocation.goldens.open(inputs + ".safetensors")
            let outputs = try await module.outputs(i, given: try c.inputs.mapValues { try tensor($0, of: source, masks: text.masks) }, loras: loras)
            for (name, oracle) in try judged(c, g, outputs.keys.sorted()) { out[oracle] = outputs[name]!.floats }
            if i == module.text.graphs.count - 1 { given = outputs[try GraphText.carried(g, outputs: outputs.keys.sorted())] }
        }
        return (out, given)
    }

    /// **The floor a change is judged against**: two runs whose inputs differ by far more than an ulp round independently,
    /// so a stack's change (with − without) carries √2 · ε · rms(out), ε its own reference's deviation there (bf16 for
    /// the float stack, W8A8 for the int8 stack); the two stacks' changes differ by √(2 (ε_s² + ε_c²)) · rms(out). A wrong
    /// factor, basis or row gives an error of the change's own size: seen where the change stands above the floor, said
    /// where it does not.
    static func changeFloor(_ name: String, float: SafeTensors, bf16: SafeTensors, int8: SafeTensors, w8a8: SafeTensors) -> Double? {
        func deviation(_ run: SafeTensors, _ reference: SafeTensors) -> Double? {
            guard let r = run.float32(name), let f = reference.float32(name), r.count == f.count else { return nil }
            var e = 0.0, m = 0.0
            for i in f.indices { let x = Double(r[i] - f[i]); e += x * x; m += Double(f[i]) * Double(f[i]) }
            return (e / max(m, .leastNormalMagnitude)).squareRoot()
        }
        guard let es = deviation(bf16, float), let ec = deviation(w8a8, int8), let out = float.float32(name) else { return nil }
        let rms = (out.reduce(0) { $0 + Double($1) * Double($1) } / Double(out.count)).squareRoot()
        return (2 * (es * es + ec * ec)).squareRoot() * rms
    }
}
