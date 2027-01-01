import Foundation
import Testing
@testable import SiliCore

/// An index said again takes its first row's bytes, made once, whatever lies between.
@Test func aRowSaidAgainIsMadeOnce() {
    let ids = [7, 3, 3, 9, 7, 3], row = 5
    var made: [Int] = [], out = [UInt8](repeating: 0, count: ids.count * row)
    out.withUnsafeMutableBytes { p in
        GraphTraced.eachOnce(ids, row: row, into: p.baseAddress!) { id, into in
            made.append(id)
            for i in 0..<row { into.storeBytes(of: UInt8(id * 10 + i), toByteOffset: i, as: UInt8.self) }
        }
    }
    #expect(made == [7, 3, 9])
    #expect(out == ids.flatMap { id in (0..<row).map { UInt8(id * 10 + $0) } })
}

/// **A row of rotated codes is turned to the bit of its definition**: each output the sum of its group's products in the
/// inputs' order, over 16.
@Test func aRowIsTurnedToTheBitOfItsDefinition() {
    let group = Aicode.rotationGroup, h = Aicode.convrotMatrix().entries.map(Float.init)
    let row = (0..<2 * group).map { Float(($0 * 73 + $0 / 7 * 31) % 255 - 127) * 0.0123 }
    var out = [Float](repeating: .nan, count: row.count)
    GraphTraced.turn(row, into: &out)
    let want = (0..<row.count).map { k -> Float in
        var sum: Float = 0
        for i in 0..<group { sum += row[k / group * group + i] * h[i * group + k % group] }
        return sum / 16
    }
    #expect(out.map(\.bitPattern) == want.map(\.bitPattern))
}

/// A module whose name carries its bytes' digest is built once a process, and again if its file is gone; one under a
/// name its client chose, at every asking.
@Test func anAssetNamedByItsBytesIsCheckedOnce() throws {
    var m = Aicode.Module(arguments: [("x", Aicode.tensor([4, 4], .f16))])
    let b = m.body
    m.outputs = [("y", b.binary(.add, m.argument("x"), b.scalar(Double(Int.random(in: 1...1000)) / 1024, .f16)))]
    let module = m
    var built = 0
    func asked(_ name: String) throws -> URL { try Functions.asset(name) { built += 1; return module } }

    let digest = Functions.name(module, prefix: "test-once")
    let url = try asked(digest)
    defer { try? FileManager.default.removeItem(at: url) }
    #expect(try asked(digest).path == url.path && built == 1)
    try FileManager.default.removeItem(at: url)
    _ = try asked(digest)
    #expect(built == 2 && FileManager.default.fileExists(atPath: url.appendingPathComponent("main.hash").path))

    let chosen = "test-once-chosen-\(UUID().uuidString)"
    let other = try asked(chosen)
    defer { try? FileManager.default.removeItem(at: other) }
    _ = try asked(chosen)
    #expect(built == 4)
}

/// An asset whose bytecode is gone or cut short is written again, its `main.hash` still there: under a name of its
/// bytes, checked already or not, and under one its client chose.
@Test func anAssetWithoutItsBytecodeIsWrittenAgain() throws {
    var m = Aicode.Module(arguments: [("x", Aicode.tensor([4, 4], .f16))])
    let b = m.body
    m.outputs = [("y", b.binary(.add, m.argument("x"), b.scalar(Double(Int.random(in: 1...1000)) / 1024, .f16)))]
    let module = m, digest = Functions.name(module, prefix: "test-cut"), chosen = "test-cut-chosen-\(UUID().uuidString)"
    let asked: [(String, () throws -> URL)] = [
        ("checked", { try Functions.asset(digest) { module } }),
        ("named", { Functions.folder.appendingPathComponent("\(try Functions.named(module, prefix: "test-cut")).aimodel") }),
        ("chosen", { try Functions.asset(chosen) { module } }),
    ]
    for (way, asset) in asked {
        let url = try asset(), code = url.appendingPathComponent("main.mlirb"), whole = try Data(contentsOf: code)
        defer { try? FileManager.default.removeItem(at: url) }
        try whole.prefix(whole.count / 2).write(to: code)
        #expect(try asset().path == url.path)
        #expect(try Data(contentsOf: code) == whole, "\(way), cut short")
        try FileManager.default.removeItem(at: code)
        _ = try asset()
        #expect((try? Data(contentsOf: code)) == whole, "\(way), gone")
    }
}

/// An attention's mask of positions as a prefix's is made: a row sees the keys before it and those of its own picture.
private let maskOfBlocks = """
{"schema": 1, "name": "toy.blocks", "published": "bfloat16", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
 "variants": [{"when": [[]], "weights": [],
  "inputs": [{"name": "b", "dtype": "int64", "shape": ["n"], "rows": [0]}],
  "nodes": [{"name": "p", "op": "arange.default", "args": [{"s": "n"}], "out": [{"dtype": "int64", "shape": ["n"], "rows": [0]}]},
            {"name": "pr", "op": "unsqueeze.default", "args": [{"v": "p"}, 1], "out": [{"dtype": "int64", "shape": ["n", 1], "rows": [0]}]},
            {"name": "br", "op": "unsqueeze.default", "args": [{"v": "b"}, 1], "out": [{"dtype": "int64", "shape": ["n", 1], "rows": [0]}]},
            {"name": "bk", "op": "unsqueeze.default", "args": [{"v": "b"}, 0], "out": [{"dtype": "int64", "shape": [1, "n"], "rows": [1]}]},
            {"name": "before", "op": "ge.Tensor", "args": [{"v": "pr"}, {"v": "p"}], "out": [{"dtype": "bool", "shape": ["n", "n"], "rows": [0]}]},
            {"name": "same", "op": "eq.Tensor", "args": [{"v": "br"}, {"v": "bk"}], "out": [{"dtype": "bool", "shape": ["n", "n"], "rows": [0]}]},
            {"name": "picture", "op": "ge.Scalar", "args": [{"v": "br"}, 0], "out": [{"dtype": "bool", "shape": ["n", 1], "rows": [0]}]},
            {"name": "own", "op": "bitwise_and.Tensor", "args": [{"v": "same"}, {"v": "picture"}], "out": [{"dtype": "bool", "shape": ["n", "n"], "rows": [0]}]},
            {"name": "m", "op": "bitwise_or.Tensor", "args": [{"v": "before"}, {"v": "own"}], "out": [{"dtype": "bool", "shape": ["n", "n"], "rows": [0]}]},
            {"name": "m1", "op": "unsqueeze.default", "args": [{"v": "m"}, 0], "out": [{"dtype": "bool", "shape": [1, "n", "n"], "rows": [1]}]},
            {"name": "m2", "op": "unsqueeze.default", "args": [{"v": "m1"}, 1], "out": [{"dtype": "bool", "shape": [1, 1, "n", "n"], "rows": [2]}]},
            {"name": "low", "op": "tril.default", "args": [{"v": "m"}], "out": [{"dtype": "bool", "shape": ["n", "n"], "rows": [0]}]}],
  "outputs": [{"name": "y0", "v": "m2"}, {"name": "y1", "v": "low"}], "classes": {}}]}
"""

/// **A mask read a row at a time is the mask computed whole**, through its views, and where an operation other than a
/// comparison makes it.
@Test func aMaskReadByRowsIsTheMaskComputedWhole() throws {
    let g = try NeutralGraph(Data(maskOfBlocks.utf8)), blocks = [-1, 0, 0, 0, -1, 1, 1, -1], sizes = ["n": blocks.count]
    let p = try g.program(in: g.variant(sizes), at: sizes)
    let given = ["b": HostTensor(element: "int64", shape: [blocks.count], real: blocks.map(Double.init))]
    for v in ["m2", "low"] {
        let whole = try #require(p.tables([v], given: given)[v]), mask = try p.mask(v, given: given)
        #expect(mask.rows == blocks.count && mask.keys == blocks.count)
        #expect((0..<mask.rows).flatMap(mask.row) == whole.real)
    }
    #expect(try p.mask("m2", given: given).row(1) == [1, 1, 1, 1, 0, 0, 0, 0])
}
