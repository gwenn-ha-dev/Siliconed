import Darwin
import Foundation

/// **A safetensors header, judged once for whoever reads one**: a file opened for its tensors, a header read alone, the
/// first bytes of a file that is not here yet. Every number comes from the file: each is bounded before it is used and
/// every product checked, so that a file that lies is refused by name instead of trapping or pointing outside itself.
extension SafeTensors {
    /// Why a file cannot be read, told apart so that a client can say it in its own words.
    public enum Unreadable: Error, Equatable, CustomStringConvertible {
        /// No file at this path.
        case absent(String)
        /// The system refused it (`call`: open, fstat, pread or mmap), with its `errno`.
        case system(String, call: String, code: Int32)
        /// It is not a safetensors file, or its header lies.
        case header(String, String)
        public var description: String {
            switch self {
            case .absent(let path): "\(path): no such file"
            case let .system(path, call, code): "\(path): \(call): \(String(cString: strerror(code)))"
            case let .header(path, why): "\(path): header: \(why)"
            }
        }
    }

    static let metadataKey = "__metadata__"

    /// The format's own ceiling on the JSON header (100 MB): no real file comes near it, and it keeps a forged length from
    /// being allocated.
    public static let maximumHeader = 100_000_000

    /// **The JSON header's length the first eight bytes declare** (little-endian), when the format allows it in a file of
    /// `fileSize` bytes: under `maximumHeader`, within the file; nil otherwise.
    public static func headerLength(_ declared: UInt64, fileSize: Int) -> Int? {
        guard let n = Int(exactly: UInt64(littleEndian: declared)), n <= maximumHeader, n <= fileSize - 8 else { return nil }
        return n
    }

    /// **A file's JSON header alone** (what a trainer declared, the types of its tensors); nil when it has none the format
    /// allows.
    public static func header(_ path: String) -> [String: Any]? {
        guard let fd = try? opened(path) else { return nil }
        defer { close(fd) }
        return (try? header(fd, path))?.json
    }

    /// **Whether the file ends before the data its header announces**: a download or a copy cut short.
    public static func isCutShort(_ path: String) -> Bool {
        guard let fd = try? opened(path) else { return false }
        defer { close(fd) }
        guard let head = try? header(fd, path) else { return false }
        return head.json.values.contains { value in
            ((value as? [String: Any])?["data_offsets"] as? [Int])?.last.map { $0 > head.dataBytes } ?? false
        }
    }

    /// `shape`'s element count times `width`; nil if a dimension is negative or the product does not fit an `Int`, that of
    /// the others where one is 0: whoever multiplies some of them alone stays within an `Int` too.
    public static func byteCount(_ shape: [Int], width: Int) -> Int? {
        var n = width
        for d in shape where d != 0 {
            let (p, overflow) = n.multipliedReportingOverflow(by: d)
            guard d >= 0, !overflow else { return nil }
            n = p
        }
        return shape.contains(0) ? 0 : n
    }

    static func opened(_ path: String) throws -> Int32 {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { throw errno == ENOENT ? Unreadable.absent(path) : .system(path, call: "open", code: errno) }
        return fd
    }

    /// Bytes of one element of `dtype`; nil for a type of blocks (`GGUF.Blocks`) and for one unknown.
    static func width(_ dtype: String) -> Int? {
        switch dtype {
        case "F64", "I64", "U64": 8
        case "F32", "I32", "U32": 4
        case "F16", "BF16", "I16", "U16": 2
        case "F8_E4M3", "F8_E5M2", "F8_E8M0", "I8", "U8", "BOOL": 1
        default: nil
        }
    }

    /// The header of the open file `fd`, a safetensors' or a GGUF's (`GGUF`): its JSON, where its data starts, how many bytes of data follow.
    static func header(_ fd: Int32, _ path: String) throws -> (json: [String: Any], base: Int, dataBytes: Int) {
        var info = stat()
        guard fstat(fd, &info) == 0 else { throw Unreadable.system(path, call: "fstat", code: errno) }
        let size = Int(info.st_size)
        guard size > 8 else { throw Unreadable.header(path, "\(size) bytes, too short to be a \(path.lowercased().hasSuffix(".gguf") ? "GGUF" : "safetensors") file") }
        var declared: UInt64 = 0
        guard pread(fd, &declared, 8, 0) == 8 else { throw Unreadable.system(path, call: "pread", code: errno) }
        if withUnsafeBytes(of: declared, { $0.prefix(4).elementsEqual(GGUF.magic) }) { return try GGUF.header(fd, path, size: size) }
        // Its format is read in its first bytes, never in its name; the name only words the refusal.
        let saysGGUF = path.lowercased().hasSuffix(".gguf")
        guard let length = headerLength(declared, fileSize: size) else {
            if saysGGUF { throw Unreadable.header(path, "it does not begin as a GGUF file does") }
            throw Unreadable.header(path, "length \(declared) (the file has \(size) bytes; the format allows \(maximumHeader) bytes of header at most)")
        }
        var bytes = [UInt8](repeating: 0, count: length)
        guard pread(fd, &bytes, length, 8) == length else { throw Unreadable.system(path, call: "pread", code: errno) }
        guard let json = try? JSONSerialization.jsonObject(with: Data(bytes)) as? [String: Any] else {
            if saysGGUF { throw Unreadable.header(path, "it does not begin as a GGUF file does") }
            throw Unreadable.header(path, "not a JSON object")
        }
        return (json, 8 + length, size - 8 - length)
    }

    /// The header's entry `name`, its bytes within the file's data and as many as its shape and its type say.
    static func entry(_ name: String, _ value: Any, dataBytes: Int, _ path: String) throws -> (dtype: String, shape: [Int], start: Int, end: Int) {
        func refused(_ why: String) -> Unreadable { .header(path, "\(name): \(why)") }
        guard let d = value as? [String: Any], let dtype = d["dtype"] as? String, let shape = d["shape"] as? [Int],
              let offsets = d["data_offsets"] as? [Int], offsets.count == 2 else { throw refused("incomplete") }
        let blocks = GGUF.Blocks(rawValue: dtype), width = width(dtype)
        guard blocks != nil || width != nil else { throw refused("unknown dtype \(dtype)") }
        let (start, end) = (offsets[0], offsets[1])
        guard 0 <= start, start <= end, end <= dataBytes else { throw refused("data_offsets \(offsets) outside the \(dataBytes) bytes of data") }
        // Twice the widest element: a side its reader doubles (two codes a byte) or lengthens still fits, on a tensor of no byte too.
        guard byteCount(shape, width: 16) != nil else { throw refused("shape \(shape) as \(dtype) is not a size") }
        // Blocks lie one after the other whatever the axes (`GGUF.header` judged their rows as ggml has them).
        guard let expected = blocks.map({ b in byteCount(shape, width: 1).flatMap { b.size([$0]) } }) ?? byteCount(shape, width: width ?? 0) else { throw refused("shape \(shape) as \(dtype) is not a size") }
        guard end - start == expected else { throw refused("\(end - start) bytes for \(shape) as \(dtype)") }
        return (dtype, shape, start, end)
    }
}
