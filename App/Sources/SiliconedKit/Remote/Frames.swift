import Foundation

/// **What travels between two Macs, cut into frames** on one TCP stream (TLS above it, once paired).
/// Two kinds: a message (a small `Codable`, in JSON) and a piece of a blob (a PNG of a few megabytes,
/// a reference image). The point is the order of sending: a blob goes out in 64 KiB pieces, and any
/// message waiting is sent between two pieces — the preview and the progress of a render never wait
/// behind an image coming down.
///
///     frame = kind u8 ‖ flags u8 ‖ length u32 (big-endian) ‖ payload
///       kind 0, message:  payload = JSON
///       kind 1, piece:    payload = blob id u32 ‖ bytes ; flags bit 0 = last piece
///       kind 2, stream:   payload = stream id u32 ‖ bytes ; flags bit 0 = last piece (`Upload.swift`)
///
/// **A blob is whole in memory** on both sides (a PNG: megabytes; with a video's movie and sound, about 100 MiB at most; bounded by its assembler). **A stream is
/// never**: a file of several GB goes out as it is read, one piece pulled from its source when the
/// network took the last, and comes in as it is written (`StreamSource`, `RemoteChannel.streams`).
/// Messages go first, then blob pieces, then stream pieces: an upload yields to a PNG coming down.
///
/// **The stream comes from the network**: a length is bounded before anything is allocated, a blob
/// is bounded as it grows, and an unknown kind ends the session rather than being skipped.

// MARK: - A frame

package struct Frame: Equatable, Sendable {
    package enum Kind: UInt8, Sendable { case message = 0, piece = 1, stream = 2 }

    package let kind: Kind
    package let flags: UInt8
    package let payload: Data

    package static let headerSize = 6
    /// A message is small; a piece is `Outbox.pieceSize` plus its id. Anything longer is refused from the network.
    package static let maximumPayload = 1 << 20

    /// Whether `message` goes in one frame: judged before it is sent, for the side that reads a longer one ends the session.
    package static func carries(_ message: Data) -> Bool { message.count <= maximumPayload }

    package init(kind: Kind, flags: UInt8 = 0, payload: Data) {
        self.kind = kind; self.flags = flags; self.payload = payload
    }

    package var bytes: Data {
        var d = Data([kind.rawValue, flags])
        d.append(contentsOf: Frame.bigEndian(UInt32(payload.count)))
        d.append(payload)
        return d
    }

    static func bigEndian(_ v: UInt32) -> [UInt8] {
        [UInt8(v >> 24), UInt8(v >> 16 & 0xff), UInt8(v >> 8 & 0xff), UInt8(v & 0xff)]
    }

    static func readBigEndian(_ d: Data, at i: Data.Index) -> UInt32 {
        d[i..<i + 4].reduce(UInt32(0)) { $0 << 8 | UInt32($1) }
    }
}

package enum FrameFailure: Error, Equatable, Sendable {
    case unknownKind(UInt8)
    case tooLong(Int)
    /// A piece shorter than its blob id.
    case truncatedPiece
    case blobTooLarge(id: UInt32)
    case tooManyBlobs
    /// A piece where no blob is taken: on a pairing, or before a session's `join` — whoever sends it has proved nothing,
    /// and a blob is held in memory until whole.
    case unexpectedBlob
}

extension Frame {
    /// A stream frame's id, bytes and last flag.
    package func streamPiece() throws(FrameFailure) -> (id: UInt32, bytes: Data, last: Bool) {
        guard payload.count >= 4 else { throw .truncatedPiece }
        return (Frame.readBigEndian(payload, at: payload.startIndex), Data(payload.dropFirst(4)), flags & 1 != 0)
    }
}

/// **Where a stream's bytes come from**, pulled one piece at a time by the channel's queue — the file
/// is read as it goes out, never whole. `next` throwing abandons the stream (the source says why to its
/// owner itself); `close` is called once the stream is over, abandoned, or the channel is.
package protocol StreamSource: AnyObject, Sendable {
    func next(_ limit: Int) throws -> (bytes: Data, last: Bool)
    func close()
}

// MARK: - Reading

/// Frames out of the bytes as they arrive, in any cut.
package struct FrameReader: Sendable {
    private var buffer = Data()
    /// Where the next frame starts: the frames before it are read. The rest of the buffer moves to its head once per
    /// `append`, not once per frame — a read of 256 KiB holds a hundred small messages.
    private var offset = 0
    private let maximumPayload: Int

    package init(maximumPayload: Int = Frame.maximumPayload) { self.maximumPayload = maximumPayload }

    package mutating func append(_ bytes: Data) {
        if offset > 0 {
            buffer = Data(buffer[(buffer.startIndex + offset)...])
            offset = 0
        }
        buffer.append(bytes)
    }

    /// The next whole frame, or `nil` until more bytes arrive.
    package mutating func next() throws(FrameFailure) -> Frame? {
        guard buffer.count - offset >= Frame.headerSize else { return nil }
        let s = buffer.startIndex + offset
        guard let kind = Frame.Kind(rawValue: buffer[s]) else { throw .unknownKind(buffer[s]) }
        let length = Int(Frame.readBigEndian(buffer, at: s + 2))
        guard length <= maximumPayload else { throw .tooLong(length) }
        guard buffer.count - offset >= Frame.headerSize + length else { return nil }
        let payload = Data(buffer[(s + Frame.headerSize)..<(s + Frame.headerSize + length)])
        let flags = buffer[s + 1]
        offset += Frame.headerSize + length
        return Frame(kind: kind, flags: flags, payload: payload)
    }
}

/// Blobs put back together from their pieces, each bounded. **Each byte is copied once**: a blob's pieces are kept as
/// they came (each frame's payload, its own already) and joined when the last one arrives. Appending each piece to the
/// blob held in the dictionary copied the whole blob at every piece (the copy out of the dictionary was not unique):
/// quadratic, ≈ 1 GB of copies for a 1024² image from the worker, 19 GB at 2048².
package struct BlobAssembler: Sendable {
    package let maximumSize: Int
    package let maximumOpen: Int
    private var open: [UInt32: (pieces: [Data], count: Int)] = [:]
    /// The bytes written into the blobs handed so far: each blob's, once.
    package private(set) var copied = 0

    /// 64 MiB covers a 4096² PNG (about 20 MB) three times over.
    package init(maximumSize: Int = 64 << 20, maximumOpen: Int = 8) {
        self.maximumSize = maximumSize; self.maximumOpen = maximumOpen
    }

    /// A piece; returns the whole blob when this was its last piece.
    package mutating func receive(_ f: Frame) throws(FrameFailure) -> (id: UInt32, data: Data)? {
        guard f.payload.count >= 4 else { throw .truncatedPiece }
        let id = Frame.readBigEndian(f.payload, at: f.payload.startIndex)
        if open[id] == nil {
            guard open.count < maximumOpen else { throw .tooManyBlobs }
            open[id] = ([], 0)
        }
        open[id]!.count += f.payload.count - 4
        guard open[id]!.count <= maximumSize else { open[id] = nil; throw .blobTooLarge(id: id) }
        open[id]!.pieces.append(f.payload.dropFirst(4))
        guard f.flags & 1 != 0, let blob = open.removeValue(forKey: id) else { return nil }
        var whole = Data(capacity: blob.count)
        for piece in blob.pieces { whole.append(piece) }
        copied += whole.count
        return (id, whole)
    }
}

// MARK: - Sending

/// What waits to go out: messages first, in order; blobs one piece at a time, in order, between them.
package struct Outbox: Sendable {
    package static let pieceSize = 64 << 10

    private var messages: [Data] = []
    private var blobs: [(id: UInt32, data: Data, offset: Int)] = []
    private var streams: [(id: UInt32, source: any StreamSource)] = []

    package init() {}

    package var isEmpty: Bool { messages.isEmpty && blobs.isEmpty && streams.isEmpty }

    package mutating func send(message json: Data) { messages.append(json) }

    package mutating func send(blob data: Data, id: UInt32) { blobs.append((id, data, 0)) }

    package mutating func send(stream source: any StreamSource, id: UInt32) { streams.append((id, source)) }

    /// Drops a stream (its source is closed), whether it started or not.
    package mutating func cancel(stream id: UInt32) {
        for s in streams where s.id == id { s.source.close() }
        streams.removeAll { $0.id == id }
    }

    package mutating func closeStreams() {
        for s in streams { s.source.close() }
        streams = []
    }

    /// The next frame to write.
    package mutating func next() -> Frame? {
        if !messages.isEmpty { return Frame(kind: .message, payload: messages.removeFirst()) }
        guard !blobs.isEmpty else { return nextStreamPiece() }
        let b = blobs[0]
        let end = min(b.offset + Self.pieceSize, b.data.count)
        let last = end == b.data.count
        let s = b.data.startIndex
        var payload = Data(Frame.bigEndian(b.id))
        payload.append(b.data[(s + b.offset)..<(s + end)])
        if last { blobs.removeFirst() } else { blobs[0].offset = end }
        return Frame(kind: .piece, flags: last ? 1 : 0, payload: payload)
    }

    /// One piece of the first stream, pulled now: only this one is in memory.
    private mutating func nextStreamPiece() -> Frame? {
        while let s = streams.first {
            do {
                let (bytes, last) = try s.source.next(Self.pieceSize)
                var payload = Data(Frame.bigEndian(s.id))
                payload.append(bytes)
                if last { s.source.close(); streams.removeFirst() }
                return Frame(kind: .stream, flags: last ? 1 : 0, payload: payload)
            } catch {
                s.source.close()
                streams.removeFirst()
            }
        }
        return nil
    }
}

/// **The JSON a frame's message is written in**, between two Macs and between the app and its worker. A float that is
/// not finite (a NaN among a render's timings) is written as a string and read back as itself: the default encoder
/// refuses it, and the message was dropped without a word — the other end waited for it, the app until its 600 s fuse,
/// with the image it carried. A message with no such float is the same bytes as before.
package enum WireJSON {
    private static let strategy = (positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")

    package static func encode<M: Encodable>(_ message: M) throws -> Data {
        let e = JSONEncoder()
        e.userInfo[SharedTexts.key] = SharedTexts()
        e.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: strategy.positiveInfinity,
                                                                negativeInfinity: strategy.negativeInfinity, nan: strategy.nan)
        return try e.encode(message)
    }

    package static func decode<M: Decodable>(_ type: M.Type, from data: Data) throws -> M {
        let d = JSONDecoder()
        d.userInfo[SharedTexts.key] = SharedTexts()
        d.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: strategy.positiveInfinity,
                                                                  negativeInfinity: strategy.negativeInfinity, nan: strategy.nan)
        return try d.decode(type, from: data)
    }
}

/// The texts a message has said so far, by their rank: one a message, read and written on its coder's thread alone.
private final class SharedTexts: @unchecked Sendable {
    static let key = CodingUserInfoKey(rawValue: "siliconed.texts")!
    var said: [String] = []
    var ranks: [String: Int] = [:]
}

/// **A text that a message says of many jobs, written once**: whole the first time, then its rank among the texts already
/// said — a queue of 64 renders of one long prompt weighs that prompt, not 64 times it. By `WireJSON` alone, whose two ends
/// go through a message in the same order (its types' own declarations; none keeps such a text in a dictionary); any other
/// coder writes the text.
@propertyWrapper
package struct SharedText: Codable, Equatable, Sendable {
    package var wrappedValue: String
    package init(wrappedValue: String) { self.wrappedValue = wrappedValue }

    package init(from decoder: any Decoder) throws {
        let c = try decoder.singleValueContainer()
        guard let texts = decoder.userInfo[SharedTexts.key] as? SharedTexts else { wrappedValue = try c.decode(String.self); return }
        if let rank = try? c.decode(Int.self) {
            guard texts.said.indices.contains(rank) else {
                throw DecodingError.dataCorruptedError(in: c, debugDescription: "text \(rank) of \(texts.said.count)")
            }
            wrappedValue = texts.said[rank]
        } else {
            wrappedValue = try c.decode(String.self)
            texts.said.append(wrappedValue)
        }
    }

    package func encode(to encoder: any Encoder) throws {
        var c = encoder.singleValueContainer()
        guard let texts = encoder.userInfo[SharedTexts.key] as? SharedTexts else { try c.encode(wrappedValue); return }
        if let rank = texts.ranks[wrappedValue] { try c.encode(rank); return }
        texts.ranks[wrappedValue] = texts.ranks.count
        try c.encode(wrappedValue)
    }
}
