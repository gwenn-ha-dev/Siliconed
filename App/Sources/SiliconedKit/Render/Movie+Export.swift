import AVFoundation
import Foundation
import Measurement

// **A finished movie written in another format than the render's** (« Export… », `silicontrol save`). A render keeps one
// file, in the codec chosen before it: exported in that one, it leaves as it is, bit for bit. In another, its frames are
// decoded and encoded again, a second generation: a ProRes made from an HEVC film edits well and shows no more than that
// film did. The sound always comes from the WAV of the render's own samples, never from the movie's AAC.
//
// Keeping every film in ProRes would spare the second generation, for 6 to 30 times the memory and the network's share.

extension Movie.Sound {
    /// The samples back from the WAV this app writes (`wav`), and from no other: its header is 58 bytes, always the same.
    package init?(wav: Data) {
        let bytes = [UInt8](wav)
        func number(_ at: Int, _ count: Int) -> Int { (0..<count).reduce(0) { $0 | Int(bytes[at + $1]) << (8 * $1) } }
        guard bytes.count > 58, String(decoding: bytes[8..<16], as: UTF8.self) == "WAVEfmt ", number(20, 2) == 3 else { return nil }
        let channels = number(22, 2), rate = number(24, 4), n = channels > 0 ? (bytes.count - 58) / (4 * channels) : 0
        guard n > 0, rate > 0 else { return nil }
        var planes = [Float](repeating: 0, count: n * channels)
        bytes.withUnsafeBytes { raw in
            for i in 0..<n { for c in 0..<channels { planes[c * n + i] = raw.loadUnaligned(fromByteOffset: 58 + 4 * (i * channels + c), as: Float.self) } }
        }
        self.init(samples: planes, channels: channels, rate: rate)
    }

    /// **The sound as an M4A**: AAC at the rate a movie's own track has, in the MP4 container of a sound alone.
    package func m4a() throws -> Data {
        let file = Scratch.file("m4a")
        defer { try? FileManager.default.removeItem(at: file) }
        guard let layout = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(rate), channels: AVAudioChannelCount(channels), interleaved: false),
              let buffer = AVAudioPCMBuffer(pcmFormat: layout, frameCapacity: AVAudioFrameCount(count)), let planes = buffer.floatChannelData
        else { throw EngineError.videoWriteFailed(file: file.path) }
        buffer.frameLength = AVAudioFrameCount(count)
        samples.withUnsafeBufferPointer { s in for c in 0..<channels { planes[c].update(from: s.baseAddress! + c * count, count: count) } }
        // The file is whole once closed: in a scope of its own, before it is read.
        do {
            let out = try AVAudioFile(forWriting: file, settings: [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: rate,
                                                                   AVNumberOfChannelsKey: channels, AVEncoderBitRateKey: Movie.soundBitRate],
                                      commonFormat: .pcmFormatFloat32, interleaved: false)
            try out.write(from: buffer)
        }
        return try Data(contentsOf: file)
    }
}

extension Movie.File {
    /// **The movie in `format`**: itself when it is its own, else its frames decoded and encoded again, its sound from the WAV.
    /// One frame at a time, as a render writes them.
    package func converted(to format: Movie.Format) async throws -> Movie.File {
        guard format != self.format else { return self }
        let source = Scratch.file(self.format.fileExtension), target = Scratch.file(format.fileExtension)
        defer { for file in [source, target] { try? FileManager.default.removeItem(at: file) } }
        try data.write(to: source)
        let asset = AVURLAsset(url: source)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw EngineError.videoWriteFailed(file: target.path) }
        let size = try await track.load(.naturalSize)
        let reader = try AVAssetReader(asset: asset)
        let pictures = reader.outputProvider(for: AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]))
        let movie = try Movie(path: target.path, width: Int(size.width), height: Int(size.height), framesPerSecond: framesPerSecond,
                              format: format, sound: sound.flatMap { Movie.Sound(wav: $0) })
        do {
            try reader.start()
            while let sample = try await pictures.next() {
                try Task.checkCancellation()
                guard case .pixelBuffer(let picture) = sample.content else { continue }
                try await movie.append(picture)
            }
            // Fewer frames than the film has is a reading that stopped: never a shorter film handed over as whole.
            guard movie.count == frames else { throw EngineError.videoWriteFailed(file: target.path) }
            try await movie.finish()
        } catch {
            reader.cancelReading()
            movie.cancel()
            throw error
        }
        return Movie.File(data: try Data(contentsOf: target), frames: frames, framesPerSecond: framesPerSecond, format: format, sound: sound)
    }
}
