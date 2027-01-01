import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import Measurement
import VideoToolbox

// **A video comes out in the format chosen before the render** (`Format`, `Request.videoFormat`): frames in [0, 1] → 8
// bits → HEVC (the default) or H.264, their sound → AAC, in an MP4; or ProRes 422 HQ and its sound as it is (32-bit float
// PCM), in a QuickTime movie — an editor's source. The frames go into it as the decoder makes them: first generation
// whichever; an export in another format is made from that file (`Movie+Export.swift`). The sound is also kept beside, a WAV of its float samples (`File.sound`).
//
// diffusers writes a video with sound by PyAV (`encode_video`): the frames `· 255` rounded, H.264 CRF 18 in yuv420p,
// the sound clipped to [−1, 1] and AAC at its own rate, the file's index at the front (`+faststart`). Ours keeps the
// rounding, the sound's rate and the index's place, and encodes with the Mac's own encoder: HEVC (about half H.264's
// size at the same quality, on every Apple silicon), 4:2:0, tagged BT.709 (a video's colour; a PNG's is sRGB). No
// video of a family whose license forbids it is ever published: the file is played on Macs.
//
// The frames come one at a time, as the decoder makes them, never the whole video: 124 frames of 768 × 1344 would be
// 1.5 GB of floats. The sound is whole from the start (5 s of stereo at 32 kHz is 1.3 MB) and goes in from a task of
// its own: AVAssetWriter interleaves its tracks, and holds a frame until the sound is about a second ahead of it (at
// 768 × 512, the 33rd), so the two inputs are fed side by side, each `append` waiting for the writer to take it.

/// A movie written frame by frame, its sound alongside.
package final class Movie {
    /// **The codec a video is written in**, chosen before the render (`Request.videoFormat`).
    package enum Format: String, Sendable, Codable, CaseIterable {
        /// HEVC 4:2:0 at `quality`, AAC, in an MP4: about half H.264's size at the same quality, on every Apple silicon.
        case hevc
        /// H.264 High 4:2:0 at `quality`, AAC, in an MP4: what every player and every site reads.
        case h264
        /// ProRes 422 HQ, 4:2:2 10 bits, its sound in 32-bit float PCM, in a QuickTime movie: six times HEVC's size on the
        /// probe's noisy frames (`held`), 29 times on `MovieTests`' smooth gradients.
        case proRes = "prores"

        package var fileExtension: String { self == .proRes ? "mov" : "mp4" }
        var fileType: AVFileType { self == .proRes ? .mov : .mp4 }
        var codec: AVVideoCodecType {
            switch self {
            case .hevc: .hevc
            case .h264: .h264
            case .proRes: .proRes422HQ
            }
        }
        /// The encoder's settings past the codec: a quality and a profile for HEVC and H.264; ProRes has its own rate.
        var compression: [String: Any]? {
            switch self {
            case .hevc: [kVTCompressionPropertyKey_Quality as String: Movie.quality, AVVideoProfileLevelKey: kVTProfileLevel_HEVC_Main_AutoLevel as String]
            case .h264: [kVTCompressionPropertyKey_Quality as String: Movie.quality, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel]
            case .proRes: nil
            }
        }
    }

    /// The sound: `channels` planes of `samples.count / channels` samples at `rate`, in [−1, 1].
    package struct Sound: Sendable {
        package let samples: [Float], channels: Int, rate: Int
        package init(samples: [Float], channels: Int, rate: Int) {
            precondition(channels > 0 && !samples.isEmpty && samples.count % channels == 0, "movie: \(samples.count) samples on \(channels) channels")
            (self.samples, self.channels, self.rate) = (samples, channels, rate)
        }
        var count: Int { samples.count / channels }

        /// **A WAV of the samples as they are**: 32-bit IEEE float, interleaved, little-endian (`WAVE_FORMAT_IEEE_FLOAT`,
        /// its `fact` chunk), what every audio editor reads.
        package var wav: Data {
            let n = count, bytes = 4 * n * channels
            var out = Data(capacity: 58 + bytes)
            func word(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } }
            func half(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } }
            out.append(contentsOf: Array("RIFF".utf8)); word(UInt32(50 + bytes)); out.append(contentsOf: Array("WAVE".utf8))
            out.append(contentsOf: Array("fmt ".utf8)); word(18); half(3); half(UInt16(channels)); word(UInt32(rate))
            word(UInt32(4 * rate * channels)); half(UInt16(4 * channels)); half(32); half(0)
            out.append(contentsOf: Array("fact".utf8)); word(4); word(UInt32(n))
            out.append(contentsOf: Array("data".utf8)); word(UInt32(bytes))
            var interleaved = [Float](repeating: 0, count: n * channels)
            for c in 0..<channels { for i in 0..<n { interleaved[i * channels + c] = samples[c * n + i] } }
            interleaved.withUnsafeBytes { out.append(contentsOf: $0) }
            return out
        }
    }

    /// **A finished movie as a render hands it over** (`Engine.Render.movie`): the MP4's bytes, kept in memory as an
    /// image's PNG is, written nowhere until the user saves it.
    package struct File: Sendable, Equatable {
        package let data: Data
        package let frames: Int, framesPerSecond: Int
        package let format: Format
        /// Its sound as a WAV of its float samples (`Sound.wav`): what the movie's AAC was made from. `nil`: a silent movie.
        package let sound: Data?
        package init(data: Data, frames: Int, framesPerSecond: Int, format: Format, sound: Data?) {
            (self.data, self.frames, self.framesPerSecond, self.format, self.sound) = (data, frames, framesPerSecond, format, sound)
        }
        package var seconds: Double { Double(frames) / Double(framesPerSecond) }
    }

    /// The HEVC and H.264 encoders' quality (`kVTCompressionPropertyKey_Quality`, 0 to 1): what `MovieTests` holds above
    /// 40 dB (HEVC at 0.3 falls under).
    static let quality = 0.8
    /// AAC's bit rate: ffmpeg's default for the stereo of diffusers' `encode_video`, which sets none.
    static let soundBitRate = 128_000
    /// Sound samples a buffer handed to the encoder.
    static let soundChunk = 4096

    /// **What a movie of `width × height` frames holds, from its creation to its end**, in bytes: the writer, the pool's
    /// BGRA buffers and the encoder's, born as the first frames go in, none of them allocated before. Measured on the
    /// (124 frames with the render's sound, fed faster than any decoder does, the footprint after each `append`):
    /// 24.9 MiB at 896 × 512, 37.7 at 1344 × 768, still from the 9th frame on; about 15 MiB plus 23.4 bytes a pixel,
    /// bounded above by 16 MiB and 24 bytes a pixel.
    /// The three formats again, other frames, the same way: HEVC 16.2 and 16.0 MiB, H.264 8.4 and 15.6, ProRes
    /// 8.8 and 14.2, all under it. The file is written on disk as it goes and read into memory once the video's decoder
    /// has closed, in what it gave back: 0.14 bytes a pixel a frame in HEVC, 0.8 to 0.9 in ProRes (94 MiB at 1344 × 768), its weight following the picture.
    package static func held(width: Int, height: Int) -> Int { 16 << 20 + 24 * width * height }

    let path: String, width: Int, height: Int, framesPerSecond: Int, format: Format
    private let folder: URL
    let partial: URL
    private let writer: AVAssetWriter
    private let pixels: AVAssetWriterInput.PixelBufferReceiver
    private let soundFeed: Task<Void, any Error>?
    private var frames = 0

    /// A movie of `width × height` frames at `framesPerSecond` in `format`, to be written at `path` (on the temporary
    /// folder's volume, replaced if it exists) once `finish` has run, with `sound` if given (none: a silent movie, no audio track). A movie that fails
    /// before `finish` is let go by `cancel`.
    package init(path: String, width: Int, height: Int, framesPerSecond: Int, format: Format = .hevc, sound: Sound?) throws(EngineError) {
        (self.path, self.width, self.height, self.framesPerSecond, self.format) = (path, width, height, framesPerSecond, format)
        // Written in a folder of its own, moved over at the end, the folder then removed whole:
        // the index moved to the front (`shouldOptimizeForNetworkUse`) leaves the file as first written beside it.
        // In the scratch folder: a process killed meanwhile removes nothing, and only that one is swept (`Scratch`).
        let target = URL(fileURLWithPath: path)
        let place = Scratch.file("movie")
        guard (try? FileManager.default.createDirectory(at: place, withIntermediateDirectories: true)) != nil
        else { throw .videoWriteFailed(file: path) }
        let refused = { () -> EngineError in try? FileManager.default.removeItem(at: place); return .videoWriteFailed(file: path) }
        (folder, partial) = (place, place.appendingPathComponent(target.lastPathComponent))
        do { writer = try AVAssetWriter(outputURL: partial, fileType: format.fileType) } catch { throw refused() }
        writer.shouldOptimizeForNetworkUse = true

        let bt709: [String: Any] = [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                    AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                    AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]
        var settings: [String: Any] = [AVVideoCodecKey: format.codec, AVVideoWidthKey: width, AVVideoHeightKey: height,
                                       AVVideoColorPropertiesKey: bt709]
        if var compression = format.compression {
            compression[AVVideoExpectedSourceFrameRateKey] = framesPerSecond
            settings[AVVideoCompressionPropertiesKey] = compression
        }
        let video = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        guard writer.canAdd(video) else { throw refused() }
        // BGRA: the pool's layout, the one every encoder reads without a conversion of ours.
        pixels = writer.inputPixelBufferReceiver(for: video, pixelBufferAttributes: CVPixelBufferCreationAttributes(
            pixelFormatType: CVPixelFormatType(rawValue: kCVPixelFormatType_32BGRA), size: CVImageSize(width: width, height: height)))
        var receiver: AVAssetWriterInput.SampleBufferReceiver?, pcm: CMAudioFormatDescription?
        if let sound {
            // ProRes's movie keeps the sound as it is; an MP4's is AAC.
            let audio = AVAssetWriterInput(mediaType: .audio, outputSettings: format == .proRes ? [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: sound.rate, AVNumberOfChannelsKey: sound.channels,
                AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsNonInterleaved: false, AVLinearPCMIsBigEndianKey: false,
            ] : [
                AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: sound.rate, AVNumberOfChannelsKey: sound.channels,
                AVEncoderBitRateKey: Self.soundBitRate,
            ])
            do {
                pcm = try CMAudioFormatDescription(audioStreamBasicDescription: AudioStreamBasicDescription(
                    mSampleRate: Float64(sound.rate), mFormatID: kAudioFormatLinearPCM,
                    mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
                    mBytesPerPacket: UInt32(4 * sound.channels), mFramesPerPacket: 1, mBytesPerFrame: UInt32(4 * sound.channels),
                    mChannelsPerFrame: UInt32(sound.channels), mBitsPerChannel: 32, mReserved: 0))
            } catch { throw refused() }
            guard writer.canAdd(audio) else { throw refused() }
            receiver = writer.inputReceiver(for: audio)
        }
        do { try writer.start() } catch { let error = Self.failure(of: writer, path); _ = refused(); throw error }
        writer.startSession(atSourceTime: .zero)
        if let sound, let receiver, let pcm { soundFeed = Task { try await Self.feed(sound, pcm, into: receiver) } }
        else { soundFeed = nil }
    }

    /// **The next frame, `[3, height, width]` in [0, 1]**: rounded to 8 bits as diffusers rounds it, handed to the
    /// encoder when the writer takes it.
    package func append(_ frame: [Float]) async throws(EngineError) {
        let plane = width * height
        precondition(frame.count == 3 * plane, "movie: \(frame.count) values for [3, \(height), \(width)]")
        guard let pool = pixels.pixelBufferPool, var buffer = try? pool.makeMutablePixelBuffer() else { throw failure() }
        buffer.accessUnsafeMutableRawPlaneBytes { planes in
            let (properties, bytes) = planes[0]
            frame.withUnsafeBufferPointer { f in
                for y in 0..<height {
                    let row = bytes.baseAddress!.advanced(by: y * properties.bytesPerRow).assumingMemoryBound(to: UInt8.self)
                    for x in 0..<width {
                        let p = y * width + x
                        row[4 * x] = UInt8(min(max(f[2 * plane + p], 0), 1) * 255 + 0.5)
                        row[4 * x + 1] = UInt8(min(max(f[plane + p], 0), 1) * 255 + 0.5)
                        row[4 * x + 2] = UInt8(min(max(f[p], 0), 1) * 255 + 0.5)
                        row[4 * x + 3] = 255
                    }
                }
            }
        }
        try await append(CVReadOnlyPixelBuffer(buffer))
    }

    /// The frames taken so far.
    var count: Int { frames }

    /// **The next frame, a picture already in the writer's layout** (BGRA): the render's, or one decoded from another movie.
    func append(_ picture: CVReadOnlyPixelBuffer) async throws(EngineError) {
        do {
            try await pixels.append(picture, with: CMTime(value: CMTimeValue(frames), timescale: CMTimeScale(framesPerSecond)))
        } catch { throw failure() }
        frames += 1
    }

    /// **The movie closed and put at `path`**: the frames finished, the sound fed to its end, the file moved over
    /// whatever was there.
    package func finish() async throws(EngineError) {
        pixels.finish()
        do { try await soundFeed?.value } catch { throw failure() }
        await writer.finishWriting()
        guard writer.status == .completed else { throw failure() }
        let target = URL(fileURLWithPath: path)
        defer { try? FileManager.default.removeItem(at: folder) }
        do {
            if FileManager.default.fileExists(atPath: path) { _ = try FileManager.default.replaceItemAt(target, withItemAt: partial) }
            else { try FileManager.default.moveItem(at: partial, to: target) }
        } catch { throw .videoWriteFailed(file: path) }
    }

    /// Everything let go, the partial file removed: a movie stopped before `finish`.
    package func cancel() {
        soundFeed?.cancel()
        if writer.status == .writing { writer.cancelWriting() }
        try? FileManager.default.removeItem(at: folder)
    }

    /// The whole sound to `receiver`, interleaved, a chunk at a time, each `append` waiting for the writer to take it;
    /// finished when whole, or the last frames would wait on it forever.
    private static func feed(_ sound: Sound, _ format: CMAudioFormatDescription,
                             into receiver: AVAssetWriterInput.SampleBufferReceiver) async throws {
        let n = sound.count
        var at = 0
        while at < n {
            try Task.checkCancellation()
            let count = min(soundChunk, n - at)
            var interleaved = [Float](repeating: 0, count: count * sound.channels)
            for c in 0..<sound.channels {
                for i in 0..<count { interleaved[i * sound.channels + c] = sound.samples[c * n + at + i] }
            }
            let data = interleaved.withUnsafeBytes { Data($0) }
            let ready = CMReadySampleBuffer(audioDataBuffer: CMReadOnlyDataBlockBuffer(data), formatDescription: format, sampleCount: count,
                                            presentationTimeStamp: CMTime(value: CMTimeValue(at), timescale: CMTimeScale(sound.rate)))
            try await receiver.append(CMReadySampleBuffer<CMSampleBuffer.DynamicContent>(ready))
            at += count
        }
        receiver.finish()
    }

    /// The writer's failure, as the app says it: a full disk as such, anything else as a video not written.
    private func failure() -> EngineError { Self.failure(of: writer, path) }

    private static func failure(of writer: AVAssetWriter, _ path: String) -> EngineError {
        if let error = writer.error, EngineError.ranOutOfRoom(error) { return .diskFull(needed: nil, available: nil, writing: .image) }
        return .videoWriteFailed(file: path)
    }
}
