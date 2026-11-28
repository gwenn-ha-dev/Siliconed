import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox

// **A video comes out one way only: frames in [0, 1] → 8 bits → HEVC, its sound (if any) → AAC, in an MP4.**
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

/// An MP4 written frame by frame, its sound alongside.
package final class Movie {
    /// The sound: `channels` planes of `samples.count / channels` samples at `rate`, in [−1, 1].
    package struct Sound: Sendable {
        package let samples: [Float], channels: Int, rate: Int
        package init(samples: [Float], channels: Int, rate: Int) {
            precondition(channels > 0 && !samples.isEmpty && samples.count % channels == 0, "movie: \(samples.count) samples on \(channels) channels")
            (self.samples, self.channels, self.rate) = (samples, channels, rate)
        }
        var count: Int { samples.count / channels }
    }

    /// **A finished movie as a render hands it over** (`Engine.Render.movie`): the MP4's bytes, kept in memory as an
    /// image's PNG is, written nowhere until the user saves it.
    package struct File: Sendable, Equatable {
        package let data: Data
        package let frames: Int, framesPerSecond: Int
        package init(data: Data, frames: Int, framesPerSecond: Int) { (self.data, self.frames, self.framesPerSecond) = (data, frames, framesPerSecond) }
        package var seconds: Double { Double(frames) / Double(framesPerSecond) }
    }

    /// The HEVC encoder's quality (`kVTCompressionPropertyKey_Quality`, 0 to 1): what `MovieTests` holds above 40 dB
    /// (at 0.3 it falls under).
    static let quality = 0.8
    /// AAC's bit rate: ffmpeg's default for the stereo of diffusers' `encode_video`, which sets none.
    static let soundBitRate = 128_000
    /// Sound samples a buffer handed to the encoder.
    static let soundChunk = 4096

    /// **What a movie of `width × height` frames holds, from its creation to its end**, in bytes: the writer, the pool's
    /// BGRA buffers and the encoder's, born as the first frames go in, none of them allocated before. Measured on the
    /// 28/11 (124 frames with the render's sound, fed faster than any decoder does, the footprint after each `append`):
    /// 24.9 MiB at 896 × 512, 37.7 at 1344 × 768, still from the 9th frame on; about 15 MiB plus 23.4 bytes a pixel,
    /// bounded above by 16 MiB and 24 bytes a pixel.
    package static func held(width: Int, height: Int) -> Int { 16 << 20 + 24 * width * height }

    let path: String, width: Int, height: Int, framesPerSecond: Int
    private let folder: URL, partial: URL
    private let writer: AVAssetWriter
    private let pixels: AVAssetWriterInput.PixelBufferReceiver
    private let soundFeed: Task<Void, any Error>?
    private var frames = 0

    /// A movie of `width × height` frames at `framesPerSecond`, to be written at `path` (replaced if it exists) once
    /// `finish` has run, with `sound` if given (none: a silent movie, no audio track). A movie that fails before `finish`
    /// is let go by `cancel`.
    package init(path: String, width: Int, height: Int, framesPerSecond: Int, sound: Sound?) throws(EngineError) {
        (self.path, self.width, self.height, self.framesPerSecond) = (path, width, height, framesPerSecond)
        // Written in a folder of its own on the target's volume, moved over at the end, the folder then removed whole:
        // the index moved to the front (`shouldOptimizeForNetworkUse`) leaves the file as first written beside it.
        let target = URL(fileURLWithPath: path)
        guard let place = try? FileManager.default.url(for: .itemReplacementDirectory, in: .userDomainMask, appropriateFor: target, create: true)
        else { throw .videoWriteFailed(file: path) }
        let refused = { () -> EngineError in try? FileManager.default.removeItem(at: place); return .videoWriteFailed(file: path) }
        (folder, partial) = (place, place.appendingPathComponent(target.lastPathComponent))
        do { writer = try AVAssetWriter(outputURL: partial, fileType: .mp4) } catch { throw refused() }
        writer.shouldOptimizeForNetworkUse = true

        let bt709: [String: Any] = [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                    AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                    AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]
        let video = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoColorPropertiesKey: bt709,
            AVVideoCompressionPropertiesKey: [kVTCompressionPropertyKey_Quality as String: Self.quality,
                                              AVVideoProfileLevelKey: kVTProfileLevel_HEVC_Main_AutoLevel as String,
                                              AVVideoExpectedSourceFrameRateKey: framesPerSecond],
        ])
        guard writer.canAdd(video) else { throw refused() }
        // BGRA: the pool's layout, the one every encoder reads without a conversion of ours.
        pixels = writer.inputPixelBufferReceiver(for: video, pixelBufferAttributes: CVPixelBufferCreationAttributes(
            pixelFormatType: CVPixelFormatType(rawValue: kCVPixelFormatType_32BGRA), size: CVImageSize(width: width, height: height)))
        var receiver: AVAssetWriterInput.SampleBufferReceiver?, format: CMAudioFormatDescription?
        if let sound {
            let audio = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: sound.rate, AVNumberOfChannelsKey: sound.channels,
                AVEncoderBitRateKey: Self.soundBitRate,
            ])
            do {
                format = try CMAudioFormatDescription(audioStreamBasicDescription: AudioStreamBasicDescription(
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
        if let sound, let receiver, let format { soundFeed = Task { try await Self.feed(sound, format, into: receiver) } }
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
        do {
            try await pixels.append(CVReadOnlyPixelBuffer(buffer), with: CMTime(value: CMTimeValue(frames), timescale: CMTimeScale(framesPerSecond)))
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
