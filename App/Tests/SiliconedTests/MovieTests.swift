import AVFoundation
import XCTest
@testable import Siliconed

/// **The MP4 as a player reads it back**: synthetic frames and a stereo sound through `Movie`, then AVFoundation's
/// reader, at the render's length (124 frames, 5 s: 29 frames never reached the writer's hold on the interleaving). The
/// bars were set before the first run (27/11): every frame within 40 dB of what was given, each channel correlated above
/// 0.99 at no lag (an encoder's priming left in would shift it by tens of milliseconds). The same bars for H.264 and ProRes,
/// set on the 28/11 before their first run.
final class MovieTests: XCTestCase {
    static let width = 192, height = 128, frames = 124, rate = 32_000

    /// Frame `f`: smooth gradients that drift, a soft ripple across them, every frame different.
    static func frame(_ f: Int) -> [Float] {
        let plane = width * height
        var out = [Float](repeating: 0, count: 3 * plane)
        for y in 0..<height {
            for x in 0..<width {
                let u = Float(x) / Float(width), v = Float(y) / Float(height), t = Float(f) / Float(frames)
                let ripple = 0.08 * sin(12 * u + 9 * v + 6 * t)
                out[y * width + x] = 0.2 + 0.6 * u + ripple
                out[plane + y * width + x] = 0.25 + 0.5 * v * (1 - t) + ripple
                out[2 * plane + y * width + x] = 0.7 - 0.4 * u * v + 0.2 * t
            }
        }
        return out
    }

    /// 440 Hz on the left, 660 on the right: as many samples as H3's decoder gives for this many frames.
    static func sound() -> Movie.Sound {
        let n = H3AudioDecoder.latents(frames: frames) * H3AudioDecoder.hop
        var samples = [Float](repeating: 0, count: 2 * n)
        for i in 0..<n {
            let t = Float(i) / Float(rate)
            samples[i] = 0.5 * sin(2 * .pi * 440 * t)
            samples[n + i] = 0.4 * sin(2 * .pi * 660 * t)
        }
        return Movie.Sound(samples: samples, channels: 2, rate: rate)
    }

    func testTheHEVCMovieReadsBackAsWritten() async throws { try await readsBack(.hevc, codec: kCMVideoCodecType_HEVC, sound: kAudioFormatMPEG4AAC) }
    func testTheH264MovieReadsBackAsWritten() async throws { try await readsBack(.h264, codec: kCMVideoCodecType_H264, sound: kAudioFormatMPEG4AAC) }
    func testTheProResMovieReadsBackAsWritten() async throws {
        try await readsBack(.proRes, codec: kCMVideoCodecType_AppleProRes422HQ, sound: kAudioFormatLinearPCM)
    }

    /// The WAV beside the movie: its header as a reader parses it, its samples the sound's, interleaved, bit for bit.
    func testTheSoundsWAVIsItsSamples() throws {
        let sound = Self.sound(), wav = sound.wav, n = sound.samples.count / 2
        func word(_ at: Int) -> UInt32 { wav[at..<at + 4].withUnsafeBytes { $0.loadUnaligned(as: UInt32.self).littleEndian } }
        func half(_ at: Int) -> UInt16 { wav[at..<at + 2].withUnsafeBytes { $0.loadUnaligned(as: UInt16.self).littleEndian } }
        XCTAssertEqual(String(decoding: wav[0..<4], as: UTF8.self), "RIFF")
        XCTAssertEqual(Int(word(4)), wav.count - 8)
        XCTAssertEqual(String(decoding: wav[8..<16], as: UTF8.self), "WAVEfmt ")
        XCTAssertEqual(half(20), 3, "IEEE float")
        XCTAssertEqual(half(22), 2)
        XCTAssertEqual(word(24), UInt32(Self.rate))
        XCTAssertEqual(half(34), 32)
        XCTAssertEqual(String(decoding: wav[38..<42], as: UTF8.self), "fact")
        XCTAssertEqual(Int(word(46)), n)
        XCTAssertEqual(String(decoding: wav[50..<54], as: UTF8.self), "data")
        XCTAssertEqual(Int(word(54)), 8 * n)
        let samples = wav[58...].withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual(samples.count, 2 * n)
        for i in [0, 1, 777, n - 1] {
            XCTAssertEqual(samples[2 * i], sound.samples[i])
            XCTAssertEqual(samples[2 * i + 1], sound.samples[n + i])
        }
        let file = try AVAudioFile(forReading: Self.written(wav, "sound.wav"))
        XCTAssertEqual(file.length, AVAudioFramePosition(n))
        XCTAssertEqual(file.fileFormat.commonFormat, .pcmFormatFloat32)
    }

    /// The mirror's blob (`RemoteEntry.Movie`): the poster's PNG, the movie, its WAV, each back as it left; counts that do
    /// not fit the blob read nothing.
    func testTheMirrorsBlobGivesEachPartBack() {
        let png = Data(repeating: 1, count: 40), film = Data((0..<300).map { UInt8($0 % 256) }), wav = Data(repeating: 9, count: 58)
        let file = Movie.File(data: film, frames: 22, framesPerSecond: 24, format: .proRes, sound: wav)
        let counts = RemoteEntry.Movie(file)
        guard let back = counts.file(in: png + film + wav) else { return XCTFail("the blob read nothing") }
        XCTAssertEqual(back.png, png)
        XCTAssertEqual(back.movie, file)
        let silent = Movie.File(data: film, frames: 22, framesPerSecond: 24, format: .hevc, sound: nil)
        XCTAssertEqual(RemoteEntry.Movie(silent).file(in: png + film)?.movie, silent)
        XCTAssertNil(counts.file(in: film))
    }

    static func written(_ data: Data, _ name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("movie-\(UUID().uuidString)-" + name)
        try data.write(to: url)
        return url
    }

    func readsBack(_ format: Movie.Format, codec: CMVideoCodecType, sound soundFormat: AudioFormatID) async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("movie-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let name = "clip." + format.fileExtension, path = folder.appendingPathComponent(name).path
        try Data("an older file".utf8).write(to: URL(fileURLWithPath: path))
        let sound = Self.sound()
        let movie = try Movie(path: path, width: Self.width, height: Self.height, framesPerSecond: 24, format: format, sound: sound)
        for f in 0..<Self.frames { try await movie.append(Self.frame(f)) }
        try await movie.finish()
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path), [name])

        let asset = AVURLAsset(url: URL(fileURLWithPath: path))
        let videoTrack = try await asset.loadTracks(withMediaType: .video).first!
        let audioTrack = try await asset.loadTracks(withMediaType: .audio).first!
        let (size, fps, videoFormats) = try await videoTrack.load(.naturalSize, .nominalFrameRate, .formatDescriptions)
        XCTAssertEqual(size, CGSize(width: Self.width, height: Self.height))
        XCTAssertEqual(fps, 24, accuracy: 0.01)
        let video = videoFormats.first!
        XCTAssertEqual(CMFormatDescriptionGetMediaSubType(video), codec)
        XCTAssertEqual(CMFormatDescriptionGetExtension(video, extensionKey: kCMFormatDescriptionExtension_ColorPrimaries) as? String,
                       kCMFormatDescriptionColorPrimaries_ITU_R_709_2 as String)
        XCTAssertEqual(CMFormatDescriptionGetExtension(video, extensionKey: kCMFormatDescriptionExtension_YCbCrMatrix) as? String,
                       kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2 as String)
        let audio = try await audioTrack.load(.formatDescriptions).first!
        let stream = CMAudioFormatDescriptionGetStreamBasicDescription(audio)!.pointee
        XCTAssertEqual(stream.mFormatID, soundFormat)
        XCTAssertEqual(stream.mSampleRate, Double(Self.rate))
        XCTAssertEqual(stream.mChannelsPerFrame, 2)

        // The frames, against what was given rounded to 8 bits.
        let reader = try AVAssetReader(asset: asset)
        let pixels = reader.outputProvider(for: AVAssetReaderTrackOutput(track: videoTrack, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]))
        let samples = reader.outputProvider(for: AVAssetReaderTrackOutput(track: audioTrack, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false, AVLinearPCMIsBigEndianKey: false,
            AVSampleRateKey: Self.rate, AVNumberOfChannelsKey: 2]))
        try reader.start()
        var worst = Double.infinity, read = 0
        while let buffer = try await pixels.next() {
            let given = Self.frame(read)
            let psnr = buffer.withUnsafeSampleBuffer { CMSampleBufferGetImageBuffer($0).map { Self.psnr($0, given) } ?? 0 }
            worst = min(worst, psnr)
            read += 1
        }
        XCTAssertEqual(read, Self.frames)
        XCTAssertGreaterThan(worst, 40, "the worst frame's PSNR")
        print("movie \(format.rawValue): worst PSNR \(String(format: "%.1f", worst)) dB, \(try FileManager.default.attributesOfItem(atPath: path)[.size] ?? 0) bytes")

        // The sound, channel by channel, at no lag.
        var decoded: [Float] = []
        while let buffer = try await samples.next() {
            decoded += buffer.withUnsafeSampleBuffer { sample -> [Float] in
                guard let block = CMSampleBufferGetDataBuffer(sample) else { return [] }
                var chunk = [Float](repeating: 0, count: CMBlockBufferGetDataLength(block) / 4)
                chunk.withUnsafeMutableBytes { _ = CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: $0.count, destination: $0.baseAddress!) }
                return chunk
            }
        }
        let n = sound.samples.count / 2
        XCTAssertGreaterThanOrEqual(decoded.count / 2, n - 1024, "the sound's length")
        for c in 0..<2 {
            let given = Array(sound.samples[c * n ..< (c + 1) * n]), back = stride(from: c, to: decoded.count, by: 2).map { decoded[$0] }
            let m = min(given.count, back.count)
            let dot = (0..<m).reduce(0.0) { $0 + Double(given[$1]) * Double(back[$1]) }
            let a = given.prefix(m).reduce(0.0) { $0 + Double($1) * Double($1) }, b = back.prefix(m).reduce(0.0) { $0 + Double($1) * Double($1) }
            XCTAssertGreaterThan(dot / (a * b).squareRoot(), 0.99, "channel \(c)'s correlation")
        }
    }

    /// The PSNR of a decoded BGRA frame against `[3, H, W]` in [0, 1] rounded to 8 bits, over the three colours.
    static func psnr(_ image: CVPixelBuffer, _ given: [Float]) -> Double {
        CVPixelBufferLockBaseAddress(image, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        let row = CVPixelBufferGetBytesPerRow(image), base = CVPixelBufferGetBaseAddress(image)!.assumingMemoryBound(to: UInt8.self)
        let plane = width * height
        var squared = 0.0
        for y in 0..<height {
            for x in 0..<width {
                for (c, byte) in [2, 1, 0].enumerated() {
                    let want = (Double(min(max(given[c * plane + y * width + x], 0), 1)) * 255).rounded()
                    let d = Double(base[y * row + 4 * x + byte]) - want
                    squared += d * d
                }
            }
        }
        return 10 * log10(255 * 255 / (squared / Double(3 * plane)))
    }
}
