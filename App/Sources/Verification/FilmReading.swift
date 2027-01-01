import AVFoundation
import Measurement
import Foundation
import SiliconedKit

// **A render's movie read back from its own file**, as a player reads it: its frames, their size and rate, its sound; the
// PSNR of the frames against a reference's, the encoder's loss in it (`MovieTests` holds that above 40 dB).

enum FilmReading {
    /// Judges `movie` against the reference's frames (`expected`, `[3, frames, h, w]` in [−1, 1]) and its waveforms' shape
    /// (`sound`, `[channels, samples]`): every frame and every sample there and finite; the PSNR said, not judged.
    static func judge(_ movie: Movie.File?, _ expected: [Float], width: Int, height: Int, sound: [Int], _ report: Report) async throws {
        guard let movie else { report.add(Judge.missing("movie")); return }
        let plane = width * height, frames = expected.count / (3 * plane)
        let file = Scratch.file(movie.format.fileExtension)
        defer { try? FileManager.default.removeItem(at: file) }
        try movie.data.write(to: file)
        let asset = AVURLAsset(url: file)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { report.add(Judge.missing("video track")); return }
        let (size, rate) = try await track.load(.naturalSize, .nominalFrameRate)
        let reader = try AVAssetReader(asset: asset)
        let output = reader.outputProvider(for: AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]))
        try reader.start()
        var (read, squared, worst) = (0, 0.0, (error: 0.0, frame: 0))
        while let buffer = try await output.next() {
            guard read < frames else { read += 1; continue }
            let error = buffer.withUnsafeSampleBuffer { sample in
                CMSampleBufferGetImageBuffer(sample).flatMap { Self.squared($0, expected, frame: read, of: frames, width: width, height: height) }
            }
            guard let error else { report.add(Judge.holds("frame \(read)", false, note: "no picture of \(width) × \(height)")); return }
            squared += error
            if error > worst.error { worst = (error, read) }
            read += 1
        }
        let psnr = { (squared: Double, frames: Int) in 10 * log10(4 * Double(3 * plane * frames) / squared) }
        report.add(Judge.holds("frames", read == frames, note: "\(read) of \(frames)"
            + (read == 0 ? "" : String(format: "; %.2f dB from the fp32 frames, the worst (%d) %.2f, said and not judged",
                                       psnr(squared, min(read, frames)), worst.frame, psnr(worst.error, 1)))))
        report.add(Judge.holds("size and rate", size == CGSize(width: width, height: height) && abs(rate - Float(movie.framesPerSecond)) < 0.01,
                               note: "\(Int(size.width)) × \(Int(size.height)) at \(rate)"))
        // The WAV's float samples, the last of the file (`Movie.Sound.wav`): what the movie's own track was made from.
        let count = sound.reduce(1, *), tracks = try await asset.loadTracks(withMediaType: .audio).count
        guard let wav = movie.sound, wav.count > 4 * count else { report.add(Judge.holds("sound", false, note: "none, or short of \(sound)")); return }
        let samples = [Float](unsafeUninitializedCapacity: count) { p, n in n = wav.suffix(4 * count).copyBytes(to: p) / 4 }
        let held = wav.prefix(wav.count - 4 * count).suffix(4).reversed().reduce(0) { $0 << 8 | Int($1) }  // its data chunk's size
        let loud = (samples.reduce(0) { $0 + Double($1) * Double($1) } / Double(count)).squareRoot()
        report.add(Judge.holds("sound", tracks == 1 && held == 4 * count && samples.allSatisfy(\.isFinite) && loud > 0,
                               note: String(format: "%d track in the movie, %d samples on %d channels, rms %.4f", tracks, count / sound[0], sound[0], loud)))
    }

    /// The squared error of a BGRA picture against the reference's frame, both in [−1, 1]; `nil` at another size.
    private static func squared(_ picture: CVImageBuffer, _ expected: [Float], frame: Int, of frames: Int, width: Int, height: Int) -> Double? {
        guard CVPixelBufferGetWidth(picture) == width, CVPixelBufferGetHeight(picture) == height else { return nil }
        CVPixelBufferLockBaseAddress(picture, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(picture, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(picture)?.assumingMemoryBound(to: UInt8.self) else { return nil }
        let row = CVPixelBufferGetBytesPerRow(picture), plane = width * height
        return expected.withUnsafeBufferPointer { theirs in
            var sum = 0.0
            for c in 0..<3 {
                let at = (c * frames + frame) * plane
                for y in 0..<height {
                    for x in 0..<width {
                        // BGRA: the reference's red is the third byte.
                        let d = 2 * Float(base[y * row + 4 * x + 2 - c]) / 255 - 1 - theirs[at + y * width + x]
                        sum += Double(d * d)
                    }
                }
            }
            return sum
        }
    }
}
