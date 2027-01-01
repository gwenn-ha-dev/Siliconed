import CryptoKit
import Foundation
import Network
import Synchronization
import XCTest
@testable import SiliconedKit

/// **A server that says « too many requests »** is asked again once the time it names has passed: on the loopback, a file of a
/// few bytes in one chunk.
final class BusyServerTests: XCTestCase {
    /// The answers to give, in order, the last one for ever; each closes its connection.
    private final class Server: Sendable {
        let listener: NWListener
        private let answers: Mutex<[Data]>
        let asked = Mutex<[Date]>([])

        init(_ answers: [Data]) throws {
            self.answers = Mutex(answers)
            let parameters = NWParameters.tcp
            parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: LoopbackPorts.next())
            listener = try NWListener(using: parameters)
        }

        func start() throws -> URL {
            let ready = DispatchSemaphore(value: 0)
            listener.stateUpdateHandler = { if case .ready = $0 { ready.signal() } }
            listener.newConnectionHandler = { [self] c in
                c.start(queue: .global())
                c.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [self] _, _, _, _ in
                    asked.withLock { $0.append(Date()) }
                    let answer = answers.withLock { $0.count > 1 ? $0.removeFirst() : $0[0] }
                    c.send(content: answer, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in })
                }
            }
            listener.start(queue: .global())
            guard ready.wait(timeout: .now() + 5) == .success, let port = listener.port else { throw EngineError.cancelled }
            return URL(string: "http://127.0.0.1:\(port.rawValue)/x.safetensors")!
        }
    }

    private let bytes = Data("a few weights".utf8)

    private func answer(_ status: String, _ headers: [String], _ body: Data = Data()) -> Data {
        Data((["HTTP/1.1 \(status)", "Content-Length: \(body.count)", "Connection: close"] + headers).joined(separator: "\r\n").utf8) + Data("\r\n\r\n".utf8) + body
    }

    private var whole: Data { answer("206 Partial Content", ["Content-Range: bytes 0-\(bytes.count - 1)/\(bytes.count)"], bytes) }

    private func fetched(_ answers: [Data], stop: Cancellation? = nil) async throws -> (Data?, [Date]) {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-busy-\(UUID())")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let server = try Server(answers)
        defer { server.listener.cancel() }
        let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        let file = PublishedFile(Repository("someone/x", "main"), "x.safetensors", at: "x.safetensors", bytes: bytes.count, sha256: digest)
        let destination = folder.appendingPathComponent("x.safetensors").path
        try await Downloader.downloadInChunks(server.start(), file: file, to: destination, cancellation: stop, journal: { _ in })
        return (FileManager.default.contents(atPath: destination), server.asked.withLock { $0 })
    }

    func testABusyServerIsAskedAgainAfterTheTimeItSays() async throws {
        let (data, asked) = try await fetched([answer("429 Too Many Requests", ["Retry-After: 3"]), whole])
        XCTAssertEqual(data, bytes)
        XCTAssertEqual(asked.count, 2)
        XCTAssertGreaterThanOrEqual(asked[1].timeIntervalSince(asked[0]), 2.9)
    }

    /// A stop is heard while a server is waited for: its delay is minutes.
    func testAStopIsHeardDuringTheWait() async throws {
        let stop = Cancellation(), start = Date()
        _ = Task { try await Task.sleep(for: .milliseconds(500)); stop.cancel() }
        do {
            _ = try await fetched([answer("429 Too Many Requests", ["Retry-After: 120"])], stop: stop)
            XCTFail("downloaded")
        } catch { XCTAssertEqual(error as? EngineError, .cancelled) }
        XCTAssertLessThan(Date().timeIntervalSince(start), 20)
    }

    func testTheDelayIsReadAndBounded() throws {
        func delay(_ said: String?) -> TimeInterval? {
            let answer = HTTPURLResponse(url: URL(string: "https://huggingface.co")!, statusCode: 429, httpVersion: nil,
                                         headerFields: said.map { ["Retry-After": $0] })!
            return Downloader.retryAfter(answer, now: Date(timeIntervalSince1970: 1_445_412_420)) // Wed, 21 Oct 2015 07:27:00 GMT
        }
        XCTAssertEqual(delay("42"), 42)
        XCTAssertEqual(delay("Wed, 21 Oct 2015 07:28:00 GMT"), 60)
        XCTAssertEqual(delay("-5"), 0)
        XCTAssertEqual(delay("1e300"), Downloader.longestRetry)
        for none in [nil, "", "soon", "nan", "inf"] { XCTAssertNil(delay(none), none ?? "absent") }
    }
}
