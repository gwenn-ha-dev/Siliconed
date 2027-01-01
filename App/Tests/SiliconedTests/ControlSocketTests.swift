import XCTest
import SilicontrolHelp

/// An app that no longer takes its connections is told apart from one that takes its time.
final class ControlSocketTests: XCTestCase {
    func testAConnectionNobodyTakesIsSeen() throws {
        let path = NSTemporaryDirectory() + "sc-\(UUID().uuidString.prefix(8)).sock"
        var address = try XCTUnwrap(ControlSocket.address(path))
        let server = socket(AF_UNIX, SOCK_STREAM, 0)
        defer { close(server); unlink(path) }
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(server, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        XCTAssertEqual(bound, 0)
        XCTAssertEqual(listen(server, 4), 0)
        let client = try XCTUnwrap(ControlSocket.connect(path), "the system connects, nobody accepting")
        defer { close(client) }
        XCTAssertFalse(ControlSocket.isTaken(client, within: 0.05))
        let taken = accept(server, nil, nil)
        defer { close(taken) }
        XCTAssertEqual(write(taken, ControlSocket.taken, ControlSocket.taken.count), 1)
        XCTAssertTrue(ControlSocket.isTaken(client, within: 5))
    }
}
