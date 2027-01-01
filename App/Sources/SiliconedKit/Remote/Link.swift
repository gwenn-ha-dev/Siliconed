import Foundation
import Network

/// **The Mac that borrows**: a session with one paired Mac, kept up while it is wanted, and
/// the pairing attempt that gives the key.
///
/// A session that drops is tried again — 1, 2, 4, then every 8 s, or at once when the owner sees the
/// Mac come back on Bonjour (`retryNow`) — but a refusal is not: a key the other Mac no longer holds,
/// another build, or a message too long to be read, will not change by waiting. The owner says it and the user decides. A handshake that
/// fails can also be a network hiccup, so « forgotten » is concluded at the second one in a row only — and only
/// once every endpoint that bears the Mac's `id` said it: the `id` is Bonjour's TXT, which any Mac of the network
/// can claim, and a stranger that does refuses a key it never held.
package final class RemoteLink: @unchecked Sendable {
    package enum State: Equatable, Sendable {
        case connecting
        case connected(Hello)
        /// Lost, or not found on the network: retried after one of `delays`.
        case waiting
        case refused(Refusal)
        case off
    }

    package enum Refusal: Equatable, Sendable {
        /// The other Mac does not hold this key any more: it forgot this one. Pair again.
        case forgotten
        case mismatch(Hello.Mismatch)
        /// It sent a message past `Frame.maximumPayload`, which it would send again at the next join.
        case tooLong
    }

    package static let delays: [TimeInterval] = [1, 2, 4, 8]

    private let queue = DispatchQueue(label: "siliconed.remote.link")
    private let key: PairedKey
    private let hello: Hello
    private let endpoints: @Sendable () -> [NWEndpoint]
    private var handler: (@Sendable (State) -> Void)?
    private var wanted = false
    private var channel: RemoteChannel?
    private var failures = 0
    /// Handshakes refused in a row, by endpoint: one may be the network, two are that endpoint's word.
    private var refusals: [NWEndpoint: Int] = [:]
    /// The lender's launch (`Hello.launch`) as the last `welcome` said it, and the images held (`Hello.Held`).
    private var launch: UInt64?
    private var entries: (@Sendable () -> [Int])?
    private var retry: DispatchWorkItem?
    private var joined = false
    private var messages: (@Sendable (SessionMessage) -> Void)?
    private var blobs: (@Sendable (UInt32, Data) -> Void)?

    /// `endpoints` is asked at each attempt: the services Bonjour last saw under the Mac's `id`, none if not seen.
    package init(key: PairedKey, hello: Hello, endpoints: @escaping @Sendable () -> [NWEndpoint]) {
        self.key = key; self.hello = hello; self.endpoints = endpoints
    }

    package func connect(_ handler: @escaping @Sendable (State) -> Void) {
        queue.async { [self] in
            self.handler = handler
            wanted = true
            failures = 0
            refusals = [:]
            attempt()
        }
    }

    /// What the other Mac sends once joined, on the link's queue. Set before `connect`.
    package func listen(messages: @escaping @Sendable (SessionMessage) -> Void, blobs: @escaping @Sendable (UInt32, Data) -> Void) {
        queue.async { [self] in self.messages = messages; self.blobs = blobs }
    }

    /// The `i` ordinals of the images the owner holds, asked at each join: the lender does not send them again
    /// (when it is the same launch that numbered them). Called on the link's queue: it must not wait on another.
    package func resume(entries: @escaping @Sendable () -> [Int]) {
        queue.async { [self] in self.entries = entries }
    }

    /// Dropped when not joined: a request made while the link is down is not kept for later.
    /// The owner does not offer what it would lose (the form is blocked while the link is down).
    /// **A message too long for a frame is refused here**, in the lender's place, which would end the session on it.
    package func send(_ m: SessionMessage) {
        queue.async { [self] in
            guard joined, let json = try? WireJSON.encode(m) else { return }
            if Frame.carries(json) { channel?.send(message: json) } else { messages?(m.tooLarge) }
        }
    }

    package func send(blob: Data, id: UInt32) {
        queue.async { [self] in if joined { channel?.send(blob: blob, id: id) } }
    }

    /// An upload: `source` is read as the network takes it. Dropped when not joined, like the rest.
    package func send(stream source: any StreamSource, id: UInt32) {
        queue.async { [self] in
            if joined, let channel { channel.send(stream: source, id: id) } else { source.close() }
        }
    }

    package func cancel(stream id: UInt32) {
        queue.async { [self] in channel?.cancel(stream: id) }
    }

    package func disconnect() {
        queue.async { [self] in
            wanted = false
            retry?.cancel(); retry = nil
            channel?.close(); channel = nil
            handler?(.off)
            handler = nil
        }
    }

    /// The Mac reappeared: no need to wait for the next attempt.
    package func retryNow() {
        queue.async { [self] in
            guard wanted, channel == nil else { return }
            retry?.cancel(); retry = nil
            attempt()
        }
    }

    private func attempt() {
        guard wanted, channel == nil else { return }
        // The endpoint refused least: a stranger under the same `id` does not keep the Mac itself from being tried.
        guard let target = endpoints().min(by: { refusals[$0, default: 0] < refusals[$1, default: 0] }) else { wait(); return }
        handler?(.connecting)
        joined = false
        let c = RemoteChannel(NWConnection(to: target, using: RemoteTransport.client(key: key)), queue: queue)
        channel = c
        c.start { [weak self] event in
            guard let self, c === channel else { return }
            switch event {
            case .ready:
                break
            case .blob(let id, let data):
                if joined { blobs?(id, data) }
            case .message(let json):
                // What no build of ours sends: this session ends, and the link tries again (`.closed` below).
                guard let m = try? WireJSON.decode(SessionMessage.self, from: json) else { c.close(); return }
                switch m {
                case .challenge(let challenge) where !joined:
                    var mine = hello
                    if let launch, let entries { mine.held = Hello.Held(launch: launch, entries: entries()) }
                    c.send(SessionMessage.join(hello: mine, identity: key.identity,
                                               proof: SessionMessage.proof(key, challenge: challenge)))
                case .welcome(let theirs) where !joined:
                    if let mm = hello.mismatch(with: theirs) { refuse(.mismatch(mm)); return }
                    joined = true
                    c.acceptsBlobs = true
                    failures = 0
                    refusals = [:]
                    launch = theirs.launch
                    handler?(.connected(theirs))
                case .mismatch(let mm):
                    refuse(.mismatch(mm))
                default:
                    if joined { messages?(m) }
                }
            case .closed(let how):
                channel = nil
                switch how {
                // A forgotten Mac's key leaves the server's listener (`RemoteHost.lend`): the handshake fails.
                case .refused:
                    refusals[target, default: 0] += 1
                    let known = endpoints()
                    if !known.isEmpty, known.allSatisfy({ refusals[$0, default: 0] >= 2 }) { refuse(.forgotten) } else { wait() }
                // `.closed`: by this side, on a message it could not read — `disconnect` and `refuse` let go of the
                // channel before, and never reach here.
                case .broken(.tooLong): refuse(.tooLong)
                case .lost, .broken, .closed:
                    refusals[target] = nil
                    wait()
                }
            }
        }
    }

    private func refuse(_ r: Refusal) {
        wanted = false
        channel?.close(); channel = nil
        handler?(.refused(r))
    }

    private func wait() {
        guard wanted else { return }
        let delay = Self.delays[min(failures, Self.delays.count - 1)]
        failures += 1
        handler?(.waiting)
        let w = DispatchWorkItem { [weak self] in self?.retry = nil; self?.attempt() }
        retry = w
        queue.asyncAfter(deadline: .now() + delay, execute: w)
    }
}

/// **One pairing, from the borrowing side**: connects to the other Mac's pairing window, shows the code
/// when both sides have it, and ends with the key — or without, saying why.
package final class RemotePairingAttempt: @unchecked Sendable {
    package enum Event: Equatable, Sendable {
        /// Show it; the user compares with the other screen, says so on both (`agree`, and the lender's acceptance).
        case compare(code: String)
        case paired(PairedKey)
        case ended(PairingEnd)
    }

    package enum PairingEnd: Equatable, Sendable {
        /// The other Mac's user said no, or closed its window.
        case refused
        /// Someone stood in between, or a proof did not check: nothing is filed.
        case failed(String)
        /// The other Mac's window was not open, or another Mac got there first.
        case unreachable(String)
        case cancelled
    }

    private let queue = DispatchQueue(label: "siliconed.remote.pairing")
    private let target: NWEndpoint
    private let name: String
    private let id: String
    private var client = PairingClient()
    private var channel: RemoteChannel?
    private var handler: (@Sendable (Event) -> Void)?
    private var over = false
    /// The user said the codes agree (`agree`), and the acceptance that came before they did, kept unread until then.
    private var agreed = false
    private var early: PairingMessage?

    /// `id`: this Mac's `Pairings.id`, by which the other files the pairing.
    package init(to target: NWEndpoint, name: String, id: String) {
        self.target = target; self.name = name; self.id = id
    }

    package func start(_ handler: @escaping @Sendable (Event) -> Void) {
        queue.async { [self] in
            self.handler = handler
            let c = RemoteChannel(NWConnection(to: target, using: RemoteTransport.pairing()), queue: queue)
            channel = c
            // The attempt holds itself through its channel until it ends (`RemoteChannel` drops its
            // handler on `.closed`): the user's sheet may go, the pairing still ends cleanly.
            c.start { [self] event in
                guard !over else { return }
                switch event {
                case .ready:
                    c.send(client.start(name: name, id: id))
                case .blob:
                    end(.failed("unexpected data"))
                case .message(let json):
                    guard let m = try? WireJSON.decode(PairingMessage.self, from: json) else { end(.failed("unreadable message")); return }
                    if case .accepted = m, client.code != nil, !agreed {
                        guard early == nil else { end(.failed("accepted twice")); return }
                        early = m
                        return
                    }
                    receive(m)
                case .closed(let how):
                    // A window that closes on us before the first message: not open, or someone else's.
                    end(client.code != nil ? .refused : .unreachable("\(how)"))
                }
            }
        }
    }

    /// **The user saw the same code on both screens.** Without it the other side's acceptance files nothing: a Mac of the
    /// network under a borrowed name accepts at once, and only this user's eyes tell its code from the one on their other Mac.
    package func agree() {
        queue.async { [self] in
            guard !over, client.code != nil, !agreed else { return }
            agreed = true
            if let m = early { early = nil; receive(m) }
        }
    }

    private func receive(_ m: PairingMessage) {
        do throws(PairingFailure) {
            let answer = try client.receive(m)
            if let answer { channel?.send(answer) }
            if let key = client.key {
                over = true
                channel?.finish()
                handler?(.paired(key))
            } else if case .reveal = m, let code = client.code {
                handler?(.compare(code: code))
            }
        } catch {
            end(error == .refused ? .refused : .failed("\(error)"))
        }
    }

    package func cancel() {
        queue.async { [self] in
            guard !over else { return }
            channel?.send(PairingMessage.refused)
            channel?.finish()
            channel = nil
            over = true
            handler?(.ended(.cancelled))
        }
    }

    private func end(_ how: PairingEnd) {
        guard !over else { return }
        over = true
        channel?.close(); channel = nil
        handler?(.ended(how))
    }
}
