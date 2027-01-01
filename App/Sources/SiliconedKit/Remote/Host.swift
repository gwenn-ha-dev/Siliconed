import Foundation
import Network

/// **The Mac that lends itself**: its two listeners, the sessions of the Macs it paired, and
/// the pairing window. One serial queue for all; events go to the owner on it.
///
///     lend(keys:)      the session listener, one TLS-PSK key per paired Mac; restarted when the list
///                      changes (a new pairing, a Mac forgotten) — a forgotten Mac's session is closed —,
///                      and when it fails, with a delay that grows (`relistenDelays`)
///     openPairing()    the pairing listener, plain TCP, for one attempt: the first Mac that comes in
///                      closes it to the others; the window ends with that attempt, or after `pairingTimeout`
///     accept/refuse    the user's answer, once both screens show the code
///
/// **A Mac is "connected" once and "disconnected" once**, whoever ends the session — it, the network, or
/// this side (a key forgotten, `stop()`). A Mac that joins again while its old session is not yet known dead
/// replaces it: the old one's end says nothing.
///
/// Nothing is filed here: a pairing ends with `.paired`, and the owner stores the key (`Pairings`)
/// and calls `lend(keys:)` again.
package final class RemoteHost: @unchecked Sendable {
    package enum Event: Sendable {
        /// The session listener is ready (its port, for a test without Bonjour), or stopped (`nil`).
        case lending(port: UInt16?)
        /// The session listener could not start or failed: lending is off.
        case lendingFailed(String)
        case pairing(PairingWindow)
        /// A paired Mac proved its key and runs the same build.
        case connected(identity: Data, hello: Hello)
        case disconnected(identity: Data)
        /// A Mac that holds a key was turned away: it runs another build.
        case turnedAway(name: String, Hello.Mismatch)
        /// What a joined Mac sends (`Mirror.swift`).
        case message(identity: Data, SessionMessage)
        case blob(identity: Data, id: UInt32, data: Data)
    }

    package enum PairingWindow: Equatable, Sendable {
        case waiting(port: UInt16)
        /// Both screens show `code`: the user compares and answers (`acceptPairing`, `refusePairing`).
        case compare(name: String, code: String)
        /// `id`: the borrower's own (`Pairings.id`), by which a new pairing with it replaces the old one.
        case paired(PairedKey, name: String, id: String)
        case ended(PairingEnd)
    }

    package enum PairingEnd: Equatable, Sendable {
        case closed, timedOut, refused, failed(String)
    }

    package static let pairingTimeout: TimeInterval = 120

    let queue = DispatchQueue(label: "siliconed.remote.host")
    private let hello: Hello
    /// The Bonjour name and TXT; `nil`: not advertised (the tests reach the port directly).
    private let service: (name: String, txt: [String: String])?
    private let loopback: (@Sendable () -> NWEndpoint.Port)?
    private var handler: (@Sendable (Event) -> Void)?
    private var streamHandler: (@Sendable (Data, UInt32, Data, Bool) -> Void)?

    private var keys: [PairedKey] = []
    private var listener: NWListener?
    /// Failures of the session listener since it last was ready: the delay before the next try grows with them.
    private var listenerFailures = 0
    private var relisten: DispatchWorkItem?
    private var sessions: [ObjectIdentifier: Session] = [:]

    private var pairingListener: NWListener?
    private var pairingChannel: RemoteChannel?
    private var pairingServer: PairingServer?
    private var pairingClosed = true
    private var pairingDeadline: DispatchWorkItem?

    private struct Session {
        let channel: RemoteChannel
        let challenge: Data
        var identity: Data?
    }

    /// - `service`: advertised under `RemoteTransport.sessionService` and `pairingService`.
    /// - `loopback`: for the tests, listens on 127.0.0.1 only, each listener on the port this gives.
    package init(hello: Hello, service: (name: String, txt: [String: String])?,
                 loopback: (@Sendable () -> NWEndpoint.Port)? = nil) {
        self.hello = hello; self.service = service; self.loopback = loopback
    }

    package func start(_ handler: @escaping @Sendable (Event) -> Void) {
        queue.async { self.handler = handler }
    }

    /// What joined Macs stream up (an upload): their identity, the stream's id, a piece, whether it is the
    /// last — on the host's queue, in order, each piece handled before the next is read.
    package func receive(streams handler: @escaping @Sendable (Data, UInt32, Data, Bool) -> Void) {
        queue.async { self.streamHandler = handler }
    }

    // MARK: - Lending

    /// Listens with these keys; none stops lending. A session whose key is gone is closed.
    package func lend(keys new: [PairedKey]) {
        queue.async { [self] in
            let same = new == keys && listener != nil
            keys = new
            for (id, s) in sessions where s.identity.map({ i in !new.contains { $0.identity == i } }) ?? false {
                drop(id)
            }
            guard !same else { return }
            relisten?.cancel(); relisten = nil
            listenerFailures = 0
            listener?.cancel()
            listener = nil
            guard !new.isEmpty else { handler?(.lending(port: nil)); return }
            listen()
        }
    }

    /// Opens the session listener for `keys`. On the queue.
    private func listen() {
        do {
            let l = try makeListener(RemoteTransport.server(keys: keys), type: RemoteTransport.sessionService)
            listener = l
            l.newConnectionHandler = { [weak self] c in self?.admit(c) }
            l.stateUpdateHandler = { [weak self, weak l] state in
                guard let self, let l, l === listener else { return }
                switch state {
                case .ready:
                    listenerFailures = 0
                    handler?(.lending(port: l.port?.rawValue))
                case .failed(let e): listenerFailed(e.debugDescription)
                default: break
                }
            }
            l.start(queue: queue)
        } catch {
            listenerFailed("\(error)")
        }
    }

    /// The listener could not start or died (the network went down and up, the port was taken): said, then
    /// tried again — a lender that stays off after a hiccup would look paired and be unreachable.
    /// On the queue; the delay grows to `relistenDelays.last`.
    func listenerFailed(_ why: String) {
        listener?.cancel()
        listener = nil
        handler?(.lendingFailed(why))
        guard !keys.isEmpty else { return }
        let delay = Self.relistenDelay(afterFailures: listenerFailures)
        listenerFailures += 1
        relisten?.cancel()
        let w = DispatchWorkItem { [weak self] in
            guard let self, listener == nil, !keys.isEmpty else { return }
            relisten = nil
            listen()
        }
        relisten = w
        queue.asyncAfter(deadline: .now() + delay, execute: w)
    }

    package static let relistenDelays: [TimeInterval] = [1, 2, 5, 10, 30]

    /// The wait before the next try, after `failures` failures in a row (the first is 0).
    package static func relistenDelay(afterFailures failures: Int) -> TimeInterval {
        relistenDelays[min(max(failures, 0), relistenDelays.count - 1)]
    }

    /// A session ends from here — its key is gone, or lending stops. The owner is told as if the other side
    /// had closed it, unless the same Mac holds another session; the channel's own `.closed` finds it gone.
    private func drop(_ id: ObjectIdentifier) {
        guard let s = sessions.removeValue(forKey: id) else { return }
        s.channel.close()
        if let identity = s.identity, !sessions.values.contains(where: { $0.identity == identity }) {
            handler?(.disconnected(identity: identity))
        }
    }

    /// Stops both listeners and closes every session.
    package func stop() {
        queue.async { [self] in
            relisten?.cancel(); relisten = nil
            listener?.cancel(); listener = nil
            keys = []
            for id in Array(sessions.keys) { drop(id) }
            endPairing(.closed)
            handler?(.lending(port: nil))
        }
    }

    private func makeListener(_ p: NWParameters, type: String) throws -> NWListener {
        if let loopback { p.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: loopback()) }
        let l = try NWListener(using: p)
        if let service {
            l.service = NWListener.Service(name: service.name, type: type, txtRecord: NWTXTRecord(service.txt))
        }
        return l
    }

    private func admit(_ c: NWConnection) {
        let channel = RemoteChannel(c, queue: queue)
        let id = ObjectIdentifier(channel)
        let challenge = Pairing.random(Pairing.nonceSize)
        sessions[id] = Session(channel: channel, challenge: challenge)
        channel.streams = { [weak self] stream, bytes, last in
            if let identity = self?.sessions[id]?.identity { self?.streamHandler?(identity, stream, bytes, last) }
        }
        channel.start { [weak self] event in
            guard let self else { return }
            switch event {
            case .ready:
                channel.send(SessionMessage.challenge(challenge))
            case .message(let json):
                guard var s = sessions[id] else { return }
                if let identity = s.identity {
                    guard let m = try? WireJSON.decode(SessionMessage.self, from: json) else { channel.close(); return }
                    handler?(.message(identity: identity, m))
                    return
                }
                guard case .join(let theirs, let identity, let proof)? = try? WireJSON.decode(SessionMessage.self, from: json),
                      let key = keys.first(where: { $0.identity == identity }),
                      SessionMessage.checks(proof, key, challenge: s.challenge) else {
                    channel.close()
                    return
                }
                if let m = hello.mismatch(with: theirs) {
                    handler?(.turnedAway(name: theirs.name, m))
                    channel.send(SessionMessage.mismatch(m))
                    channel.finish()
                    return
                }
                // The same Mac again while its old session is not yet known to be dead (half-open): the new
                // one replaces it, and the old one's end must not say the Mac left.
                for (other, o) in sessions where other != id && o.identity == identity {
                    sessions[other] = nil
                    o.channel.close()
                }
                s.identity = identity
                sessions[id] = s
                channel.acceptsBlobs = true
                channel.send(SessionMessage.welcome(hello))
                handler?(.connected(identity: identity, hello: theirs))
            case .blob(let blob, let data):
                // Taken only once joined (`acceptsBlobs`): the identity is there.
                guard let identity = sessions[id]?.identity else { return }
                handler?(.blob(identity: identity, id: blob, data: data))
            case .closed:
                let identity = sessions.removeValue(forKey: id)?.identity
                // Another session of the same Mac may have replaced this one.
                if let identity, !sessions.values.contains(where: { $0.identity == identity }) {
                    handler?(.disconnected(identity: identity))
                }
            }
        }
    }

    /// To every joined Mac, or to one. **A message too long for a frame is not sent**: its refusal is, and the session lives.
    package func send(_ m: SessionMessage, to identity: Data? = nil) {
        guard let json = try? WireJSON.encode(m) else { return }
        if Frame.carries(json) { send(message: json, to: identity) }
        else if let refusal = try? WireJSON.encode(m.tooLarge) { send(message: refusal, to: identity) }
    }

    func send(message json: Data, to identity: Data? = nil) {
        queue.async { [self] in
            for s in sessions.values where s.identity != nil && (identity == nil || s.identity == identity) {
                s.channel.send(message: json)
            }
        }
    }

    package func send(blob: Data, id: UInt32, to identity: Data? = nil) {
        queue.async { [self] in
            for s in sessions.values where s.identity != nil && (identity == nil || s.identity == identity) {
                s.channel.send(blob: blob, id: id)
            }
        }
    }

    // MARK: - Pairing

    /// Opens the window for one attempt; one already open is closed first.
    package func openPairing() {
        queue.async { [self] in
            endPairing(nil)
            pairingClosed = false
            do {
                let l = try makeListener(RemoteTransport.pairing(), type: RemoteTransport.pairingService)
                pairingListener = l
                l.newConnectionHandler = { [weak self] c in self?.pair(c) }
                l.stateUpdateHandler = { [weak self, weak l] state in
                    guard let self, let l, l === pairingListener else { return }
                    switch state {
                    case .ready: l.port.map { handler?(.pairing(.waiting(port: $0.rawValue))) }
                    case .failed(let e): endPairing(.failed(e.debugDescription))
                    default: break
                    }
                }
                l.start(queue: queue)
                let deadline = DispatchWorkItem { [weak self] in self?.endPairing(.timedOut) }
                pairingDeadline = deadline
                queue.asyncAfter(deadline: .now() + Self.pairingTimeout, execute: deadline)
            } catch {
                endPairing(.failed("\(error)"))
            }
        }
    }

    package func closePairing() {
        queue.async { [self] in endPairing(.closed) }
    }

    /// The user saw the same code on both screens.
    package func acceptPairing() {
        queue.async { [self] in
            guard let channel = pairingChannel, var server = pairingServer,
                  let accepted = try? server.accept() else { return }
            pairingServer = server
            channel.send(accepted)
        }
    }

    package func refusePairing() {
        queue.async { [self] in
            guard let channel = pairingChannel, var server = pairingServer else { return }
            channel.send(server.refuse())
            channel.finish()
            pairingChannel = nil
            endPairing(.refused)
        }
    }

    /// The first Mac in: the listener closes behind it, and the window lives as long as its attempt.
    private func pair(_ c: NWConnection) {
        guard pairingChannel == nil, !pairingClosed else { c.cancel(); return }
        let channel = RemoteChannel(c, queue: queue)
        pairingChannel = channel
        pairingServer = PairingServer()
        channel.start { [weak self] event in
            guard let self, channel === pairingChannel else { return }
            switch event {
            case .ready:
                // Cancelled before, the listener would take this connection down with it.
                pairingListener?.cancel()
                pairingListener = nil
            case .blob:
                // Never: a pairing takes no blob (`RemoteChannel.acceptsBlobs`), its channel ends first.
                break
            case .message(let json):
                guard var server = pairingServer,
                      let m = try? WireJSON.decode(PairingMessage.self, from: json) else {
                    channel.close(); return
                }
                do throws(PairingFailure) {
                    let answer = try server.receive(m)
                    pairingServer = server
                    if let answer { channel.send(answer) }
                    if server.confirmed, let key = server.key {
                        channel.finish()
                        pairingChannel = nil
                        handler?(.pairing(.paired(key, name: server.clientName ?? "", id: server.clientID ?? "")))
                        endPairing(nil)
                    } else if case .reveal = answer, let code = server.code {
                        handler?(.pairing(.compare(name: server.clientName ?? "", code: code)))
                    }
                } catch {
                    channel.close()
                    pairingChannel = nil
                    endPairing(error == .refused ? .refused : .failed("\(error)"))
                }
            case .closed(let how):
                pairingChannel = nil
                endPairing(how == .closed ? .closed : .failed("\(how)"))
            }
        }
    }

    /// Ends the window; `nil` says nothing (a new window replaces it, or `.paired` was said).
    private func endPairing(_ how: PairingEnd?) {
        guard !pairingClosed else { return }
        pairingClosed = true
        pairingDeadline?.cancel(); pairingDeadline = nil
        pairingListener?.cancel(); pairingListener = nil
        pairingChannel?.close(); pairingChannel = nil
        pairingServer = nil
        if let how { handler?(.pairing(.ended(how))) }
    }
}
