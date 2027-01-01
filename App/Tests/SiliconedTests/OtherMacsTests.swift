import Foundation
import Synchronization
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **The paired Macs read at launch** (`OtherMacs.boot`), a reader of the test's in the Keychain's place: the window's thread never waits
/// for the user's answer to macOS. No network: nothing read here has a Mac to look for or to lend to.
@MainActor @Suite(.serialized) final class OtherMacsTests {
    /// A Keychain that answers `answer` once let go.
    private final class Keychain: Sendable {
        let readings = Atomic(0), onMainThread = Atomic(false)
        private let gate = DispatchSemaphore(value: 0)
        private let answer: Pairings?
        init(_ answer: Pairings?) { self.answer = answer }
        func open() { gate.signal() }
        func read() -> Pairings? {
            readings.add(1, ordering: .relaxed)
            // Held there, the test would never end.
            if Thread.isMainThread { onMainThread.store(true, ordering: .relaxed); return answer }
            gate.wait()
            return answer
        }
    }

    private func macs(_ keychain: Keychain, lending: Bool = false, borrows: Bool = false) -> OtherMacs {
        UserDefaults.standard.set(lending, forKey: OtherMacs.lendingKey)
        UserDefaults.standard.set(borrows, forKey: OtherMacs.borrowsKey)
        return OtherMacs(local: AppState(library: MirrorStateTests.library()), readKeychain: { keychain.read() })
    }

    isolated deinit {
        UserDefaults.standard.removeObject(forKey: OtherMacs.lendingKey)
        UserDefaults.standard.removeObject(forKey: OtherMacs.borrowsKey)
    }

    /// Not answered yet: the launch goes on, nothing reads a second time nor says it could not be read, and the first launch's canvas
    /// is not for who borrows a Mac.
    @Test func theLaunchDoesNotWaitForTheAnswer() async {
        let keychain = Keychain(nil), macs = macs(keychain, lending: true, borrows: true)
        let boot = macs.boot()
        #expect(macs.reading && macs.borrows)
        #expect(macs.pairingBlocker != nil, "a pairing would do nothing, and says why")
        #expect(macs.load() == nil)
        macs.lending = true
        #expect(!macs.unreadable && macs.lendingProblem == nil && macs.pairings == nil)
        #expect(macs.boot() == nil)
        keychain.open()
        await boot?.value
        #expect(keychain.readings.load(ordering: .relaxed) == 1 && !keychain.onMainThread.load(ordering: .relaxed))
    }

    @Test func theAnswerIsAdopted() async {
        let held = Pairings(), keychain = Keychain(held), macs = macs(keychain, borrows: true)
        let boot = macs.boot()
        keychain.open()
        await boot?.value
        #expect(!macs.reading && macs.pairings == held && !macs.unreadable && macs.pairingBlocker == nil)
        #expect(!macs.borrows, "what was read says it now")
        #expect(macs.load() == held && keychain.readings.load(ordering: .relaxed) == 1)
    }

    /// Refused: said, and not asked a second time by the launch — lending on included.
    @Test func aRefusalIsReadOnce() async {
        let keychain = Keychain(nil), macs = macs(keychain, lending: true, borrows: true)
        let boot = macs.boot()
        keychain.open()
        await boot?.value
        #expect(macs.unreadable && macs.pairings == nil && !macs.reading)
        #expect(keychain.readings.load(ordering: .relaxed) == 1)
    }

    /// Settings asked macOS again at every opening after a refusal: once, then only where « Try Again » is clicked.
    @Test func settingsDoesNotAskAgainAfterARefusal() async {
        let keychain = Keychain(nil), macs = macs(keychain)
        keychain.open()
        await macs.settingsOpened()?.value
        #expect(macs.unreadable && keychain.readings.load(ordering: .relaxed) == 1)
        #expect(macs.settingsOpened() == nil && keychain.readings.load(ordering: .relaxed) == 1)
        keychain.open()
        await macs.ask()?.value
        #expect(macs.unreadable && keychain.readings.load(ordering: .relaxed) == 2)
        #expect(keychain.onMainThread.load(ordering: .relaxed) == false)
    }

    @Test func withNothingPairedTheKeychainIsNotRead() {
        let keychain = Keychain(nil), macs = macs(keychain)
        #expect(macs.boot() == nil && !macs.reading && keychain.readings.load(ordering: .relaxed) == 0)
    }
}
