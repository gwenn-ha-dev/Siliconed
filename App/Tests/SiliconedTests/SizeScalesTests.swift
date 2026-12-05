import XCTest
@testable import Siliconed

/// **The two-scale Size table** (`SizeScales`): every cell computed, not trusted — the proportion (exact, or how far), the
/// area, the multiple of 32, each family's limits — and the notation `silicontrol` reads. Pure: no weights, no machine.
final class SizeScalesTests: XCTestCase {
    private let families: [Family] = [.zImage, .anima, .krea2, .mossImage]

    private func cell(_ r: SizeRatio, _ q: SizeResolution) -> SizeCell { SizeScales.cell(r, q)! }

    /// Every ratio × resolution has a cell; every side is a multiple of 32 (the strictest family rule, so all families'), at least 512,
    /// and within the area each scale names: 1K about 1 Mpx (0.9 to 1.1), 2K about 4 Mpx (3.6 to 4.2), 4K about 16 (16 to 17).
    func testEveryCellIsMultipleOf32AndNearItsArea() {
        for ratio in SizeScales.ratios {
            for q in SizeResolution.allCases {
                let c = cell(ratio, q)
                XCTAssertEqual(c.width % 32, 0, "\(ratio) \(q)")
                XCTAssertEqual(c.height % 32, 0, "\(ratio) \(q)")
                XCTAssertGreaterThanOrEqual(min(c.width, c.height), Format.minimumSide)
                let mpx = Double(c.area) / 1_000_000
                switch q {
                case .oneK: XCTAssertTrue((0.9...1.1).contains(mpx), "\(ratio) 1K \(mpx)")
                case .twoK: XCTAssertTrue((3.6...4.2).contains(mpx), "\(ratio) 2K \(mpx)")
                case .fourK: XCTAssertTrue((16.0...17.0).contains(mpx), "\(ratio) 4K \(mpx)")
                }
                XCTAssertEqual(c.ratio.orientation, c.format.orientation, "\(ratio)")
            }
        }
    }

    /// The proportions the table claims, checked by arithmetic: exact everywhere but 9:16 and 16:9 at 1K, which are a 4:7
    /// (1.6 % off), and 2:3 and 9:16 at 4K (MiniMax-H3-Image's sizes, 0.3 % and 0.2 % off), all shown « ≈ ». At 2K,
    /// 1440 × 2560 is exactly 9:16.
    func testProportionsAreExactExceptTheOnesShownApproximate() {
        func turned(_ r: SizeRatio) -> [SizeRatio] { [r, SizeRatio(r.height, r.width)] }
        let approximate = Set(turned(SizeRatio(9, 16)).map { "\($0)@1K" }
                              + (turned(SizeRatio(2, 3)) + turned(SizeRatio(9, 16))).map { "\($0)@4K" })
        for ratio in SizeScales.ratios {
            for q in SizeResolution.allCases {
                let c = cell(ratio, q)
                let exact = c.width * ratio.height == c.height * ratio.width
                let shownApproximate = approximate.contains("\(ratio)@\(q.rawValue)")
                XCTAssertEqual(exact, !shownApproximate, "\(ratio) \(q)")
                XCTAssertEqual(c.isApproximate, shownApproximate, "\(ratio) \(q)")
                XCTAssertEqual(c.deviation == 0, exact)
                XCTAssertLessThan(c.deviation, q == .oneK ? 0.02 : 0.004, "\(ratio) \(q)")
            }
        }
        let tall = cell(SizeRatio(9, 16), .oneK)
        XCTAssertEqual([tall.width, tall.height], [768, 1344])
        XCTAssertEqual(tall.actualRatio, SizeRatio(4, 7))
        XCTAssertEqual(tall.deviation, 0.0159, accuracy: 0.0001)
        let wide = cell(SizeRatio(16, 9), .oneK)
        XCTAssertEqual([wide.width, wide.height], [1344, 768])
        let exact = cell(SizeRatio(9, 16), .twoK)
        XCTAssertEqual([exact.width, exact.height], [1440, 2560])
        XCTAssertFalse(exact.isApproximate)
    }

    /// The table, as published (the issue's, with 9:16 at 2K made exact; 4K MiniMax-H3-Image's): the pixels of each
    /// portrait, the landscapes their turn.
    func testTheTable() {
        let portraits: [(SizeRatio, [(Int, Int)])] = [
            (SizeRatio(1, 1), [(1024, 1024), (2048, 2048), (4096, 4096)]),
            (SizeRatio(4, 5), [(896, 1120), (1792, 2240), (3584, 4480)]),
            (SizeRatio(3, 4), [(864, 1152), (1728, 2304), (3552, 4736)]),
            (SizeRatio(2, 3), [(832, 1248), (1664, 2496), (3360, 5024)]),
            (SizeRatio(9, 16), [(768, 1344), (1440, 2560), (3072, 5472)]),
        ]
        for (r, sizes) in portraits {
            for (q, (w, h)) in zip(SizeResolution.allCases, sizes) {
                XCTAssertEqual([cell(r, q).width, cell(r, q).height], [w, h], "\(r) \(q)")
                let turned = SizeRatio(r.height, r.width)
                XCTAssertEqual([cell(turned, q).width, cell(turned, q).height], [h, w], "\(turned) \(q)")
            }
        }
        XCTAssertNil(SizeScales.cell(SizeRatio(21, 9), .oneK))
    }

    /// Per family, a cell is either rendered by `Format.check` or refused for the family's own limit — never for the shared
    /// rules (multiples, floor); only Anima refuses, and only past 2048 px a side: its 2K is the square alone.
    func testFamilyLimits() {
        for family in families {
            for ratio in SizeScales.ratios {
                for q in SizeResolution.allCases {
                    let c = cell(ratio, q)
                    let refusal = SizeScales.refusal(c, family: family)
                    let limit = Format.maximumSide(for: family)
                    if max(c.width, c.height) <= limit { XCTAssertNil(refusal, "\(family) \(ratio) \(q)") }
                    else {
                        guard case .formatRefused(_, _, .sideTooLong, let bound)? = refusal else { return XCTFail("\(family) \(ratio) \(q)") }
                        XCTAssertEqual(bound, limit)
                    }
                }
            }
        }
        for ratio in SizeScales.ratios {
            let c = cell(ratio, .twoK)
            XCTAssertEqual(SizeScales.refusal(c, family: .anima) == nil, ratio == SizeRatio(1, 1), "\(ratio)")
            XCTAssertNil(SizeScales.refusal(cell(ratio, .oneK), family: .anima))
            XCTAssertNil(SizeScales.refusal(c, family: .zImage))
        }
    }

    /// **MiniMax-H3-Image draws no less than 2048²**: none of 1K, and of 2K only the square; every other cell under it is
    /// refused for its area, the bound said in pixels. Its 4K is whole, and offered: its recipe goes to 16 Mpx.
    func testH3ImageKeepsTheSquareAt2KAndAll4K() {
        for ratio in SizeScales.ratios {
            for q in SizeResolution.allCases {
                let c = cell(ratio, q), refusal = SizeScales.refusal(c, family: .h3Image)
                if q == .fourK || (ratio == SizeRatio(1, 1) && q == .twoK) {
                    XCTAssertNil(refusal, "\(ratio) \(q)")
                    XCTAssertTrue(SizeScales.offers(c, family: .h3Image), "\(ratio) \(q)")
                    continue
                }
                XCTAssertFalse(SizeScales.offers(c, family: .h3Image), "\(ratio) \(q)")
                guard case .formatRefused(_, _, .areaTooSmall, let bound)? = refusal else { return XCTFail("\(ratio) \(q): \(String(describing: refusal))") }
                XCTAssertEqual(bound, 2048 * 2048)
            }
        }
    }

    /// **4K is offered to the model made for it alone.** The engine renders 4096² for most families (Z-Image's positions
    /// reach 8192 px a side), but their recipes stop at 2048²: the table does not offer them four times their largest
    /// size. Their 1K and 2K are offered exactly as the preflight takes them (Anima's 2K, the square alone). The table is
    /// the pictures': a video's canvas is its publisher's (`FamilyTraits.video`).
    func testFourKIsOfferedToH3ImageAlone() {
        for family in Family.allCases where !family.traits.video {
            for ratio in SizeScales.ratios {
                let c = cell(ratio, .fourK)
                XCTAssertEqual(SizeScales.offers(c, family: family), family == .h3Image, "\(family) \(ratio)")
                guard family != .h3Image else { continue }
                for q in [SizeResolution.oneK, .twoK] {
                    let c = cell(ratio, q)
                    XCTAssertEqual(SizeScales.offers(c, family: family), SizeScales.refusal(c, family: family) == nil, "\(family) \(ratio) \(q)")
                }
            }
        }
        XCTAssertNil(SizeScales.refusal(cell(SizeRatio(1, 1), .fourK), family: .zImage))
    }

    /// The table finds its own cells back, and nothing else: the default menu's 896 × 1152 (7:9) is no cell.
    func testMatchingAFormat() {
        for ratio in SizeScales.ratios {
            for q in SizeResolution.allCases {
                let c = cell(ratio, q)
                XCTAssertEqual(SizeScales.cell(matching: c.format), c)
            }
        }
        XCTAssertNil(SizeScales.cell(matching: RecommendedFormat(896, 1152)))
        XCTAssertNil(SizeScales.cell(matching: RecommendedFormat(832, 1216)))
    }

    /// `3:4@2K` gives the table's pixels, case aside; the refusals say which part is wrong.
    func testSilicontrolNotation() throws {
        for ratio in SizeScales.ratios {
            for q in SizeResolution.allCases {
                XCTAssertEqual(try SizeScales.parse("\(ratio)@\(q.rawValue)"), .cell(cell(ratio, q)))
                XCTAssertEqual(try SizeScales.parse("\(ratio)@\(q.rawValue.lowercased())"), .cell(cell(ratio, q)))
            }
        }
        XCTAssertEqual(try SizeScales.parse("3:4@2K").sides(multiple: 16).height, 2304)
        XCTAssertThrowsError(try SizeScales.parse("21:9@1K")) { XCTAssertEqual($0 as? SizeScaleError, .unknownRatio("21:9")) }
        XCTAssertEqual(try SizeScales.parse("3:4@4K"), .cell(cell(SizeRatio(3, 4), .fourK)))
        XCTAssertThrowsError(try SizeScales.parse("3:4@8K")) { XCTAssertEqual($0 as? SizeScaleError, .unknownResolution("8K")) }
        for bad in ["3:4@1e3", "3:4@inf", "3:4@0", "3:4@-1", "3:4@1.5MP", "3:4@."] {
            XCTAssertThrowsError(try SizeScales.parse(bad), bad) {
                guard case .unknownResolution = $0 as! SizeScaleError else { return XCTFail(bad) }
            }
        }
        for bad in ["3:4", "3@2K", "a:b@2K", "3:4@", "0:4@1K", "3:4@2K@1K"] {
            XCTAssertThrowsError(try SizeScales.parse(bad), bad) {
                if case .unreadable = $0 as! SizeScaleError {} else if bad == "3:4@" {} else { XCTFail(bad) }
            }
        }
        XCTAssertTrue(SizeScales.looksLikeScale("3:4@2K"))
        XCTAssertFalse(SizeScales.looksLikeScale("832x1216"))
        XCTAssertFalse(SizeScales.looksLikeScale("1024"))
    }

    /// **A proportion and its megapixels** (`21:9@1.5`, issue 21): each side the family's multiple nearest the exact one, the
    /// area and the proportion within a few percent; then `Format.check` judges, as for a size typed by hand.
    func testProportionAndMegapixels() throws {
        func sides(_ text: String, _ family: Family) throws -> (width: Int, height: Int) {
            guard case .area(let a) = try SizeScales.parse(text) else { throw SizeScaleError.unreadable(text) }
            return a.sides(multiple: Format.multiple(for: family))
        }
        for family in [Family.krea2, .qwenImage21] {
            let (w, h) = try sides("21:9@1.5", family)
            let m = Format.multiple(for: family)
            XCTAssertEqual([w % m, h % m], [0, 0], "\(family)")
            XCTAssertEqual(Double(w * h) / (1.5 * 1024 * 1024), 1, accuracy: 0.03, "\(family)")
            XCTAssertEqual(Double(w) / Double(h) / (21.0 / 9), 1, accuracy: 0.03, "\(family)")
            XCTAssertNoThrow(try Format.check(width: w, height: h, family: family), "\(family)")
        }
        XCTAssertEqual(try sides("21:9@1.5", .krea2).width, 1920); XCTAssertEqual(try sides("21:9@1.5", .krea2).height, 816)
        XCTAssertEqual(try sides("21:9@1,5", .qwenImage21).width, 1920); XCTAssertEqual(try sides("21:9@1,5", .qwenImage21).height, 832)
        // 1 MP is 1024², as 1K: a quarter is the smallest square the models draw.
        XCTAssertEqual(try sides("1:1@0.25", .krea2).width, 512); XCTAssertEqual(try sides("1:1@0.25", .krea2).height, 512)
        XCTAssertEqual(try sides("1:1@1", .zImage).width, 1024)
        // A side under 512: refused, and the refusal says so.
        let (w, h) = try sides("16:9@0.25", .krea2)
        XCTAssertThrowsError(try Format.check(width: w, height: h, family: .krea2)) {
            guard case .formatRefused(_, _, .sideTooShort, _)? = $0 as? EngineError else { return XCTFail("\($0)") }
        }
        // Past the family's farthest proportion (MiniMax H3's 4:1), with both sides at least 512: refused for the proportion.
        let (fw, fh) = try sides("5:1@1.5", .h3)
        XCTAssertThrowsError(try Format.check(width: fw, height: fh, family: .h3)) {
            guard case .formatRefused(_, _, .ratioTooFar, 4)? = $0 as? EngineError else { return XCTFail("\($0)") }
        }
        // An absurd area stays an integer, and the check refuses its side.
        let (bw, _) = try sides("1:1@99999999999999999999", .zImage)
        XCTAssertThrowsError(try Format.check(width: bw, height: bw, family: .zImage))
    }

    /// The default menu is not touched: its list is the one the check has always judged.
    func testDefaultMenuUnchanged() {
        XCTAssertEqual(ModelCard.recommendedFormats.count, 10)
        XCTAssertEqual(ModelCard.recommendedFormats[3], RecommendedFormat(896, 1152))
    }

    /// **The size a model is prepared and rendered at when none is chosen** (`ModelCard.firstFormat`, which the
    /// background preparation, `add` and the kept settings take): one its family draws, for every model. The table's
    /// square is not: H3-Image draws nothing under 2048², and its preparation at 1024² compiled nothing its render used
    /// (05/12/2026, the mini's full pass).
    func testTheBackgroundPreparationTakesTheModelsFirstSize() throws {
        for card in ModelCard.allCards {
            let f = ModelCard.firstFormat(of: card)
            XCTAssertNoThrow(try Format.check(width: f.width, height: f.height, family: card.family), card.id)
        }
        let h3Image = try XCTUnwrap(ModelCard.allCards.first { $0.family == .h3Image })
        let square = ModelCard.recommendedFormats[0]
        XCTAssertThrowsError(try Format.check(width: square.width, height: square.height, family: .h3Image))
        XCTAssertEqual(ModelCard.firstFormat(of: h3Image), RecommendedFormat(2048, 2048))
        XCTAssertEqual(ModelCard.firstFormat(of: nil), square)
    }
}
