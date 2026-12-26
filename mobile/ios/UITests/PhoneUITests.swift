// Drives the app's phone interface in the Simulator with real taps and typing: a development
// bundle (mobile/build-bundle.sh --dev-backend) whose default agent answers from
// mobile/tools/openai_stub.py on this machine, so a whole conversation runs through the shell's
// pipe and app-core's real turn. The page mirrors the accessibility tree as elements
// over the app's canvas, and a development bundle gives each its probe name as an identifier;
// this test finds them by it and taps their centres. Run by ios/test-ui.sh, which also records
// the screen.
import XCTest

final class PhoneUITests: XCTestCase {
    private let shots = ProcessInfo.processInfo.environment["SHOTS"]
    private var app: XCUIApplication!

    override func setUp() {
        continueAfterFailure = false
        app = XCUIApplication()
    }

    private func shot(_ name: String) {
        let png = XCUIScreen.main.screenshot().pngRepresentation
        let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
        if let shots { try? png.write(to: URL(fileURLWithPath: shots).appendingPathComponent("\(name).png")) }
    }

    /// The element of the probe named `name`: the name is its accessibility id.
    private func probe(_ name: String) -> XCUIElement {
        app.webViews.firstMatch.descendants(matching: .any)
            .matching(NSPredicate(format: "identifier == %@", name)).firstMatch
    }

    private func probes(prefix: String) -> [XCUIElement] {
        app.webViews.firstMatch.descendants(matching: .any)
            .matching(NSPredicate(format: "identifier BEGINSWITH %@", prefix)).allElementsBoundByIndex
    }

    /// A device asks for local network access at a new install's first connect to this Mac (the
    /// Simulator never does), and that connect fails while the prompt is up: allow it whenever it
    /// is up, then retry what failed (the onboarding's terms read offers a retry).
    private func allowLocalNetwork() {
        #if !targetEnvironment(simulator)
            let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
            let allow = springboard.alerts.buttons["Allow"]
            guard allow.exists else { return }
            // The alert can close between the check and the tap (answered on the device itself), and
            // an element tap then fails the test: tap where the button was, only while it is still up.
            let frame = allow.frame
            guard allow.exists, !frame.isEmpty else { return }
            springboard.coordinate(withNormalizedOffset: .zero)
                .withOffset(CGVector(dx: frame.midX, dy: frame.midY)).tap()
            let retry = app.webViews.firstMatch.descendants(matching: .any)
                .matching(NSPredicate(format: "identifier ENDSWITH '/retry'")).firstMatch
            if retry.waitForExistence(timeout: 5) {
                retry.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
            }
        #endif
    }

    @discardableResult
    private func waitFor(_ name: String, timeout: TimeInterval = 30) -> XCUIElement {
        let element = probe(name)
        let deadline = Date().addingTimeInterval(timeout)
        var found = element.exists || element.waitForExistence(timeout: min(timeout, 2))
        while !found && Date() < deadline {
            allowLocalNetwork()
            found = element.waitForExistence(timeout: 2)
        }
        if !found {
            shot("failure-\(name.replacingOccurrences(of: "/", with: "-"))")
            XCTFail("no \(name)")
        }
        return element
    }

    private func waitGone(_ name: String, timeout: TimeInterval = 60) {
        let gone = NSPredicate(format: "exists == false")
        let expectation = XCTNSPredicateExpectation(predicate: gone, object: probe(name))
        XCTAssertEqual(XCTWaiter().wait(for: [expectation], timeout: timeout), .completed, "\(name) stayed")
    }

    /// Tap a probe's centre: the touch lands on the canvas.
    private func tap(_ name: String) {
        waitFor(name).coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
    }

    /// The mean luminance (0 dark … 1 light) of a strip of the screen just under the status bar's
    /// height, where every screen paints only its paper: the palette in force.
    private func paperLuminance() -> CGFloat {
        let image = XCUIScreen.main.screenshot().image
        guard let cg = image.cgImage else { return -1 }
        let width = cg.width, height = cg.height
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let context = CGContext(data: &pixels, width: width, height: height, bitsPerComponent: 8,
                                bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        context?.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
        // A row near the bottom, above the home indicator: paper, under no text.
        let y = height * 9 / 10
        var sum: CGFloat = 0
        var count: CGFloat = 0
        for x in stride(from: width / 10, to: width * 9 / 10, by: 7) {
            let i = (y * width + x) * 4
            sum += (0.2126 * CGFloat(pixels[i]) + 0.7152 * CGFloat(pixels[i + 1]) + 0.0722 * CGFloat(pixels[i + 2])) / 255
            count += 1
        }
        return sum / count
    }

    /// Scroll a screen's body (not a transcript) by `dy` points (positive: toward the start), in
    /// strokes that stay well inside the window (a stroke from an edge is a system gesture).
    private func scrollBody(_ dy: CGFloat) {
        let window = app.windows.firstMatch
        let origin = window.coordinate(withNormalizedOffset: .zero)
        let midY = window.frame.midY
        let most = window.frame.height * 0.5
        var left = dy
        while abs(left) > 1 {
            let stroke = max(-most, min(most, left))
            origin.withOffset(CGVector(dx: window.frame.midX, dy: midY - stroke / 2))
                .press(forDuration: 0.05,
                       thenDragTo: origin.withOffset(CGVector(dx: window.frame.midX, dy: midY + stroke / 2)),
                       withVelocity: .slow, thenHoldForDuration: 0.3)
            left -= stroke
        }
    }

    /// Tap a probe on a scrolling screen, scrolling toward the end until it is in view.
    private func tapScrolling(_ name: String) {
        let element = probe(name)
        let window = app.windows.firstMatch
        for _ in 0..<10 {
            if element.exists && element.frame.midY < window.frame.maxY - 60 && element.frame.midY > 120 { break }
            scrollBody(-300)
        }
        tap(name)
    }

    /// The first run, on a fresh install, as far as the choice of an account.
    private func throughTheIntroduction(shots prefix: String?) {
        waitFor("onboarding/cta/understood", timeout: 60)
        if let prefix { shot("\(prefix)-about") }
        tap("onboarding/cta/understood")
        waitFor("onboarding/cta/understood")
        if let prefix { shot("\(prefix)-responsibility") }
        tap("onboarding/cta/understood")
        waitFor("onboarding/cta/new-account")
        if let prefix { shot("\(prefix)-get-started") }
    }

    private func keyboardUp() -> Bool {
        let up = app.keyboards.firstMatch.waitForExistence(timeout: 10)
        // The first keyboard of a fresh simulator teaches swipe typing over itself.
        let tutorial = app.buttons.matching(NSPredicate(format: "label == 'Continue' OR label == '继续'")).firstMatch
        if tutorial.waitForExistence(timeout: 1) { tutorial.tap() }
        return up
    }

    /// The shared SpaceView hosted by mobile, exercised through stable probes
    /// with real keyboard input and touch gestures.
    func testConversation() throws {
        XCUIDevice.shared.appearance = .light
        XCUIDevice.shared.orientation = .portrait
        app.launch()
        if probe("onboarding/cta/understood").waitForExistence(timeout: 8) {
            throughTheIntroduction(shots: nil)
            tap("onboarding/cta/skip-account")
        }
        waitFor("library/new", timeout: 60)
        tap("library/new")
        waitFor("space/composer")
        shot("shared-01-empty")
        focusSharedComposer()
        app.typeText("The first shared thread")
        shot("shared-02-keyboard")
        tap("space/composer/post")
        waitFor("space/post/1", timeout: 120)
        XCTAssertFalse(probe("space/error").exists)
        dismissSharedKeyboard()
        scrollShared(1400)
        shot("shared-03-answer")

        // The band's + belongs to the first post. Its sibling leaf also has a
        // +, so address this band's position rather than an ambiguous name.
        let first = waitFor("space/post/0")
        let rootBandY = first.frame.maxY + 24
        XCTAssertLessThan(rootBandY, app.frame.maxY - 100)
        app.windows.firstMatch.coordinate(withNormalizedOffset: .zero)
            .withOffset(CGVector(dx: first.frame.midX, dy: rootBandY)).tap()
        tap("space/band/menu/reply")
        focusSharedComposer()
        app.typeText("A different shared thread")
        tap("space/composer/post")
        waitFor("space/post/3", timeout: 120)
        dismissSharedKeyboard()
        scrollShared(1400)
        waitFor("space/band/dot/0")
        waitFor("space/band/dot/1")
        shot("shared-04-fork")
        tap("space/band/dot/0")
        sleep(1)
        waitForSharedPost(1)
        shot("shared-05-first-thread")

        // Horizontal input is handled by the shared branch scroller. The
        // strokes stay below the fork and clear of the scrollbar strip.
        let swipeY = min(app.frame.maxY - 150, probe("space/post/0").frame.maxY + 100)
        swipeShared(y: swipeY, left: true)
        waitForSharedPost(2)
        shot("shared-06-swiped-left")
        swipeShared(y: swipeY, left: false)
        waitForSharedPost(1)
        shot("shared-07-swiped-right")
        tap("space/band/dot/1")
        scrollShared(-1600)
        focusSharedComposer()
        app.typeText("Keep this shared draft\nLine two\nLine three\nLine four\nLast line visible")
        shot("shared-08-long-draft-keyboard")
        let postButton = waitFor("space/composer/post").frame
        XCTAssertLessThanOrEqual(postButton.maxY, app.keyboards.firstMatch.frame.minY + 2)
        dismissSharedKeyboard()

        // A retained draft floats while the page moves; See in context takes
        // the same editor back to its place in the tree.
        scrollShared(900)
        waitFor("space/composer/home")
        shot("shared-09-floating-draft")
        let originalDraftHeight = waitFor("space/composer").frame.height
        let resize = waitFor("space/composer/resize")
            .coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
        resize.press(forDuration: 0.05,
                     thenDragTo: resize.withOffset(CGVector(dx: 0, dy: -80)),
                     withVelocity: .slow, thenHoldForDuration: 0.2)
        sleep(1)
        XCTAssertGreaterThan(probe("space/composer").frame.height, originalDraftHeight + 40,
                             "the floating draft did not grow with its touch resize handle")
        shot("shared-09-resized-draft")
        tap("space/composer/home")
        sleep(1)
        shot("shared-10-docked-draft")
        XCTAssertFalse(probe("space/composer/home").exists, "the draft did not dock")
        let map = waitFor("space/minimap")
        map.coordinate(withNormalizedOffset: CGVector(dx: 0.6, dy: 0.75))
            .press(forDuration: 0.05,
                   thenDragTo: map.coordinate(withNormalizedOffset: CGVector(dx: 0.6, dy: 0.2)),
                   withVelocity: .slow, thenHoldForDuration: 0.2)
        shot("shared-11-minimap")
        XCTAssertTrue(probe("space/composer/home").waitForExistence(timeout: 5),
                      "dragging the map upward did not return to earlier posts and float the draft")
        tap("conversation/inspector")
        waitFor("space/inspector")
        shot("shared-12-inspector")
        tap("space/inspector/title")
        XCTAssertTrue(keyboardUp(), "the inspector title did not open the keyboard")
        app.typeText(" notes")
        shot("shared-12-inspector-keyboard")
        dismissSharedKeyboard()
        tap("conversation/inspector")
        waitGone("space/inspector")

        let tablet = app.frame.width >= 600
        XCUIDevice.shared.orientation = .landscapeLeft
        sleep(2)
        if tablet { XCTAssertGreaterThan(app.frame.width, app.frame.height) }
        shot(tablet ? "shared-13-ipad-landscape" : "shared-13-phone")
        XCUIDevice.shared.orientation = .portrait
        tap("conversation/back")
        tap("library/row/0")
        waitFor("space/composer")
        waitFor("space/composer/post")
        XCTAssertFalse(app.keyboards.firstMatch.exists,
                       "reopening the retained draft should leave the software keyboard closed")
        shot("shared-14-draft-restored")
        tap("conversation/back")
        waitFor("library/row/0")
    }

    private func focusSharedComposer() {
        let composer = probe("space/composer")
        let inactive = probes(prefix: "space/draft/inactive/").first {
            $0.frame.midX > 0 && $0.frame.midX < app.frame.width
                && $0.frame.maxY > probe("conversation/back").frame.maxY
                && $0.frame.minY < app.frame.maxY - 100
        }
        guard let frame = composer.exists ? composer.frame : inactive?.frame else {
            XCTFail("no visible shared draft")
            return
        }
        let visibleTop = probe("conversation/back").frame.maxY + 25
        app.windows.firstMatch.coordinate(withNormalizedOffset: .zero)
            .withOffset(CGVector(dx: min(frame.maxX - 70, frame.minX + 100),
                                 dy: max(visibleTop, min(frame.maxY - 35, frame.minY + 95)))).tap()
        XCTAssertTrue(keyboardUp(), "the shared composer did not open the keyboard")
        waitFor("space/composer")
    }

    private func dismissSharedKeyboard() {
        let done = app.buttons.matching(NSPredicate(format: "label == 'Done'")).firstMatch
        if done.exists {
            done.tap()
        } else {
            let top = waitFor("conversation/back").frame.maxY + 25
            app.windows.firstMatch.coordinate(withNormalizedOffset: .zero)
                .withOffset(CGVector(dx: app.frame.width - 55, dy: top)).tap()
        }
        sleep(1)
    }

    private func scrollShared(_ dy: CGFloat) {
        let window = app.windows.firstMatch
        let origin = window.coordinate(withNormalizedOffset: .zero)
        var remaining = dy
        while abs(remaining) > 1 {
            let top = probe("conversation/back").frame.maxY + 30
            let composer = probe("space/composer")
            let keyboard = app.keyboards.firstMatch
            let contentBottom = keyboard.exists ? keyboard.frame.minY - 80 : window.frame.maxY - 130
            let bottom = composer.exists && composer.frame.minY > top + 100
                ? min(composer.frame.minY - 20, contentBottom) : contentBottom
            let stroke = max(-(bottom - top) * 0.7, min((bottom - top) * 0.7, remaining))
            let middle = (top + bottom) / 2
            origin.withOffset(CGVector(dx: window.frame.width * 0.45, dy: middle - stroke / 2))
                .press(forDuration: 0.05,
                       thenDragTo: origin.withOffset(CGVector(dx: window.frame.width * 0.45, dy: middle + stroke / 2)),
                       withVelocity: .slow, thenHoldForDuration: 0.2)
            remaining -= stroke
        }
    }

    private func swipeShared(y: CGFloat, left: Bool) {
        let origin = app.windows.firstMatch.coordinate(withNormalizedOffset: .zero)
        origin.withOffset(CGVector(dx: app.frame.width * (left ? 0.85 : 0.15), dy: y))
            .press(forDuration: 0.05,
                   thenDragTo: origin.withOffset(CGVector(dx: app.frame.width * (left ? 0.15 : 0.85), dy: y)),
                   withVelocity: .slow, thenHoldForDuration: 0.2)
        sleep(1)
    }

    private func waitForSharedPost(_ index: Int) {
        let visible = NSPredicate { _, _ in
            let post = self.probe("space/post/\(index)")
            guard post.exists else { return false }
            let frame = post.frame
            return frame.midX > 0 && frame.midX < self.app.frame.width
                && frame.maxY > self.probe("conversation/back").frame.maxY
                && frame.minY < self.app.frame.maxY
        }
        let expectation = XCTNSPredicateExpectation(predicate: visible, object: nil)
        let result = XCTWaiter().wait(for: [expectation], timeout: 5)
        if result != .completed { shot("shared-failed-visible-post-\(index)") }
        XCTAssertEqual(result, .completed, "shared post \(index) was not on the selected branch")
    }

    /// Chinese through the system's Pinyin keyboard, on a simulator whose language is Chinese
    /// (test-ui.sh runs it on "eidola-phone-zh", where Pinyin is the first keyboard and the app
    /// speaks zh-Hans): the marked text of a composition, a candidate chosen, the words sent
    /// and answered.
    func testChineseInput() throws {
        app.launch()
        // A fresh install opens on the first run, in the app's zh-Hans words; going on without
        // an account leads to the Library.
        throughTheIntroduction(shots: "60-zh-onboarding")
        tap("onboarding/cta/skip-account")
        waitFor("library/new", timeout: 60)
        shot("15-library-zh")
        // The other screens, in Chinese.
        tap("library/settings")
        waitFor("settings/account")
        shot("61-zh-settings")
        tap("settings/account")
        waitFor("account/set-up")
        shot("62-zh-account-none")
        tap("account/back")
        tap("settings/appearance")
        waitFor("appearance/day-night/system")
        shot("63-zh-appearance")
        tap("appearance/back")
        tap("settings/updates")
        waitFor("updates/check")
        sleep(2)
        shot("64-zh-updates")
        tap("updates/back")
        tap("settings/about")
        waitFor("about/licences")
        shot("65-zh-about")
        tap("about/back")
        tap("settings/back")
        waitFor("library/new")
        tap("library/new")
        focusSharedComposer()
        for key in ["n", "i", "h", "a", "o"] { app.keyboards.keys[key].tap() }
        sleep(1)
        shot("16-ime-composing")
        let candidate = app.descendants(matching: .any).matching(NSPredicate(format: "label == '你好'")).firstMatch
        XCTAssertTrue(candidate.waitForExistence(timeout: 5), "no 你好 candidate")
        candidate.tap()
        sleep(1)
        shot("17-ime-committed")
        tap("space/composer/post")
        waitFor("space/post/1", timeout: 120)
        dismissSharedKeyboard()
        scrollShared(3000)
        shot("18-chinese-answer")
        tap("conversation/back")
        waitFor("library/row/0")
    }

    /// Run after `testConversation` with the simulator switched to dark (test-ui.sh): a cold
    /// launch finds the conversation, in the night palette.
    func testRelaunchAtNight() throws {
        app.launch()
        waitFor("library/row/0", timeout: 60)
        shot("12-library-night")
        tap("library/row/0")
        // A conversation reopens at its newest post.
        let anyPost = app.webViews.firstMatch.descendants(matching: .any)
            .matching(NSPredicate(format: "identifier BEGINSWITH 'space/post/'")).firstMatch
        XCTAssertTrue(anyPost.waitForExistence(timeout: 30), "the conversation did not reopen")
        sleep(1)
        shot("13-conversation-night-end")
        scrollShared(3000)
        shot("14-conversation-night-start")
        // The other screens at night.
        tap("conversation/back")
        tap("library/settings")
        waitFor("settings/account")
        shot("70-night-settings")
        tap("settings/account")
        waitFor("account/balance", timeout: 60)
        shot("71-night-account")
        tapScrolling("account/purchase")
        waitFor("purchase/plan/0", timeout: 60)
        shot("72-night-plans")
        tap("purchase/back")
        tap("account/back")
        tap("settings/appearance")
        waitFor("appearance/day-night/system")
        shot("73-night-appearance")
        tap("appearance/back")
        tap("settings/updates")
        waitFor("updates/check")
        sleep(3)
        shot("74-night-updates")
        tap("updates/back")
        tap("settings/about")
        waitFor("about/licences")
        shot("75-night-about")
    }

    /// A fresh install's first run against the local dev stack's real gateway (behind its
    /// attesting shim): the introduction, a new account created under the terms snapshot the
    /// consent page rendered, its credentials, the plans, a checkout handed to the system
    /// browser, and back in the app the balance read again with the purchase in it.
    func testOnboardingAccount() throws {
        XCUIDevice.shared.appearance = .light
        app.launch()
        throughTheIntroduction(shots: "20-onboarding")
        tap("onboarding/cta/new-account")
        // The documents this account will accept, as the gateway lists them.
        waitFor("onboarding/terms/terms-of-service", timeout: 60)
        waitFor("onboarding/terms/privacy-policy")
        shot("23-onboarding-consent")
        // Not agreed: the Create button is off, and a tap on it creates nothing.
        tapScrolling("onboarding/cta/create")
        sleep(2)
        XCTAssertFalse(probe("onboarding/copy/account-id/copy").exists, "created without agreement")
        tapScrolling("onboarding/agree")
        shot("24-onboarding-agreed")
        tapScrolling("onboarding/cta/create")
        waitFor("onboarding/copy/account-id/copy", timeout: 90)
        waitFor("onboarding/copy/account-secret/copy")
        shot("25-onboarding-new-account")
        // The stand-in refused the creation's agreement: the page says so and offers it again.
        waitFor("onboarding/terms-standing")
        scrollBody(-600)
        shot("25b-onboarding-agreement-not-recorded")
        tapScrolling("onboarding/cta/saved")
        waitFor("onboarding/cta/plans")
        shot("26-onboarding-add-credit")
        tap("onboarding/cta/plans")
        waitFor("purchase/plan/0", timeout: 60)
        shot("27-plans")

        // Checkout is refused for the unrecorded agreement; the agreement is recorded again.
        tap("purchase/plan/0")
        waitFor("purchase/terms-required", timeout: 60)
        shot("27b-checkout-refused-for-the-terms")
        tapScrolling("purchase/review-terms")
        waitFor("onboarding/terms/terms-of-service", timeout: 60)
        tapScrolling("onboarding/agree")
        shot("27c-agree-again")
        tapScrolling("onboarding/cta/record-agreement")
        waitFor("onboarding/terms-recorded", timeout: 60)
        shot("27d-agreement-recorded")
        tapScrolling("onboarding/cta/continue")
        waitFor("purchase/plan/0", timeout: 60)

        // Checkout leaves for the system browser.
        tap("purchase/plan/0")
        let safari = XCUIApplication(bundleIdentifier: "com.apple.mobilesafari")
        XCTAssertTrue(safari.wait(for: .runningForeground, timeout: 30), "the browser did not open")
        sleep(4)
        shot("28-checkout-in-the-browser")
        // A phone sends the app to the background; an iPad may open the browser in a window over
        // it, leaving it in the foreground, and the return is then only a regained focus.
        if UIDevice.current.userInterfaceIdiom == .phone {
            XCTAssertEqual(app.state, .runningBackground)
        }
        app.activate()
        waitFor("purchase/opened", timeout: 30)
        // Back in the foreground, the balance is read again: the purchase is in it.
        sleep(4)
        shot("29-back-from-the-browser")

        tap("purchase/back")
        waitFor("onboarding/cta/purchase-later")
        tap("onboarding/cta/purchase-later")
        waitFor("library/settings", timeout: 30)
        shot("30-library-after-the-first-run")

        // The account: its credentials, and the balance read again since the browser, with the
        // purchase in it as a pool of its own.
        tap("library/settings")
        waitFor("settings/account")
        shot("31-settings")
        tap("settings/account")
        waitFor("account/balance", timeout: 60)
        waitFor("account/pool/0", timeout: 30)
        shot("32-account")
        tap("account/secret/reveal")
        sleep(1)
        shot("33-account-secret-shown")
        tap("account/secret/reveal")
        // Copied while masked: the clipboard gets the secret, not the dots (ios/test-ui.sh compares
        // it with the secret the stand-in last saw).
        tap("account/secret/copy")
        sleep(1)
        tapScrolling("account/reset")
        waitFor("account/reset/warning")
        shot("34-account-reset-armed")
        tapScrolling("account/reset/keep")
        waitFor("account/reset")
        tap("account/back")
        tap("settings/back")
        waitFor("library/new")
    }

    /// Settings that apply at once: the night palette from Appearance, the text size; then the
    /// wallet, About and the licences.
    func testSettings() throws {
        XCUIDevice.shared.appearance = .light
        app.launch()
        waitFor("library/settings", timeout: 60)
        tap("library/settings")
        tap("settings/appearance")
        waitFor("appearance/day-night/night")
        sleep(1)
        let day = paperLuminance()
        shot("40-appearance-day")
        tap("appearance/day-night/night")
        sleep(2)
        let night = paperLuminance()
        shot("41-appearance-night-live")
        XCTAssertGreaterThan(day, 0.6, "not the day palette before")
        XCTAssertLessThan(night, 0.3, "the night palette did not apply live")
        tap("appearance/text-size/larger")
        tap("appearance/text-size/larger")
        sleep(1)
        shot("42-appearance-larger-text-night")
        tap("appearance/text-size/reset")
        tap("appearance/day-night/system")
        sleep(2)
        XCTAssertGreaterThan(paperLuminance(), 0.6, "System did not follow the light simulator")
        tap("appearance/back")
        tap("settings/wallet")
        waitFor("wallet/refresh")
        sleep(2)
        shot("43-wallet")
        tap("wallet/back")
        tap("settings/about")
        waitFor("about/licences")
        sleep(2)
        shot("44-about")
        scrollBody(-600)
        shot("45-about-end")
        tapScrolling("about/licences")
        waitFor("licences/row/0", timeout: 30)
        shot("46-licences")
        tap("licences/row/0")
        sleep(1)
        shot("47-licence-text")
        tap("licences/back")
        tap("about/back")
        tap("settings/back")
        waitFor("library/new")
    }

    /// The verified update, approved here: the check offers a release (a fixture the harness
    /// serves, taken as verified: no release recording a bundle can be signed outside a
    /// release); nothing is staged until the approval; approved, it is downloaded, checked,
    /// staged and activated, and the app restarts into it and confirms it. Then an update that
    /// never starts: the next launch is back on the confirmed one, and says so. Then the way
    /// back to the bundle built into the app.
    func testUpdate() throws {
        XCUIDevice.shared.appearance = .light
        app.launch()
        waitFor("library/settings", timeout: 60)
        tap("library/settings")
        tap("settings/updates")
        waitFor("updates/serving/embedded", timeout: 30)
        if probe("updates/accept-claims").waitForExistence(timeout: 30) {
            shot("50-update-claims-changed")
            tapScrolling("updates/accept-claims")
        }
        waitFor("updates/approve", timeout: 30)
        shot("51-update-available")
        // The approval gate: offered and verified, but nothing is staged until the tap.
        sleep(3)
        XCTAssertTrue(probe("updates/serving/embedded").exists)
        tapScrolling("updates/approve")
        // Staged, activated, the app reloaded into it; its first frame confirmed it.
        waitFor("library/settings", timeout: 120)
        tap("library/settings")
        tap("settings/updates")
        waitFor("updates/serving/update-confirmed", timeout: 30)
        sleep(2)
        scrollBody(-1500)
        shot("52-update-running-confirmed")

        // The next release never starts.
        scrollBody(1500)
        if probe("updates/accept-claims").waitForExistence(timeout: 30) {
            tapScrolling("updates/accept-claims")
        }
        waitFor("updates/approve", timeout: 60)
        tapScrolling("updates/approve")
        sleep(8)
        shot("53-broken-update-on-trial")
        app.terminate()
        app.launch()
        waitFor("library/settings", timeout: 60)
        tap("library/settings")
        waitFor("settings/updates")
        shot("54-settings-update-failed")
        tap("settings/updates")
        waitFor("updates/fell-back", timeout: 30)
        waitFor("updates/serving/update-confirmed")
        sleep(2)
        shot("55-update-fell-back")
        scrollBody(-6000)
        shot("55b-update-fell-back-running")

        // Back to the bundle built into the app.
        tapScrolling("updates/revert")
        waitFor("library/settings", timeout: 60)
        tap("library/settings")
        tap("settings/updates")
        waitFor("updates/serving/embedded", timeout: 30)
        sleep(2)
        scrollBody(-1500)
        shot("56-reverted-to-embedded")
    }
}
