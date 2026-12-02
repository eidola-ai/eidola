#!/usr/bin/env python3
"""The phone interface's UI test on the Android emulator: real taps and typing through
`adb shell input`, elements found by probe name in the WebView's accessibility tree
(`uiautomator dump`), as the iOS test (ios/UITests/PhoneUITests.swift) does with XCUITest:
the first run with a new account against the local dev stack and a checkout handed to the
browser, a whole conversation, settings applied live, the system back gesture, a cold
relaunch, and the update approved, fallen back from and reverted.

  ui_test.py ADB_SERIAL PACKAGE OUT

A development bundle mirrors its probes into the page as labelled, touch-transparent
elements; each one's bounds come from the dump, and a tap at its centre lands on the
canvas beneath. Screenshots go to OUT. Exits non-zero on the first failed step.
"""

import re
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from functools import cache

SERIAL, PKG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]


def adb(*args, capture=False):
    cmd = ["adb", "-s", SERIAL, *args]
    if capture:
        return subprocess.run(cmd, check=True, capture_output=True).stdout
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return None


def dump(rectangles=False):
    """Probe centres, or all accessibility rectangles per name."""
    for _ in range(3):
        try:
            adb("shell", "uiautomator", "dump", "/sdcard/ui.xml")
            xml = adb("shell", "cat", "/sdcard/ui.xml", capture=True).decode("utf-8", "replace")
            root = ET.fromstring(xml[xml.index("<"):])
            break
        except (subprocess.CalledProcessError, ET.ParseError, ValueError):
            time.sleep(1)
    else:
        return {}, False
    found = {}
    keyboard = False
    for node in root.iter("node"):
        if node.get("package", "").endswith("inputmethod.latin"):
            keyboard = True
        # A mirrored text field reports its name as its hint.
        name = node.get("content-desc") or node.get("text") or node.get("hint") or ""
        bounds = re.findall(r"-?\d+", node.get("bounds", ""))
        if name and len(bounds) == 4:
            x1, y1, x2, y2 = map(int, bounds)
            if rectangles:
                found.setdefault(name, []).append((x1, y1, x2, y2))
            else:
                found[name] = ((x1 + x2) // 2, (y1 + y2) // 2)
    return found, keyboard


def wait_for(name, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        nodes, _ = dump()
        if name in nodes:
            return nodes[name]
        time.sleep(1)
    fail(f"no {name}")


def wait_gone(name, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        nodes, _ = dump()
        if name not in nodes:
            return
        time.sleep(1)
    fail(f"{name} stayed")


def exists(name):
    nodes, _ = dump()
    return name in nodes


def tap(name, timeout=30):
    x, y = wait_for(name, timeout)
    adb("shell", "input", "tap", str(x), str(y))
    time.sleep(0.6)


@cache
def screen_size():
    size = adb("shell", "wm", "size", capture=True).decode()
    return tuple(map(int, re.findall(r"(\d+)x(\d+)", size)[-1]))


@cache
def screen_scale():
    density = adb("shell", "wm", "density", capture=True).decode()
    return int(re.findall(r"density:\s*(\d+)", density)[-1]) / 160


def band(rects):
    """The shared page's visible band, clear of the header and floating editor."""
    if "conversation/back" not in rects:
        fail("the shared space is no longer visible while scrolling")
    width, height = screen_size()
    top = rects["conversation/back"][0][3] + width * 0.06
    bottom = height - width * 0.16
    for rect in rects.get("space/composer", []):
        if rect[1] > top + width * 0.25:
            bottom = min(bottom, rect[1] - width * 0.04)
    return int(top), int(max(top + width * 0.25, bottom))


def visible_rect(name, rects):
    """A probe can remain laid out on an offscreen sibling page."""
    width, height = screen_size()
    top = rects.get("conversation/back", [(0, 0, 0, 0)])[0][3]
    return next((r for r in rects.get(name, [])
                 if 0 < (r[0] + r[2]) / 2 < width and r[3] > top
                 and r[1] < height - width * 0.1 and r[2] > r[0] and r[3] > r[1]), None)


def wait_rect(name, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        rects, _ = dump(rectangles=True)
        rect = visible_rect(name, rects)
        if rect:
            return rect
        if "space/error" in rects:
            fail("the shared space reported an error")
        time.sleep(1)
    fail(f"no visible {name}")


def drag_transcript(dy):
    """Scroll by dy physical pixels (positive: toward the start), clear of the map."""
    width, _ = screen_size()
    while abs(dy) > 1:
        rects, _ = dump(rectangles=True)
        top, bottom = band(rects)
        mid = (top + bottom) // 2
        step = max(-(bottom - top) * 7 // 10, min((bottom - top) * 7 // 10, dy))
        x = str(int(width * 0.45))
        adb("shell", "input", "swipe", x, str(mid - step // 2), x, str(mid + step // 2), "600")
        time.sleep(0.6)
        dy -= step


def tap_in_transcript(name, toward_end=False, tries=14):
    """Scroll a transcript probe into the visible band, then tap it."""
    width, _ = screen_size()
    for _ in range(tries):
        rects, _ = dump(rectangles=True)
        top, bottom = band(rects)
        rect = visible_rect(name, rects)
        if rect is None:
            # Android clips offscreen nodes to zero height at the viewport
            # edge. Their vertical position still tells us which way to
            # scroll; following only the initial hint can pass a short target
            # and then keep scrolling away from it.
            rect = next((r for r in rects.get(name, [])
                         if 0 < (r[0] + r[2]) / 2 < width and r[2] > r[0]), None)
        if rect:
            x, y = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
            if top <= y <= bottom and rect[3] > rect[1]:
                adb("shell", "input", "tap", str(x), str(y))
                time.sleep(0.6)
                return
            drag_transcript(min(600, top - y + 150) if y < top else -min(600, y - bottom + 150))
        else:
            drag_transcript(-600 if toward_end else 600)
    fail(f"no {name} in view")


def keyboard_up(timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = adb("shell", "dumpsys", "input_method", capture=True).decode()
        # The IME's own view can stay attached after it is hidden; Android
        # still reports mIsInputViewShown=true then. Only the manager's shown
        # state says whether Back would dismiss a keyboard or leave the page.
        if "mInputShown=true" in out:
            return True
        time.sleep(0.5)
    return False


def type_text(text):
    # `input text` takes %s for a space.
    adb("shell", "input", "text", text.replace(" ", "%s").replace("?", "\\?"))
    time.sleep(0.5)


def shot(name):
    png = adb("exec-out", "screencap", "-p", capture=True)
    with open(f"{OUT}/{name}.png", "wb") as f:
        f.write(png)
    print(f"shot {name}", flush=True)


def fail(message):
    shot("failure")
    print(f"FAIL: {message}", flush=True)
    sys.exit(1)


def focus_composer():
    """An idle leaf is a draft placeholder; tapping it activates the same shared editor."""
    width, _ = screen_size()
    rects, _ = dump(rectangles=True)
    rect = visible_rect("space/composer", rects)
    if rect is None:
        rect = next((r for name in rects if name.startswith("space/draft/inactive/")
                     if (r := visible_rect(name, rects))), None)
    if rect is None:
        fail("no visible shared draft")
    top = rects["conversation/back"][0][3] + width * 0.06
    x = min(rect[2] - width * 0.17, rect[0] + width * 0.24)
    y = max(top, min(rect[3] - width * 0.08, rect[1] + width * 0.23))
    adb("shell", "input", "tap", str(int(x)), str(int(y)))
    if not keyboard_up():
        fail("the shared composer did not open the keyboard")
    wait_for("space/composer")


def dismiss_keyboard():
    if keyboard_up(timeout=1):
        back()


def swipe_thread(left):
    width, height = screen_size()
    first = wait_rect("space/post/0")
    y = int(min(height - width * 0.35, first[3] + width * 0.24))
    start, end = (0.85, 0.15) if left else (0.15, 0.85)
    adb("shell", "input", "swipe", str(int(width * start)), str(y),
        str(int(width * end)), str(y), "600")
    time.sleep(1)


def launch():
    adb("shell", "am", "start", "-W", "-n", f"{PKG}/ai.eidola.shell.MainActivity")


def resumed():
    """The package of the activity in front."""
    out = adb("shell", "dumpsys", "activity", "activities", capture=True).decode()
    m = re.search(r"(?:topResumedActivity|mResumedActivity)[^\n]*?\s([a-zA-Z0-9_.]+)/", out)
    return m.group(1) if m else ""


def paper_luminance():
    """Mean luminance (0..1) of a row near the bottom of the page, above the system bar: the palette in force."""
    raw = adb("exec-out", "screencap", capture=True)
    w, h, _fmt = struct.unpack("<III", raw[:12])
    header = len(raw) - w * h * 4
    y = h * 9 // 10
    total, n = 0.0, 0
    for x in range(w // 10, w * 9 // 10, 7):
        i = header + (y * w + x) * 4
        r, g, b = raw[i], raw[i + 1], raw[i + 2]
        total += (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
        n += 1
    return total / n


def swipe_body(dy):
    """Scroll a screen's body (not a transcript) by dy pixels (negative: toward the end), in
    strokes that stay well inside the screen (a stroke from an edge is a system gesture)."""
    mid = 1200
    left = dy
    while abs(left) > 1:
        step = max(-900, min(900, left))
        adb("shell", "input", "swipe", "540", str(mid - step // 2), "540", str(mid + step // 2), "500")
        time.sleep(0.8)
        left -= step


def tap_scrolling(name, tries=8):
    """Tap a probe on a scrolling screen, scrolling toward the end until it is in view."""
    for _ in range(tries):
        nodes, _ = dump()
        if name in nodes and 200 < nodes[name][1] < 2150:
            break
        swipe_body(-500)
    tap(name)


def back():
    adb("shell", "input", "keyevent", "KEYCODE_BACK")
    time.sleep(1.0)


def introduction(prefix):
    wait_for("onboarding/cta/understood", 90)
    shot(f"{prefix}-about")
    tap("onboarding/cta/understood")
    wait_for("onboarding/cta/understood")
    shot(f"{prefix}-responsibility")
    tap("onboarding/cta/understood")
    wait_for("onboarding/cta/new-account")
    shot(f"{prefix}-get-started")


def first_run():
    """A fresh install: a new account under the terms rendered, the plans, the browser."""
    introduction("20-onboarding")
    tap("onboarding/cta/new-account")
    wait_for("onboarding/terms/terms-of-service", 60)
    wait_for("onboarding/terms/privacy-policy")
    shot("23-onboarding-consent")
    tap_scrolling("onboarding/cta/create")
    time.sleep(2)
    if exists("onboarding/copy/account-id/copy"):
        fail("an account was created without agreement")
    tap_scrolling("onboarding/agree")
    shot("24-onboarding-agreed")
    tap_scrolling("onboarding/cta/create")
    wait_for("onboarding/copy/account-id/copy", 90)
    shot("25-onboarding-new-account")
    wait_for("onboarding/terms-standing")
    swipe_body(-600)
    shot("25b-onboarding-agreement-not-recorded")
    tap_scrolling("onboarding/cta/saved")
    wait_for("onboarding/cta/plans")
    shot("26-onboarding-add-credit")
    tap("onboarding/cta/plans")
    wait_for("purchase/plan/0", 60)
    shot("27-plans")
    # Checkout is refused for the unrecorded agreement; the agreement is recorded again.
    tap("purchase/plan/0")
    wait_for("purchase/terms-required", 60)
    shot("27b-checkout-refused-for-the-terms")
    tap_scrolling("purchase/review-terms")
    wait_for("onboarding/terms/terms-of-service", 60)
    tap_scrolling("onboarding/agree")
    shot("27c-agree-again")
    tap_scrolling("onboarding/cta/record-agreement")
    wait_for("onboarding/terms-recorded", 60)
    shot("27d-agreement-recorded")
    tap_scrolling("onboarding/cta/continue")
    wait_for("purchase/plan/0", 60)
    tap("purchase/plan/0")
    deadline = time.time() + 30
    while resumed() in ("", PKG):
        if time.time() > deadline:
            fail("the browser did not open")
        time.sleep(1)
    time.sleep(4)
    print(f"checkout opened in {resumed()}", flush=True)
    shot("28-checkout-in-the-browser")
    launch()
    wait_for("purchase/opened", 30)
    time.sleep(4)
    shot("29-back-from-the-browser")
    # The system back gesture pops a screen inside the app.
    back()
    wait_for("onboarding/cta/purchase-later")
    tap("onboarding/cta/purchase-later")
    wait_for("library/settings", 30)
    shot("30-library-after-the-first-run")
    tap("library/settings")
    wait_for("settings/account")
    shot("31-settings")
    tap("settings/account")
    wait_for("account/balance", 60)
    wait_for("account/pool/0", 30)
    shot("32-account")
    tap_scrolling("account/reset")
    wait_for("account/reset/warning")
    shot("34-account-reset-armed")
    tap_scrolling("account/reset/keep")
    back()
    wait_for("settings/account")
    back()
    wait_for("library/new")


def settings():
    """Settings applied live, the wallet, About, the licences; back by the system gesture."""
    tap("library/settings")
    tap("settings/appearance")
    wait_for("appearance/day-night/night")
    time.sleep(1)
    day = paper_luminance()
    shot("40-appearance-day")
    tap("appearance/day-night/night")
    time.sleep(2)
    night = paper_luminance()
    shot("41-appearance-night-live")
    if not (day > 0.6 and night < 0.3):
        fail(f"the night palette did not apply live ({day:.2f} -> {night:.2f})")
    tap("appearance/text-size/larger")
    tap("appearance/text-size/larger")
    shot("42-appearance-larger-text-night")
    tap("appearance/text-size/reset")
    tap("appearance/day-night/system")
    time.sleep(2)
    if paper_luminance() < 0.6:
        fail("System did not follow the day setting")
    back()
    wait_for("settings/wallet")
    tap("settings/wallet")
    wait_for("wallet/refresh")
    time.sleep(2)
    shot("43-wallet")
    back()
    tap("settings/about")
    wait_for("about/licences")
    time.sleep(2)
    shot("44-about")
    tap_scrolling("about/licences")
    wait_for("licences/row/0", 30)
    shot("46-licences")
    tap("licences/row/0")
    shot("47-licence-text")
    back()
    back()
    back()
    wait_for("library/new")


def update():
    """Approved, restarted into and confirmed; a broken one falling back; reverted."""
    tap("library/settings")
    tap("settings/updates")
    wait_for("updates/serving/embedded", 30)
    deadline = time.time() + 30
    while time.time() < deadline and not (exists("updates/accept-claims") or exists("updates/approve")):
        time.sleep(1)
    if exists("updates/accept-claims"):
        shot("50-update-claims-changed")
        tap_scrolling("updates/accept-claims")
    wait_for("updates/approve", 30)
    shot("51-update-available")
    time.sleep(3)
    if not exists("updates/serving/embedded"):
        fail("something was staged before the approval")
    tap_scrolling("updates/approve")
    wait_for("library/settings", 120)
    tap("library/settings")
    tap("settings/updates")
    wait_for("updates/serving/update-confirmed", 30)
    swipe_body(-1500)
    shot("52-update-running-confirmed")
    swipe_body(1500)
    deadline = time.time() + 30
    while time.time() < deadline and not (exists("updates/accept-claims") or exists("updates/approve")):
        time.sleep(1)
    if exists("updates/accept-claims"):
        tap_scrolling("updates/accept-claims")
    wait_for("updates/approve", 60)
    tap_scrolling("updates/approve")
    time.sleep(8)
    shot("53-broken-update-on-trial")
    adb("shell", "am", "force-stop", PKG)
    launch()
    wait_for("library/settings", 90)
    tap("library/settings")
    wait_for("settings/updates")
    shot("54-settings-update-failed")
    tap("settings/updates")
    wait_for("updates/fell-back", 30)
    wait_for("updates/serving/update-confirmed")
    time.sleep(2)
    shot("55-update-fell-back")
    swipe_body(-6000)
    shot("55b-update-fell-back-running")
    tap_scrolling("updates/revert")
    wait_for("library/settings", 60)
    tap("library/settings")
    tap("settings/updates")
    wait_for("updates/serving/embedded", 30)
    swipe_body(-1500)
    shot("56-reverted-to-embedded")
    back()
    back()
    wait_for("library/new")


def conversation():
    """The desktop SpaceView hosted by mobile, addressed through its shared probes."""
    width, _ = screen_size()
    tap("library/new")
    wait_for("space/composer")
    focus_composer()
    shot("02-empty-keyboard-up")
    type_text("How do tides work, briefly?")
    shot("03-typed")
    tap("space/composer/post")
    shot("04-posting")
    wait_rect("space/post/1", 120)
    dismiss_keyboard()
    drag_transcript(width * 3)
    tap_in_transcript("space/post/1/reasoning", toward_end=True)
    shot("04b-answer-reasoning")
    tap_in_transcript("space/post/1/reasoning")
    drag_transcript(width * 3)
    shot("05-markdown-answer-top")

    # Shared bands reuse a probe name, so its registry entry may describe
    # the leaf's Ask-only menu. Address the 48 CSS-pixel band below post 0
    # directly, as the iOS harness does, converting to physical tap pixels.
    first = wait_rect("space/post/0")
    rects, _ = dump(rectangles=True)
    root_band_y = int(first[3] + 24 * screen_scale())
    if root_band_y > band(rects)[1]:
        fail("the first shared post's reply band is not visible")
    adb("shell", "input", "tap", str((first[0] + first[2]) // 2), str(root_band_y))
    tap("space/band/menu/reply")
    focus_composer()
    shot("06-replying")
    type_text("And why are there two a day?")
    tap("space/composer/post")
    wait_rect("space/post/3", 120)
    dismiss_keyboard()
    drag_transcript(width * 3)
    wait_rect("space/band/dot/0")
    wait_rect("space/band/dot/1")
    tap_in_transcript("space/band/dot/0")
    wait_rect("space/post/1")
    shot("07-branch-switched")
    swipe_thread(left=True)
    wait_rect("space/post/2")
    shot("08a-swiped-left")
    swipe_thread(left=False)
    wait_rect("space/post/1")
    shot("08b-swiped-right")
    tap_in_transcript("space/band/dot/1")

    drag_transcript(-width * 4)
    focus_composer()
    for i, line in enumerate(["Keep this shared draft", "Line two", "Line three",
                              "Line four", "Last line visible"]):
        if i:
            adb("shell", "input", "keyevent", "KEYCODE_ENTER")
        type_text(line)
    wait_rect("space/composer/post")
    shot("09-long-draft-keyboard")
    dismiss_keyboard()
    drag_transcript(width * 2)
    wait_rect("space/composer/home")
    shot("10a-floating-draft")
    tap("space/composer/home")
    shot("10b-docked-draft")

    minimap = wait_rect("space/minimap")
    x = str(int(minimap[0] + (minimap[2] - minimap[0]) * 0.6))
    map_height = minimap[3] - minimap[1]
    adb("shell", "input", "swipe", x, str(int(minimap[1] + map_height * 0.75)),
        x, str(int(minimap[1] + map_height * 0.2)), "600")
    shot("10c-minimap")
    tap("conversation/inspector")
    wait_for("space/inspector")
    shot("10d-inspector")
    tap("conversation/inspector")
    wait_gone("space/inspector")

    adb("shell", "cmd", "uimode", "night", "yes")
    time.sleep(2)
    shot("11-night-conversation")

    tap("conversation/back")
    wait_for("library/row/0")
    shot("12-library-night")
    adb("shell", "cmd", "uimode", "night", "no")
    time.sleep(2)
    shot("13-library-day")

    tap("library/row/0")
    wait_for("space/composer")
    wait_for("space/composer/post")
    shot("13b-draft-restored")
    tap("conversation/back")
    wait_for("library/new")
    tap("library/new")
    wait_for("space/composer")
    tap("conversation/back")
    wait_for("library/row/0")
    time.sleep(1)
    if exists("library/row/1"):
        fail("an untouched conversation was kept")

    # A cold relaunch starts with the shared view's first branch. Verify that
    # both saved threads remain navigable.
    adb("shell", "am", "force-stop", PKG)
    adb("shell", "am", "start", "-W", "-n", f"{PKG}/ai.eidola.shell.MainActivity")
    wait_for("library/row/0", 90)
    tap("library/row/0")
    wait_rect("space/post/1")
    tap_in_transcript("space/band/dot/1")
    wait_rect("space/post/3")
    shot("14-relaunched")
    back()
    wait_for("library/new")


def main():
    adb("shell", "cmd", "uimode", "night", "no")
    launch()
    first_run()
    shot("01-library-empty")
    conversation()

    # The other screens at night.
    adb("shell", "cmd", "uimode", "night", "yes")
    time.sleep(2)
    tap("library/settings")
    wait_for("settings/account")
    shot("70-night-settings")
    tap("settings/account")
    wait_for("account/balance", 60)
    shot("71-night-account")
    tap_scrolling("account/purchase")
    wait_for("purchase/plan/0", 60)
    shot("72-night-plans")
    back()
    back()
    tap("settings/updates")
    wait_for("updates/check")
    time.sleep(3)
    shot("74-night-updates")
    back()
    back()
    adb("shell", "cmd", "uimode", "night", "no")
    time.sleep(2)
    wait_for("library/new")

    settings()
    update()
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
