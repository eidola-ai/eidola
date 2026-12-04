# Device checklist

What to prepare before a shell build goes onto a physical device, and the exact steps of a session. Everything that can be proven in the Simulator or the emulator is proven there first; a device session proves only what they cannot.

## What only a device proves

- WebGPU on real hardware (the Simulator and the emulator fall back to WebGL2).
- The real keyboard and IME over the webview, and the safe areas of a real screen.
- The pipe over the device's own network, including the iOS Local Network permission prompt.
- The app surviving a lock and unlock mid-run (files are `completeUntilFirstUserAuthentication`).
- `F_FULLFSYNC` cost on real storage.

## Before the session (on the Mac)

- [ ] `just mobile-ios-test` and `just mobile-android-test` pass on this commit.
- [ ] Xcode is signed in to an Apple ID on team `JPK236247S` (Xcode → Settings → Accounts); the build uses automatic signing with the bundle id `ai.eidola.app.ios.dev` (`IOS_TEAM` names another team).
- [ ] Builds made ahead, one per bundle, each with the digest `build.sh` prints noted:
  - the contract test page: `mobile/ios/build.sh --device --bundle mobile/contract-test`
  - the app bundle: `mobile/ios/build.sh --device` (it builds `mobile/build/bundle` first)
- [ ] The Mac's LAN address noted (`ipconfig getifaddr en0`), and the echo server ready to start on it: `python3 mobile/tools/echo_server.py 7777 0.0.0.0`.
- [ ] With the macOS firewall on, incoming connections allowed for `python3` and `tinfoil-shim-mock` (macOS asks the first time each listens on the LAN).
- [ ] A file `contract-echo.txt` holding `<LAN address>:7777`, for the test page to find the echo server.

## On the device

- [ ] Developer Mode on (Settings → Privacy & Security), paired and trusted; it shows in `xcrun devicectl list devices` (note its identifier as `DEVICE`).
- [ ] On the same Wi-Fi as the Mac; Auto-Lock set long for the session.
- [ ] No other build of `ai.eidola.app.ios.dev` installed, or one that may be replaced.
- [ ] **Local network access** is asked for at the app's first connect to a LAN address after it is installed, and someone taps Allow once. It lasts as long as the app stays installed (a build installed over it keeps it) and an uninstall resets it, so on a test device that runs unattended, keep the dev build installed between sessions.

## The session

1. Install and launch once. This first run has no echo server and fails its pipe checks; it only creates the shell's directories.

   ```sh
   xcrun devicectl device install app --device "$DEVICE" mobile/ios/build/DerivedData/Build/Products/Debug-iphoneos/EidolaShell.app
   xcrun devicectl device process launch --device "$DEVICE" ai.eidola.app.ios.dev
   ```

2. Start the echo server, give the test page its address, and restart the run (an empty `contract-progress.json` starts a fresh one):

   ```sh
   python3 mobile/tools/echo_server.py 7777 0.0.0.0 &
   : >| contract-progress.json
   for f in contract-echo.txt contract-progress.json; do
     xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
       --domain-identifier ai.eidola.app.ios.dev --source "$f" \
       --destination "Library/Application Support/Eidola/files/$f"
   done
   xcrun devicectl device process launch --terminate-existing --device "$DEVICE" ai.eidola.app.ios.dev
   ```

3. Allow the Local Network prompt when it appears. That run may fail its pipe checks while the prompt was up; if so, repeat step 2's copy of `contract-progress.json` and the relaunch. Wait for `contract: PASS n/n` on screen (about a minute).
4. Copy the report back: `xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer --domain-identifier ai.eidola.app.ios.dev --source "Library/Application Support/Eidola/files/contract-report.json" --destination .`
5. Long-press the app icon → **Bundle digest**. The sheet's digest equals the page's `serving embedded, digest …` line and the value `build.sh` printed.
6. Swipe the app away and reopen it: `restart: PASS`.
7. Lock the device during a fresh run (step 2) and unlock it after a minute: the run resumes and ends in `contract: PASS`. Writes from background work while locked are for the app to prove once it does any; the protection class allows them.
8. The app's self-test over the LAN: `IOS_TEAM=… mobile/self-test.sh ios --device "$DEVICE"` (attestation over the pipe and its refusal, the barrier, the profile across a cold relaunch, throughput, the self-update with its fallback and revert; evidence in `mobile/build/self-test/ios-device/`). It installs over the app and starts afresh without uninstalling, so the local network grant holds; on a new install it waits up to three minutes for the Allow.
9. Install the real-bundle build and check what only the device shows: rendering backend (WebGPU), typing with the software keyboard, safe areas.
10. The phone interface by real taps: `mobile/ios/test-ui.sh build/ui-device --device "$DEVICE"` runs the first run (the account, the agreement, a checkout in the browser and the balance read again on return), settings and the update. Leave the Allow prompt to the test. Keep the Mac's keyboard off the device (Settings → General → AirPlay & Continuity → Cursor and Keyboard), or the software keyboard never comes up. On a device the test runner types about a key a minute and loses keys, so check the shared space view by hand using the steps below.

The page's console reaches the system log in a debug build: `idevicesyslog -u "$DEVICE" -p EidolaShell` (libimobiledevice) shows it as `console:` lines, with the shell's own.

## Shared space view

Mobile hosts the desktop space view from `eidola-gui-common`, with a mobile header, touch targets and keyboard handling. The focused iOS Simulator runner is `mobile/ios/test-space-ui.sh`; set `DEVICE_TYPE=com.apple.CoreSimulator.SimDeviceType.iPad-mini-A17-Pro` and `UI_SIMULATOR=eidola-shared-space-ipad` for a separate iPad mini simulator. The full Android UI runner (`mobile/android/test-ui.sh`) exercises the same shared probes alongside the account, settings and update flows.

- [ ] Start a space and type with the software keyboard. Post a message, read the streamed reply, and scroll while it arrives. The draft and Post button remain above the keyboard.
- [ ] Use the **+** band below a post that already has a reply, then **Reply**, and post on the new fork. Switch between the two threads using the branch dots, then by swiping left and right below the fork. Vertical scrolling still reads the current thread.
- [ ] At a thread's end, tap its empty draft and type several lines. Scroll upward until the draft floats and resize it by dragging its top handle; **See in context** takes that same draft back to its place. Drag the scrollbar minimap to move through the thread and inspect the branch layout.
- [ ] Open and close the inspector. Check the title field with the keyboard visible. On the iPad mini, rotate between portrait and landscape while reading and while composing; the caret, draft controls and minimap remain reachable.
- [ ] Go Back to the library and reopen the space: the unfinished draft remains. Start another space and go Back without typing: the empty space disappears from the library.
- [ ] With a hardware keyboard attached, check Find, editing shortcuts and sending with Command-Return. Disconnect it and check software-keyboard entry again.
- [ ] Relaunch in dark mode and reopen the saved conversation. Check text, code blocks, fork bands and minimap contrast on the device's screen.

## Afterwards

- [ ] `xcrun devicectl device uninstall app --device "$DEVICE" ai.eidola.app.ios.dev`, unless the session's owner says to keep it (a dedicated test device keeps it, and with it the local network grant).
- [ ] Stop the echo server.

## Android devices

Not used yet: the emulator covers the contract. A device run is the same as `android/test-emulator.sh` with `adb -s <serial>` in place of the emulator, the echo address in `no_backup/files/contract-echo.txt` (`adb shell run-as ai.eidola.app.android.dev` writes it on a debuggable build), and only on a device its owner has offered.
