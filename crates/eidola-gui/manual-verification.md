# Manual verification — macOS status item, the background app, login item, the command-line link, the startup dialog, the network pane

The AppKit half of the app lifecycle (task 17, waves 3 and 3b) is a live-system surface no test platform reaches (see AGENTS.md → App lifecycle → "What only a human can verify"). This is the release-verification procedure for it. The cheap oracle for the activation policy:

```text
lsappinfo info -only ApplicationType $(pgrep -x Eidola)
# "Foreground" = Regular (Dock icon); "UIElement" = Accessory (menu-bar-only)
```

Build: `just build gui` (or `cargo build -p eidola-gui -p eidola-cli && ./scripts/package-gui-app.sh debug`), then `open crates/eidola-gui/build/Eidola.app`.

**The model in one line:** while the app is open it is an ordinary macOS app — Dock icon and menu bar even with no windows. **⌘Q retires it to the background** (windows close, Dock indicator goes, process and engines stay). **Full shutdown is the status menu's Quit Eidola.**

## The status item

1. A hexagon-lattice glyph appears at the right of the menu bar as soon as the app launches. (If the SF Symbol is missing on your macOS it falls back to the word "Eidola" — either is correct, neither should be invisible.)
2. Click it. The menu reads: **Open Eidola · New Space · ─── · engine line(s) · ─── · Quit Eidola ⌘Q**.
3. The engine section is grey and unclickable. With no models loaded it says "No models running". Load a model in Settings → Backends → Local, then reopen the status menu: the line now names the model and says "running" (and "loading…" while its engine warms). **Reopen the menu** to see the change — the menu re-reads at open, not while it is on screen.
4. **New Space** opens a fresh space window. **Open Eidola** focuses an existing window, or opens the Library when there is none.

## Closing windows changes nothing (the wave-3b reversal)

5. With a space window open, close it (⌘W). Expected: the **Dock icon stays**, the menu bar still says "Eidola", and **⌘N opens a new space**. `lsappinfo` still reads `"Foreground"`. (This is the behaviour wave 3 got wrong — the old build went menu-bar-only here and the reflexive ⌘N landed in whatever app was frontmost.)
6. Close every window and leave it a minute. Nothing changes; the app is simply an app with no windows.

## ⌘Q retires to the background

7. With one or more windows open, press **⌘Q** (or Eidola ▸ Quit). Expected: **every window closes**, the **Dock icon disappears**, the app's menu bar goes away, the status item is still in the menu bar, and the **process is still running** — `pgrep -x Eidola` finds it and `lsappinfo` now reads `"UIElement"`. *Watch for the failure this replaced:* the window must actually go — if the app goes menu-bar-only while a window is still on screen (that window then sitting under another app's menu bar), the deferred sweep has regressed.
8. **Loaded engines survive.** Load a local model first (Settings → Backends → Local → Load), confirm `pgrep -fl llama-server` lists a child, then ⌘Q. Expected: the app is `UIElement` **and the `llama-server` child is still running**. Open the status menu — the engine line still says "running", so the bus bridge and the stores are alive too.
9. **The way back.** From the retired state, each of these must bring the app back to `Foreground` with a window, **same pid**: the status menu's **Open Eidola**; the status menu's **New Space**; **Spotlight** "Eidola"; **`open -a Eidola`**; double-clicking the app in Finder. (There is no Dock icon while retired, so there is no Dock click to test.) After any of them, ⌘N / ⌘, / ⌘W all work — that is the check that matters.
10. Retire and reopen a couple of times. No flicker, no stuck state, no duplicate status items.
11. **⌘Q sticks even against work in flight.** Pick "New Space from Template ▸" (or click a Library row) and press ⌘Q immediately. Expected: the app retires and **stays** retired — no window appears a moment later and the app does not come back to the front. (The space itself still commits; only its window is abandoned.)

## Full shutdown

12. With a model loaded (as in 8), pick **Quit Eidola** from the status menu. Expected: process gone, and `pgrep -fl llama-server` empty — the status menu's Quit is the wave-2 `on_app_quit` teardown path.
13. Repeat, but this time open the status menu and press **⌘Q** while it is open, instead of clicking the row. Expected: the same full shutdown. *If nothing happens*, note it — the `NSMenuItem` key equivalent is the "⌘Q while focused on the toolbar app" affordance and the clickable row is the guaranteed door; report it so the doc can be corrected rather than worked around.
14. **⌘Q must not be stolen by the status menu while a window is open.** With a window focused and the status menu **closed**, ⌘Q must *retire* (step 7), never full-quit. (`NSStatusItem` menus are not part of the main menu, so their key equivalents should fire only while the menu is open — this step is the check on that assumption.)
15. From the **already retired** state, ⌘Q (whichever menu takes it) is a **full shutdown**, not a second retire — there is nothing left to retire.
16. **No status item ⇒ ⌘Q is the old full quit.** Hard to force deliberately; if you ever see the app launch without the menu-bar glyph, ⌘Q there must end the process rather than leave an invisible one.

## Open at login

17. Settings → General has a **Startup** section: "Open at login" with a switch and one muted line.
18. **Known gap, not a bug to file:** turning this on makes login open the ordinary **windowed** app, not the background/menu-bar layer — `SMAppService.mainAppService` takes no arguments, so `--windowless` is unreachable through it (options recorded in `src/login_item.rs`). The row's copy says "Eidola opens with your session" for exactly that reason; if it ever promises the menu bar again without the LaunchAgent change landing, that is the bug.
19. Running from `crates/eidola-gui/build/Eidola.app` (ad-hoc signed, not in /Applications), expect the honest unavailable state: switch dimmed and inert, line reads "Unavailable — this needs macOS 13 or later, and an installed, signed app." **This is the expected dev-build state**, not a bug. If it *is* settable in your build, so much the better — go on.
20. Copy the bundle to /Applications and launch it from there. Turn the switch on: System Settings → General → Login Items should list Eidola under "Open at Login". Turn it off: the entry disappears.
21. Turn it on, then remove/deny Eidola in System Settings → Login Items, then reopen Eidola's Settings → General. Expected: the switch still reads on and the line says macOS is waiting for you (`RequiresApproval`) — not a silent "off".
22. A refusal (unsigned bundle, denied) shows macOS's own wording in a red banner under the row and leaves the switch where the system actually is — it never flips optimistically.
23. Nothing is remembered app-side: the switch's state comes only from the system, so deleting `~/Library/Application Support/eidola` must not change it.

## The command-line link

Settings → General → **Command line** links `/usr/local/bin/eidola` to the running bundle's `Contents/MacOS/eidola-cli`. The tests write only into temporary directories, so the real location is checked here. **At no point here may macOS show an administrator dialog.** Note what is at `/usr/local/bin/eidola` before you start (`ls -l /usr/local/bin/eidola`) and put it back afterwards.

24. With nothing at `/usr/local/bin/eidola`, open Settings → General. The row reads "Not installed…" and names `/usr/local/bin`. On a stock Mac that directory is root-owned or missing, so there is **no Install button**: a box says only an administrator can change it and shows a `sudo` command (with `sudo mkdir -p` first when the directory is missing) and a **Copy** button.
25. Press **Copy**, paste the command into Terminal and run it. Switch back to Eidola. Expected: with nothing pressed, the row reads "Installed — … through /usr/local/bin/eidola" and the box is gone. In a **new** Terminal window, `which eidola` prints `/usr/local/bin/eidola`, `readlink /usr/local/bin/eidola` prints this bundle's `Contents/MacOS/eidola-cli`, and `eidola --help` runs. With a local model downloaded, `eidola model list` shows it as the app does (the linked CLI finds the bundle's engine through the link).
26. On a Mac where you can write to `/usr/local/bin`, the row offers **Install** instead of the box. Press it: the row reads Installed, with no prompt of any kind.
27. **Moved app.** Quit Eidola fully (status menu ▸ Quit Eidola), move `Eidola.app` to another folder, and open it from there. Settings → General now says the link points at a copy of Eidola that is no longer there, naming the old path, and shows the `sudo ln -sf` command (or offers **Update link**, where you can write to the directory). Run it and switch back; the row reads Installed again and `readlink` names the new location.
28. **Another copy.** With two copies of the app on disk, install from one and open Settings in the other: the row says `/usr/local/bin/eidola` runs another copy and shows the command that updates the link (or **Update link**).
29. **Never clobber.** Replace the link with a regular file (`sudo rm /usr/local/bin/eidola && echo 'echo mine' | sudo tee /usr/local/bin/eidola`), then switch away from General and back. The row names the file, says Eidola won't replace it, and offers **no button and no command**. Repeat with a link to something else (`sudo ln -sf /bin/echo /usr/local/bin/eidola`): the row names `/bin/echo` and offers neither. Neither file is touched.
30. **Translocation.** Download a build, leave it quarantined in `~/Downloads` and open it from there (macOS runs it from an `AppTranslocation` path). The row says macOS is running it from a temporary location and asks you to move it to Applications; there is no verb.
31. **Development builds** (`crates/eidola-gui/build/Eidola.app`) are real bundles, so the row works there too and links to the build directory. Remember to update or remove that link afterwards.
32. **Language.** In Settings → General ▸ Language, choose **Français**. At once, with no restart, the whole window reads in French, the General pane's command-line row included; the Terminal command and the paths do not change. So do the menu bar, the Dock icon's menu, the menu-bar glyph's menu and the title of every open window. The **Fenêtre** menu still lists the open windows and still offers the system's own window commands. Each language is offered under its own name in every language. Choose **Suivre le système** to go back, and check that the choice survives a relaunch.
33. On Linux the General pane has no Command line section.

## The app icon

34. The Dock icon, the ⌘Tab switcher, and Finder's Get Info all show the hexagon-grid mark — ink on paper in Circadian Day, a warm cluster on the night tile in Night, never the generic blank-document icon (which is what a missing or misnamed `Contents/Resources/AppIcon.icns` / `Assets.car` gives you). On Tahoe, Appearance → Icon style Tinted should recolor the ground and leave the mark white. `mdls -name kMDItemDisplayName crates/eidola-gui/build/Eidola.app` is not the oracle here; look at it.
35. Shrink a Finder window to list view and check the 16 pt slot: the cells should still be countable, not a smudge. That slot is drawn from the reduced-detail master into the `.icns` (`brand/AGENTS.md`), so if it looks like the full-detail mark scaled down, the `.icns` was built from the wrong source. Tahoe may serve the catalog instead; the `.icns` is the fallback and the pre-Tahoe path.

## The startup-failure dialog

The other AppKit surface no test platform reaches: it is an `NSAlert` presented before `Application::run`, so neither the driver nor the visual tier can render it (see AGENTS.md → Startup failures).

36. With Eidola already running, launch a **second** copy from a terminal: `crates/eidola-gui/build/Eidola.app/Contents/MacOS/Eidola`. Expected: a critical alert titled **"Eidola is already open"** whose body names the holding pid and the database path and says to quit it and try again, with a single **Quit** button. Pressing Quit ends that second process (exit status 1) and leaves the first one untouched — same pid, same windows, engines still loaded.
37. The same line is on stderr either way, so a terminal launch is legible without the dialog.
38. **No crash report.** The failure this replaced was a `panic_cannot_unwind` inside AppKit's `applicationDidFinishLaunching:` — SIGABRT, exit 134, and macOS's "Eidola quit unexpectedly" report. If you see that report, the construction has moved back inside `Application::run`.
39. An ordinary launch with nothing else holding the database is unchanged: no dialog, no extra window, the usual first window.
40. **A refused schema reaches the same dialog.** Hard to stage by hand — turso keeps `user_version` in the WAL, so patching the `.db` header does nothing — so this one is normally taken on trust from `a_refused_schema_surfaces_at_open_database_not_at_construction`. If you do end up with a database the build refuses (one from before v0.1.0, or from a newer build), the launch must show "Eidola can't start" quoting the refusal, **not** a window full of failed panes.

## Settings → Network against the real network

Tests drive this pane over stub stores, a real database, and a stand-in Tor network that never dials; nothing in them touches the Tor network, a VPN or Mullvad's servers. These steps do, so they are a person's.

41. **Tor's status moves.** With Settings → Network open on Direct, choose **Tor**. Within a second the Tor section appears reading "Tor is starting (…%)" and the percentage climbs in steps, then "Tor is connected." — without sending a message first. Open a conversation and send one; the Record's connection row says `tor`.
42. **Blocked.** Block outbound Tor (for example a firewall rule refusing everything but DNS, or a network known to filter it) and quit and reopen Eidola with Tor chosen. Open Settings → Network: the status reads one of the "Tor isn't making progress (…%): …" sentences with a reason that matches the cause, and a message sent meanwhile fails with "Tor couldn't carry this request: … It wasn't sent, over Tor or any other way." Lift the block; the status reaches "connected" by itself.
43. **Start now.** Set only the Eidola backend to Tor in Settings → Backends → Eidola (the default stays Direct), quit and reopen Eidola, open Settings → Network: it reads "Tor isn't running yet" with **Start now**. Press it from the keyboard (Tab to it, Space): the verb goes, the status starts moving, and the keyboard lands on the pane rather than the window root (VoiceOver announces the Network region).
44. **Mullvad's list.** Turn on **Mullvad's list** with `se` in Countries. Within a few seconds the summary reads "N proxies from Mullvad's list. Fetched just now." with N in the dozens, and no Mullvad row is listed one by one. **Fetch again** reads "Fetching…" while it runs. Change the countries to `se, nl` and **Apply**: N grows. Turn the list off: the summary goes and the pool keeps any hand-entered proxies.
45. **The VPN off.** Connected to Mullvad, choose **SOCKS proxies** with the list filled and send a message: the Record's connection row says `socks5h`. Disconnect the VPN and send another: it fails with "The SOCKS proxy couldn't carry this request: … couldn't be reached; if it is your VPN's, check that the VPN is connected. It wasn't sent, through another proxy or any other way." — and nothing reaches Eidola from your own address (a packet capture on the default interface shows no connection to the gateway).
46. **IVPN by hand.** Connected to IVPN, add `socks5.<server>.wg.ivpn.net:1080` for a server other than the one you are connected to; a message goes through it. The row reads "… · no username" and never shows a password, here or in `eidola transport socks list`.
47. **The connected server's proxy is refused.** Add `10.64.0.1:1080` (Mullvad's address for the server you are connected to): the band under the form explains it, in English (app-core's own words), and the pool is unchanged.
48. **An empty pool.** Remove every proxy and turn the list off with SOCKS proxies chosen: the red warning reads "SOCKS proxies are chosen, but the pool is empty…", and a message sent fails with "there are no proxies in the pool — add one in Settings ▸ Network".
49. **An external server over Tor.** Add an OpenAI-compatible server at an `http://` or LAN address, then pick **Tor** on its Network row in its detail under Settings → Backends: the choice springs back to Direct and the band under the row explains why. At an `https://` public address the choice stands and its requests go over Tor.
50. **Another door.** With Settings → Network open, run `eidola configure --transport tor` in a terminal: the pane moves to Tor and Tor starts, without touching the window.
51. **VoiceOver.** Each default chip reads "Default transport: …" with its selected state; each refusal band is read with the control's name first; the Mullvad switch reads its name and state.
52. **Language.** With another language chosen in Settings → General, Settings → Network reads wholly in it, and so does each backend's detail under Settings → Backends.

## Regression sweep (nothing here should have moved)

53. Every window still opens and closes normally: space, Library, Record, Settings, Participants, About, Updates, onboarding.
54. Dock right-click → New Space / Library… still works while a window is open.
55. `--windowless` still runs with no window and quits on `SIGTERM`. On macOS it starts retired (`UIElement`) with a status item, and its status-menu Quit is a full shutdown.
56. **Linux is unchanged:** no tray, the windowed app quits with its last window / Ctrl+Q (a full shutdown), and the background layer is `eidola service` + `--windowless`.

## Reduced motion

57. **macOS.** With Eidola running, turn on System Settings → Accessibility → Display → Reduce motion, then press a step's button in Get Started: the next step is in place at once, without a glide.
58. **Linux.** With Eidola running, turn animations off on the desktop (GNOME: Settings → Accessibility → Seeing → Reduce Animation; or `gsettings set org.gnome.desktop.interface enable-animations false`): the same step change stops gliding without a restart, and glides again once it is back on. Started without a settings portal, Eidola prints one line saying the setting is not available, and glides.
