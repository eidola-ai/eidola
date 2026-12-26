# Menus, window titles, the Settings sections, the window frame on Linux and the
# menu-bar item on macOS (src/lib.rs, src/settings.rs, src/chrome.rs and
# src/status_item/ in the desktop app).
#
# Where other text names one of these ("Settings ▸ Backends", "the View menu"), it
# uses the words given here for that language.

# The Eidola menu. "About", "Hide", "Hide Others", "Show All" and "Quit" are the
# wording macOS itself uses for them in each language.
menu-about = About Eidola
menu-check-updates = Check for Updates…

# Opens the onboarding window.
menu-get-started = Get Started
menu-settings = Settings…

# Opens the list of saved spaces.
menu-library = Library…

# Opens the Record: this computer's own log of attestations, requests and
# spending. The noun, not the verb.
menu-record = Record…

# Turns the local proxy on or off. One item for both, because the menu is not
# rebuilt when the proxy changes.
menu-proxy = Start/Stop Proxy
menu-hide = Hide Eidola
menu-hide-others = Hide Others
menu-show-all = Show All
menu-quit = Quit

# The Space menu. A space is a conversation's page; this menu takes the place of
# the usual File menu.
menu-space = Space

# Also in the Dock menu and the menu-bar item.
menu-new-space = New Space

# A submenu listing the templates by name.
menu-new-space-from-template = New Space from Template

# One template, where there is no submenu (Linux). $title is its name.
menu-new-space-from = New Space from “{ $title }”

# The inspector is the panel at the side of a space. One item for both, because
# the menu is not rebuilt when the panel opens.
menu-inspector = Show/Hide Inspector
menu-close-window = Close Window

# The Edit menu, in the wording macOS uses for these in each language.
menu-edit = Edit
menu-undo = Undo
menu-redo = Redo
menu-cut = Cut
menu-copy = Copy
menu-paste = Paste
menu-select-all = Select All
menu-find = Find in Conversation

# The verb: quote the selected text, in a reply here or in another conversation.
menu-quote = Quote
menu-quote-in-reply = Quote in Reply
menu-quote-elsewhere = Quote in Another Conversation…

# The View menu: the size of all text in the app.
menu-view = View
menu-actual-size = Actual Size
menu-zoom-in = Zoom In
menu-zoom-out = Zoom Out

# The Window menu. "Zoom" resizes the window, and is the wording macOS uses.
menu-window = Window
menu-minimize = Minimize
menu-zoom = Zoom

# Window titles. A title is not drawn in the window: it names it in the Window menu,
# the window switcher and the screen reader's list of windows.

window-title-library = Library
window-title-record = The Record
window-title-settings = Settings
window-title-updates = Updates

# Settings: the list of sections at the side of the window.

# The list itself, for screen readers.
settings-sections = Settings sections
settings-general = General

# What runs or serves models: Eidola's service, this computer, other servers.
settings-backends = Backends
settings-network = Network
settings-templates = Templates
settings-agents = Agents
settings-proxy = Proxy
settings-account = Account
settings-wallet = Wallet

# The section being shown, for screen readers. $pane is its name in the list.
settings-content = { $pane } settings

# The window frame and menu Eidola draws itself on Linux.

# The button that opens the menu, and the menu.
chrome-menu = Eidola menu
chrome-minimize = Minimize window
chrome-maximize = Maximize window
chrome-restore = Restore window size
chrome-close = Close window

# The item in the macOS menu bar. It stays while no window is open.

status-open = Open Eidola

# Ends the app and the models it is running, where "Quit" in the Eidola menu
# only closes its windows.
status-quit = Quit Eidola

# One line for each model on this computer. $name is the model's name. "file
# missing": the model still runs, but its file is no longer where it was.
status-engine-running = { $name } — running
status-engine-running-file-missing = { $name } — running (file missing)
status-engine-loading = { $name } — loading…
status-engine-loading-file-missing = { $name } — loading… (file missing)
status-engines-none = No models running
status-engines-checking = Checking on-device engines…
status-engines-unlisted = Couldn't list installed models
