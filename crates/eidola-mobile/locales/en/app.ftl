# The app's frame (src/ui/app.rs).

# Shown while the app opens its profile.
app-starting = Opening…
# The profile could not be opened; $reason is why, in whole sentences.
app-start-failed = Eidola couldn’t open its data on this device.
app-start-failed-detail = { $reason }

# Shared by every screen (src/ui/widgets.rs).

# The back chevron's accessible name.
nav-back = Back
# The copy verb beside a value, and its accessible name — the same verb with
# the subject its row supplies ($label), so a screen reader hears which.
nav-copy = Copy
nav-copy-label = Copy { $label }

# The app started but its shell would not confirm this version, so nothing done
# now would be kept. $reason is why, in whole sentences.
app-confirm-failed = The shell around this app didn’t confirm this version, so nothing you do now would be kept. { $reason }

# Takes the copy verb's place for a moment once the value is on the clipboard.
nav-copied = Copied

# A value read out with the name above it, as a screen reader says the two.
nav-labelled = { $label }: { $value }

# Said by a screen reader after a control's name while the control is dimmed
# and takes no tap.
nav-unavailable = Unavailable now

# Failed calls to the shell, the native program around the app
# (src/ui/shell_copy.rs). What the shell itself reported is quoted after them.

# The shell answered no. $kind is selected on, never shown.
shell-refused =
    { $kind ->
        [io] The shell couldn’t read or write its files.
        [not-found] The shell couldn’t find what was asked for.
        [unknown] The shell doesn’t know how to do this.
       *[other] The shell refused the request.
    }

# No answer came back at all.
shell-unreachable = The shell around this app didn’t answer.

# An answer came back, and was not one this app understands.
shell-unreadable = The shell gave an answer this app can’t read.

# The shell is older than this app needs. Both are contract version numbers.
shell-contract = This app needs a newer shell: this one speaks contract version { $contract }, and the app needs version { $needed } or later.
