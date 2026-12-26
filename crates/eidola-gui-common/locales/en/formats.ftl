# Relative times (src/i18n/fmt.rs), shared by every surface that says how long
# ago or how far ahead something is. How figures, dates and lists are written is
# code (`eidola-i18n`'s `fmt`); only words are here.
#
# TRANSLATORS: these are short phrases that stand alone or after a separator
# ("Tides and the moon · 3d ago"), so lower case and compact, without a full
# stop. Abbreviate a unit where the language does so naturally. They are never
# put inside a sentence: a sentence about a time is its own message.

# Under a minute ago.
formats-now = just now
formats-today = today
formats-yesterday = yesterday
formats-tomorrow = tomorrow

# $count is a whole number, 1 or more.
formats-minutes-ago = { $count }m ago
formats-hours-ago = { $count }h ago
formats-days-ago = { $count }d ago
formats-weeks-ago = { $count }w ago
formats-months-ago = { $count }mo ago
formats-years-ago = { $count }y ago

# $count is a whole number, 1 or more. "In" as in "from now", not "within".
formats-in-days = in { $count }d
formats-in-weeks = in { $count }w
formats-in-months = in { $count }mo
formats-in-years = in { $count }y
