# The Library window (src/library.rs).
#
# English is the source locale: every message must exist here, and the build
# script generates one typed accessor per message from this file. A message
# missing from another locale falls back to English at runtime; a message that
# exists only in another locale is a build error.

# The badge on a Library row for a conversation one of the reader's agents
# opened from another one, naming the conversation it was delegated from. Such
# a row is a conversation the reader never started, so without this it stands
# in the listing with nothing saying where it came from.
library-row-parent = From { $parent }
# The accessible name of that badge once it can be activated (hovering the row,
# or reaching it with the keyboard cursor, makes it a link to the parent). Names
# what the click does and what it opens.
library-row-parent-open = Open { $parent }, the conversation this was delegated from
# Stands in for the parent's name where that conversation has never been named.
# A noun phrase, because it is composed into the two messages above.
library-row-parent-untitled = an untitled conversation

# The window's heading.
library-title = Library
# Names the list of conversations to a screen reader.
library-list = Spaces
# Stands in for a space with neither a title nor a first message.
library-row-untitled = Untitled space
# The row's two buttons are icons, so these are their names. $name is the space's
# title, or what stands in for it.
library-row-rename = Rename { $name }
library-row-archive = Archive { $name }
# Names the field a space's title is edited in.
library-rename-field = Rename space

library-loading = Loading your spaces…
# $chord is the keyboard shortcut for a new space ("⌘N"); leave it as it is.
library-empty = Nothing here yet — { $chord } starts a new space.
library-failed = Couldn't load your spaces.
library-retry = Retry
# A failed refresh over a list that stays on screen; pressing it tries again.
library-stale-retry = Couldn't refresh — retry
# The same failure said in full to a screen reader. $reason is what went wrong, a
# sentence of its own.
library-refresh-failed = Couldn't refresh your spaces. { $reason }
# Closes the message about a rename, an archive or a new space that was refused.
library-error-dismiss = Dismiss

# A quiet strip under the Library's heading when the account has a new version
# of the Terms of Service or Privacy Policy to accept. The first is shown while
# nothing is refused yet, the second once conversions and purchases are.
# TRANSLATORS: $date is a date already written in the reader's language.
library-terms-upcoming = The { -fixed-terms-of-service } or { -fixed-privacy-policy } changed. Accept the new version before { $date } to keep converting and buying credits.
library-terms-outstanding = The { -fixed-terms-of-service } or { -fixed-privacy-policy } changed. No more credits can be converted or bought until you accept the new version.
# The strip's one control, which opens the pane it names.
library-terms-review = Review in Settings ▸ Account
