# The conversation: its posts, their buttons, the composer, and the panels over
# them (src/space.rs and src/space_view/).
#
# English is the source locale: every message must exist here, and the build
# script generates one typed accessor per message from this file.
#
# “Spoken” means a screen reader reads it and it is not on screen. Names of
# people, agents and models arrive in $name and are never translated.

# --- Who wrote a post (src/space.rs) ---

# The reader, as the author of a post: the byline in the margin beside it, and
# the start of its spoken name. Stands alone.
chat-author-you = You
# The app itself as an author, for the rare post no person or agent wrote.
chat-author-system = System
# The byline of a row that holds an error in place of a post.
chat-author-error = Error
# Named as the author of a quoted passage when nothing says who wrote it: the
# passage came from a different conversation, here called a space.
chat-author-elsewhere = another space
# The name of the backend that runs models on this device, shown under a
# model’s name when the backend’s own name has not loaded.
chat-backend-local = Local
# The time shown beside a reply that is still being written.
chat-time-now = now

# --- The window (src/space_view/mod.rs) ---

# The window title of a conversation with no title yet.
chat-window-untitled = New Space
# On a phone, the spoken name of the open conversation while it has no title;
# the heading above it reads the same (conversation-untitled in the phone
# app).
chat-page-untitled = New conversation
# The spoken name of the window’s main area, which holds the posts.
chat-conversation = Conversation
# Closes a notice at the bottom of the conversation. Spoken; the button shows
# ×.
chat-dismiss = Dismiss
# Asks again for the reply that failed.
chat-retry = Retry
# The spoken name of the Retry button.
chat-retry-label = Re-request a response
# Copies the error’s text.
chat-copy = Copy
# The spoken name of that Copy button.
chat-copy-error-label = Copy the error message
# The spoken name of the notice that a request failed; the reason follows it.
chat-error-name = Request failed
# The spoken name of the notice below.
chat-quote-elsewhere-name = Quote leads elsewhere
# Shown after the reader follows a quote whose conversation they are not part
# of. It must not suggest anything about that conversation beyond its
# existence.
chat-quote-elsewhere = That passage was quoted from a conversation you don't take part in, so there is nowhere to go from here.
# The spoken name of the notice below.
chat-paused-name = Replies paused
# Agents were replying to one another and reached the number of replies in a
# row the conversation allows ($limit). Nothing failed; asking an agent
# continues.
chat-paused = Replies paused — the conversation reached its cascade limit ({ $limit }). Ask to continue.
# Asks one participant, $name, for a reply.
chat-ask = Ask { $name }
# The spoken name of that button in the paused notice.
chat-ask-continue-label = Ask { $name } to continue

# --- Spoken when a reply ends (src/space_view/mod.rs). Never shown on screen ---

# $name finished writing a reply.
chat-announce-replied = { $name } replied.
# $name’s reply stopped before the model was done: it reached the longest a
# reply may be, or its connection was lost.
chat-announce-cut-off = { $name }’s reply was cut off.
# A participant was asked and chose not to write anything.
chat-announce-no-reply = No reply was written.

# --- A post and its buttons (src/space_view/post.rs) ---

# Keeps the edit of a post.
chat-post-save = Save
# The spoken name of that button.
chat-post-save-label = Save edit
# Abandons the edit of a post.
chat-post-cancel = Cancel
# The spoken name of that button.
chat-post-cancel-label = Cancel edit
# Starts editing one of the reader’s own posts.
chat-post-edit = Edit
# The spoken name of that button.
chat-post-edit-label = Edit this post
# Asks the model to answer again, replacing this answer.
chat-post-regenerate = Regenerate
# The spoken name of that button.
chat-post-regenerate-label = Regenerate this response
# The spoken name of an unsent draft shown among the posts. Activating it puts
# the reader back to writing it.
chat-draft-open = Draft — open to edit
# Shown in place of a reply while the model’s engine starts on this device.
chat-loading-model = Loading model…
# Shown under a reply that stopped arriving, and spoken, while the app goes on
# with it by itself. Gone when the reply goes on, or ends.
chat-reconnecting = Connection lost. Reconnecting…
# Shown while a model reasons before answering. Pressing it shows the
# reasoning.
chat-thinking = Thinking…
# Shows a model’s reasoning above its answer.
chat-thinking-show = Show thinking
# Hides it again.
chat-thinking-hide = Hide thinking

# --- The strip between a post and its replies (src/space_view/post.rs) ---

# The spoken name of the row of dots, one per reply to the same post. Each
# reply starts a branch of the conversation.
chat-branches = Branches
# One dot: branch $n of $total. Activating it shows that branch.
chat-branch = Branch { $n } of { $total }
# The same, for a branch where a reply is being written. The dot shows this by
# colour.
chat-branch-replying = Branch { $n } of { $total }, reply in progress
# The same, for a branch that holds the reader’s unsent draft. The dot shows
# this by colour.
chat-branch-draft = Branch { $n } of { $total }, has a draft
# The spoken name of the small menu the + button opens.
chat-band-menu = Reply or ask a participant
# Starts another reply to the post above.
chat-band-reply = Reply
# The spoken name of that button.
chat-band-reply-label = Reply here
# The spoken name of a button that asks $name to reply to the post above.
chat-band-ask-label = Ask { $name } to respond here
# The spoken name of the + button where the reader can reply or ask.
chat-band-add = Reply or ask
# The spoken name of the + button where the reader can only ask.
chat-band-add-ask = Ask

# --- Writing a post (src/space_view/composer.rs) ---

# The spoken name of the area where a post is written.
chat-composer = Message composer
# The spoken name of the handle that changes the area’s height.
chat-composer-resize = Resize composer
# Sends what was written. A verb.
chat-composer-post = Post
# Saves what was written without asking any agent to reply.
chat-composer-post-quiet = Post quietly
# The spoken name of that button.
chat-composer-post-quiet-label = Post quietly — notify no one
# Scrolls to the place in the conversation where the draft will go.
chat-composer-home = See in context

# --- The menu a right-click opens (src/space_view/context_menu.rs) ---

# The spoken name of the menu over text being written.
chat-menu-edit = Edit menu
# The spoken name of the menu over a post.
chat-menu-post = Post menu
# The usual editing command.
chat-menu-cut = Cut
# The usual editing command.
chat-menu-copy = Copy
# The usual editing command.
chat-menu-paste = Paste
# The usual editing command.
chat-menu-select-all = Select All
# Quotes the selected passage in the draft at the end of this branch.
chat-menu-quote = Quote
# Quotes the selected passage in a new reply to the post it is in.
chat-menu-quote-reply = Quote in Reply
# Quotes the selected passage in another conversation, chosen next.
chat-menu-quote-elsewhere = Quote Elsewhere…
# Lists the posts that quote this one. Matches the heading of that list
# (space-highlight-picker-heading).
chat-menu-quoted-by = Quoted By…

# --- The map along the window’s edge (src/space_view/minimap.rs) ---

# The spoken name of the map.
chat-map = Conversation map
# A place on the map where $name is writing a reply. Also the spoken name of
# that reply on the page.
chat-map-responding = { $name }, responding
# A place on the map that holds an unsent draft.
chat-map-draft = Draft
# A place on the map whose post is not loaded.
chat-map-post = Post
# A place on the map: who wrote the post, and how it begins.
chat-map-node = { $name }: { $snippet }
# The same place while finding. $matches is a whole phrase, such as “3 more in
# this branch”.
chat-map-node-matches = { $node }. { $matches }

# --- Quoting into another conversation (src/space_view/references.rs) ---

# The spoken name of the panel that asks which conversation to quote into.
chat-quote-into-name = Quote into another conversation
# The heading above the list of conversations.
chat-quote-into-heading = Quote into
# The spoken name of the sentence below.
chat-quote-into-meaning-name = What quoting there means
# Shown before a passage is copied into the conversation titled $title. Both
# facts must survive translation: who will be able to read it, and that it is
# a copy.
chat-quote-into-meaning = This passage will be visible to everyone in { $title }. Quoting copies it — later edits here won't change it there.
# Copies the passage into the chosen conversation.
chat-quote-into-confirm = Quote there
# The spoken name of that button. $title is the conversation’s title.
chat-quote-into-confirm-label = Quote into { $title }
# Closes the panel without quoting.
chat-quote-into-cancel = Cancel
# The spoken name of the list of conversations.
chat-quote-into-list = Conversations
# The list could not be read.
chat-quote-into-failed = Couldn't load your conversations.
# The list is still being read.
chat-quote-into-loading = Loading…
# This is the reader’s only conversation.
chat-quote-into-empty = No other conversations yet.
# Reads the list again after it failed.
chat-quote-into-retry = Couldn't refresh — retry
# The spoken name of that button.
chat-quote-into-retry-label = Retry
# A conversation with no title and nothing written in it.
chat-space-untitled = Untitled space

# --- The quoted passages listed under a post (src/space_view/references.rs) ---

# One quoted passage, spoken as a single line: its number, who wrote it, and
# the passage.
chat-reference = Reference { $index }: { $name } — { $passage }
# The same for a passage that reports on a conversation an agent delegated.
# $ending says how that conversation ended.
chat-reference-ended = Reference { $index }: { $name } — { $ending } — { $passage }
# In place of the passage, when the post has been edited since and the passage
# can no longer be found in it.
chat-reference-earlier = quoted an earlier version
# In place of the passage, when the whole post was referred to rather than a
# part of it.
chat-reference-whole = referenced
# While editing a post: marks the reference to be left out when the edit is
# saved. Spoken; the button shows ×.
chat-reference-remove = Remove this reference
# Takes that mark off again. Spoken.
chat-reference-keep = Keep this reference
# What that button shows.
chat-reference-undo = undo
# Puts a quoted passage back into the text of a draft.
chat-reference-embed = embed
# The spoken name of that button.
chat-reference-embed-label = Embed this quote in the draft
# Takes a quoted passage out of a draft. Spoken; the button shows ×.
chat-reference-drop = Remove this quote

# --- What an agent did before replying (src/space_view/traces.rs) ---

# The spoken name of the line that summarizes the tools an agent used;
# pressing it lists them.
chat-trace-show = Show what this turn did
# The same line while the list is open.
chat-trace-hide = Hide what this turn did
# That line when the agent left no post of its own. $summary is one of the
# lines below.
chat-trace-by = { $name } — { $summary }
# The agent chose not to reply.
chat-trace-declined = declined to respond
# How many times the agent used a tool. $calls is $count written for the
# reader.
chat-trace-calls =
    { $count ->
        [one] { $calls } tool call
       *[other] { $calls } tool calls
    }
# Both: it used tools, then chose not to reply.
chat-trace-declined-calls =
    { $count ->
        [one] declined to respond · { $calls } tool call
       *[other] declined to respond · { $calls } tool calls
    }
# It used tools and no reply followed, without the agent choosing that.
chat-trace-unanswered-calls =
    { $count ->
        [one] { $calls } tool call · no response
       *[other] { $calls } tool calls · no response
    }
# No reply followed.
chat-trace-unanswered = no response
# Something happened that none of the lines above describes.
chat-trace-activity = activity
# One use of a tool, spoken as a single line: its place in the list, the
# tool’s name, and what went in and came back.
chat-trace-round = Round { $n }: { $name } — { $detail }
# The same where nothing went in and nothing came back.
chat-trace-round-bare = Round { $n }: { $name }
# In place of a tool’s name when the model gave none.
chat-trace-unnamed = (unnamed tool)
# In place of a tool’s name, for the entry where the agent chose not to reply;
# its reason follows.
chat-trace-round-declined = declined
# When it gave no reason.
chat-trace-no-reason = no reason given
# A tool the agent asked for that was never run.
chat-trace-not-run = not run
# The same, after what the tool was asked for ($arguments, as the model wrote
# it).
chat-trace-args-not-run = { $arguments } — not run
