# The words the text editor adds to a message (src/editor_words.rs).
#
# English is the source locale: every message must exist here, and the build
# script generates one typed accessor per message from this file.

# The spoken name of a message’s text, inside the message it belongs to.
editor-post-body = Message text
# The spoken name of the same text while the reader is changing it. A command.
editor-post-edit = Edit message
# The spoken name of an unsent message shown among the others. Activating it puts
# the reader back to writing it. $text is what it says so far.
editor-draft-open = Draft — open to edit: { $text }

# What a screen reader says of formatted text that is otherwise only seen.

# Names a block of code in no stated language.
editor-code = Code
# Names a block of code. $language is as its author typed it, such as rust.
editor-code-in = Code, { $language }
# Names a quoted passage. A noun.
editor-quote = Quote
# Names a table. A noun.
editor-table = Table
# Names a picture that came with no description.
editor-image = Image
# Names a footnote and each reference to it.
editor-footnote = Footnote { $number }

# The titles shown above a highlighted passage, by kind, in capitals where the
# language has them. They match the ones GitHub shows for the same markup.
editor-alert-note = NOTE
editor-alert-tip = TIP
editor-alert-important = IMPORTANT
editor-alert-warning = WARNING
editor-alert-caution = CAUTION
