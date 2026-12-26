# The space inspector (src/space_view/inspector.rs and
# inspector_participants.rs): the settings panel beside a conversation. A
# "space" is a conversation with its members; a "participant" is one member, a
# person or an agent.

# The panel's accessible name.
inspector-landmark = Inspector

# ---- The Space section

inspector-space = Space
inspector-space-load-failed = Couldn't load this space's settings.
# The space's title: the field's label, its accessible name, and the
# placeholder while the space has none.
inspector-title = Title
inspector-title-name = Space title
inspector-title-placeholder = Untitled space
# Under the cascade limit.
inspector-cascade-help = How many agent replies in a row before this space pauses.
# Under the router picker whenever the chosen model is a remote one. A cost
# disclosure: every message costs money. Keep it exactly as strong as it is.
inspector-router-cost = Every post in this space is routed through this model, billed per call. Local models route free.

# ---- The Participants section

inspector-participants = Participants
inspector-participants-load-failed = Couldn't load this space's participants.
# What a screen reader hears after a member's name for one who belongs to
# several spaces. $detail is the model and where it runs, or "no model set".
inspector-participant-shared = shared · { $detail }

# The doors to the forms below. The -name forms are the accessible names.
inspector-add = Add participant…
inspector-add-name = Add participant
# The name field while it is empty.
inspector-add-placeholder = Participant name
# The button that adds the new participant.
inspector-add-submit = Add
inspector-invite = Invite an agent…
inspector-invite-name = Invite an agent
inspector-template = Save these participants as a template…
inspector-template-name = Save as template
# The name the template form starts from in a space with no title. The reader
# can change it before saving.
inspector-template-default-title = My template

# A shared participant's editor writes either to the participant everywhere or
# to this space alone. The choice's accessible name, its two options, and the
# sentence that says what the chosen one does.
inspector-scope = Who these changes are for
inspector-scope-everywhere = Everyone
inspector-scope-here = This space only
inspector-scope-everywhere-note = Editing the shared participant — changes apply everywhere it is used.
inspector-scope-here-note = Overriding just this space — the shared participant is unchanged.

# Sharing turns an agent that belongs to this space into one that can join
# others. It cannot be undone, and the note says so before the button does it.
# "Settings → Agents" is a pane of the app's settings window.
inspector-share = Share this agent…
inspector-share-name = Share { $name } across spaces
inspector-share-note = { $name } keeps this space's persona exactly as it is, and can then join other spaces. You'll manage it in Settings → Agents. Sharing can't be undone.
inspector-share-cancel-name = Keep { $name } in this space
inspector-share-confirm = Share

# Inviting an agent: the list to choose from, then what the choice means.
inspector-invite-list = Agents you can invite
inspector-invite-empty = Every agent you could invite already takes part here.
# An agent that belongs to another space. $home is that space's title.
inspector-invite-from = { $name } — from { $home }
# What letting the chosen agent in does: the accessible name, then the
# statement. These describe what the agent will be able to read; keep them
# exactly as strong as they are.
inspector-invite-note = What this grant does
# An agent already shared across spaces.
inspector-invite-shared = { $name } will be able to read this conversation, including everything already in it.
# An agent that belongs to one space, $home, so inviting it also shares it.
inspector-invite-owned-from = { $name } works in one conversation today, so adding it here shares it across spaces. It keeps its persona in { $home } exactly as it is. It will be able to read this conversation, including everything already in it. Sharing can't be undone.
# The same, when the other space has no title.
inspector-invite-owned = { $name } works in one conversation today, so adding it here shares it across spaces. It will be able to read this conversation, including everything already in it. Sharing can't be undone.
# The confirming button, for each of the two cases above.
inspector-invite-confirm-shared = Add as observer
inspector-invite-confirm-owned = Share and add
