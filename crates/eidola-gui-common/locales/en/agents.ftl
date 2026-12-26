# Settings ▸ Agents (crates/eidola-gui/src/agents_settings.rs): the agents
# shared across spaces. An agent becomes shared from a space it works in.

# The pane's heading and accessible name, and the lead under it.
agents-title = Agents
agents-lead = Agents you have shared are one colleague across every space they join. What you set here they carry everywhere; a space can still override it for itself.
agents-load-failed = Couldn't load your shared agents.
# The list's accessible name.
agents-list = Shared agents
# Nothing is shared yet. The quoted words are the button in a space's inspector
# (the message inspector-share): spell them the same way.
agents-empty = No shared agents yet. Open a space's inspector and choose “Share this agent…” to give one a life beyond that conversation.

# The line under an agent's name: the model it answers with and where that
# runs ($model), then when it answers ($policy: explicit = only when a message
# addresses it, human = every message a person writes, all = every message).
agents-summary = { $policy ->
    [human] { $model } · responds to people
    [all] { $model } · responds to everything
   *[explicit] { $model } · responds when asked
}
# The same line for an agent with no model.
agents-summary-no-model = { $policy ->
    [human] no model set · responds to people
    [all] no model set · responds to everything
   *[explicit] no model set · responds when asked
}

# The row's actions. A notebook is an agent's own private space, where it keeps
# what it remembers. The -name forms are the accessible names.
agents-notebook = Notebook
agents-notebook-name = Open { $name }'s notebook
agents-close = Close
agents-close-name = Close { $name }
agents-save-name = Save { $name }

# The editor. A charter is the standing instruction an agent works under.
agents-editor-name = Settings for { $name }
agents-editor-lead = These are the agent's own settings — every space it is in follows them, except where that space set its own.
agents-charter = Charter

# Retiring an agent is permanent: it leaves the list and its notebook is
# archived. "Retire" is for good, unlike "Remove" from one space.
agents-retire = Retire
agents-retire-name = Retire { $name }
agents-retire-note = Retiring takes this agent out of the library and archives its notebook. What it has written stays where it is, and this can't be undone.
agents-retire-cancel = Keep
agents-retire-cancel-name = Keep { $name }

# The accessible name of the × beside a message about an agent's refused change.
agents-dismiss-name = Dismiss the message about { $name }
