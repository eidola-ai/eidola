# Settings ▸ Space Templates (crates/eidola-gui/src/templates_settings.rs): who
# is in a new space, and how it starts out. The same words name a template in
# the space inspector's "save as a template" form.

# The pane's heading and accessible name, and the lead under it. "New Space"
# and "the Space menu" are menu commands.
templates-title = Space Templates
templates-lead = Templates decide who is in a new space. New Space uses the default; the Space menu lists the rest.
templates-load-failed = Couldn't load your space templates.
# The link that starts a new template, and its accessible name.
templates-new = New template…
templates-new-name = New template

# The line under a template's name: its cascade limit ($limit, a number), the
# router model when it has one ($router, a name and where it runs), and the
# names of its members ($names, a comma-separated list, or templates-no-agents).
templates-summary = cascade { $limit } · { $names }
templates-summary-router = cascade { $limit } · router { $router } · { $names }
templates-no-agents = no agents
# The template a new space uses: the tag beside its name, and its accessible
# name.
templates-default-tag = default
templates-default-name = { $name } — the default template
templates-set-default = Set as default
templates-set-default-name = Set { $name } as the default template

# The editor. Its accessible name for a template being edited; a new one is
# named by templates-new-name.
templates-editor-name = Edit { $name }
templates-name = Template name
templates-save = Save template
templates-cascade-help = How many agent replies in a row before a space pauses.
# Under the router picker whenever the chosen model is a remote one. A cost
# disclosure: every message costs money. Keep it exactly as strong as it is.
templates-router-cost = Every post in spaces from this template is routed through this model, billed per call. Local models route free.
templates-participants = Participants
templates-add-participant = Add participant…
templates-add-participant-name = Add participant
# One member's group of fields, and its Remove button, while its name is empty.
# $number counts from 1.
templates-participant-number = Participant { $number }
templates-remove-participant-number = Remove participant { $number }

# A member shared with other spaces, listed but not editable here. Its
# accessible name, then the line under it: when it answers ($policy as in
# agents-summary), after the model it answers with when it has one ($model).
templates-shared-name = { $name } — shared participant
templates-shared-responds = { $policy ->
    [human] Responds to people
    [all] Responds to everything
   *[explicit] Responds when asked
}
templates-shared-model = { $policy ->
    [human] { $model } · responds to people
    [all] { $model } · responds to everything
   *[explicit] { $model } · responds when asked
}
