# The shared participant field helpers (src/participants.rs) — the model and
# router pickers every surface that edits participants renders through.
#
# English is the source locale: every message must exist here, and the build
# script generates one typed accessor per message from this file. A message
# missing from another locale falls back to English at runtime; a message that
# exists only in another locale is a build error.

# The model picker's accessible name — what the control *is*, as distinct from
# which model it holds (that rides the picker's value).
participants-model-label = Model
# The picker's resting text with nothing selected. An invitation, not a state:
# an unset model is an ordinary starting point for a new participant.
participants-model-unset = Choose a model…
# The dropdown list's accessible name.
participants-model-list = Models
# The dropdown with no selectable model behind it — every backend disabled, or
# nothing installed yet. A fact about this machine, not a failure.
participants-model-list-empty = No models available.

# The router picker's accessible name. A router is the model a space asks which
# participant should answer next, so it is named apart from the chat model.
participants-router-label = Router model
participants-router-list = Router models
# The router picker's first option and its resting label. **Off is the default
# and an ordinary choice**, never a degraded one — a space with no router simply
# notifies by its participants' own policies. Keep the register neutral: a word
# that reads as "disabled" or "broken" would misdescribe the common case.
participants-router-off = Off

# Notices about an Eidola model choice, under the participant's name. A tag is
# a name for a set of model weights; a release can move a tag onto newer
# weights. Plain statements of fact, never alarms: the conversation still works.
#
# A followed tag now names newer weights than this participant's last answer
# came from.
participants-model-updated = Model updated: { $tag } now names newer weights.
# The same notice for a model on this computer: the file it answers from is not
# the one its last answer came from (a new file was accepted, or an Ollama tag
# or Hugging Face ref moved and was accepted). $tag is the model's name there.
participants-model-updated-local = Model updated: { $tag } is a different file from the one this agent last answered with.
# A participant pinned to specific weights whose tag has moved on.
participants-model-newer = Newer weights are available as { $tag }. This agent stays on the ones it is pinned to.
# The weights are deprecated and will stop being served after the date.
participants-model-retiring = These weights retire after { $date }.
# The announced retirement date has passed; they may stop answering at any time.
participants-model-retiring-past = These weights were due to retire on { $date }. Choose another model.
# The weights are retired: requests naming them are refused.
participants-model-retired = These weights are retired. Choose another model.
# The model's identity in the editor: its weights hash (shortened) and where
# the weights come from (`owner/name@revision`).
participants-model-weights = Weights { $hash } from { $source }
# Where to learn how to check the weights independently.
participants-model-verify = Check these weights yourself: { $url }
# A model choice pinned to exact weights, in the picker and on the row: the
# tag the weights were chosen under, and the start of their hash.
participants-model-pinned = { $model }, pinned to { $hash }
# The one-click answer to "newer weights are available": re-pin this agent, in
# this conversation, to the weights its tag names now.
participants-model-switch-newer = Switch to the newer weights
# Dismiss a "model updated" notice. It comes back if the tag moves again.
participants-model-dismiss-update = Dismiss
# The accessible names of the two notice actions, naming the participant they
# act on: the same verb repeats on every row with the notice.
participants-model-switch-newer-for = Switch { $name } to the newer weights
participants-model-dismiss-update-for = Dismiss the model update for { $name }

# A model in a picker whose backend said nothing was serving it when its
# list was last read (at launch, or when the backend's address changed). It
# can still be chosen: the label only warns, and a turn reads the list again
# and is refused before anything is sent if the model is still unavailable.
# $model is the option's own label, an id or a pinned model.
participants-model-unavailable = { $model } (unavailable at last check)

# A participant's reasoning setting: how much its model thinks before it
# answers. Offered only for a model whose levels this build knows. The field's
# accessible name, then its choices. **Default** leaves the model at its own
# setting and is an ordinary choice. **Off** and **On** are for a model that
# either thinks or does not; the rest are its named levels, lowest first.
participants-reasoning-label = Reasoning
participants-reasoning-default = Default
participants-reasoning-off = Off
participants-reasoning-on = On
participants-reasoning-low = Low
participants-reasoning-medium = Medium
participants-reasoning-high = High
participants-reasoning-extra-high = Extra high

# An agent's sampler seed, in its editor. A seed fixes the random choices a
# model makes while it writes, so the same conversation asked of the same
# model gets the same answer. The field's accessible name and label.
participants-seed-label = Seed
# The empty field's placeholder: with no seed, each answer is drawn afresh.
participants-seed-placeholder = Random
# Beneath the field: what a seed does, including the consequence a reader will
# notice first (regenerating repeats the answer).
participants-seed-help = With a seed, this agent gives the same answer to the same conversation on the same model, so regenerating repeats it. Leave it empty for a new answer each time.
# Save was pressed over a value that is not a seed. $max is the largest seed,
# a plain number with no grouping.
participants-seed-invalid = A seed is a whole number from 0 to { $max }.
# A participant shared across spaces has one seed for all of them: this space
# cannot override it.
participants-seed-shared = Every space this agent is in shares its seed: change it by editing the shared participant.

# ---- Words every participant editor shares: the space inspector, Settings ▸
# Agents and Settings ▸ Space Templates.

# The heading over the models an Eidola gateway offers, in the model picker:
# the models are reached through it. $gateway is the gateway's own name.
participants-model-via = Via { $gateway }
# The name of the backend that runs models on this computer, used until the
# list of backends has loaded.
participants-backend-local = Local
# What the router picker's model does, under the picker. A "post" is one
# message in the space; "waking" a participant means giving it the chance to
# answer. The notify setting is the "Responds" row of a participant.
participants-router-help = A small model that decides which participants a post is worth waking. When off, notifications simply follow each participant's notify setting.

# When a participant answers. The field's label, then its three choices, which
# stand alone on small buttons after it ("Responds: to people"):
# - explicit: only when a message addresses it
# - human: to every message a person writes
# - all: to every message, other agents' included
participants-responds = Responds
participants-notify-explicit = when asked
participants-notify-human = to people
participants-notify-all = to everything

# The editor's text fields. The system prompt is the standing instruction a
# model reads before the conversation; the placeholder shows while it is empty.
participants-name = Name
participants-prompt = System prompt
participants-prompt-placeholder = A short instruction for how this participant behaves.
# Save was pressed with the name left empty.
participants-name-required = Enter a name.
# A text field's accessible name while its value is refused: the field's label,
# then the sentence shown beneath it saying what is wrong.
participants-field-refused = { $label }: { $problem }

# The cascade limit: how many agent replies may follow one another before the
# space pauses and waits for a person. A number with − and + buttons; the two
# "at" sentences are spoken when a button can go no further.
participants-cascade = Cascade limit
participants-cascade-decrease = Decrease cascade limit
participants-cascade-increase = Increase cascade limit
participants-cascade-lowest = This is the lowest limit.
participants-cascade-highest = This is the highest limit.

# A small tag beside a participant that belongs to several spaces at once.
participants-shared-tag = shared
# In place of a model's name, for an agent that has none.
participants-no-model = no model set

# Repeated actions. The -name forms are what a screen reader hears, so that a
# button repeated on every row says which row it acts on.
participants-cancel = Cancel
participants-save = Save
participants-remove = Remove
participants-remove-name = Remove { $name }
participants-edit = Edit
participants-edit-name = Edit { $name }
participants-dismiss = Dismiss
participants-not-now = Not now
participants-loading = Loading…
participants-retry = Retry
# A link under a list that is still shown but could not be read again.
participants-refresh-failed = Couldn't refresh — retry
