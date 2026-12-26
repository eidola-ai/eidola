# What went wrong, for every failure the app core can report
# (src/error_copy.rs in the shared GUI crate, used by the desktop and mobile
# apps). A failure that already has a sentence in another file (a transport's
# in network.ftl, a conversation's in space.ftl, a proxy setting's in
# proxy.ftl) is not repeated here.
#
# English is the source locale: every message must exist here.

# A sentence followed by the raw detail behind it.
# TRANSLATORS: $message is one of the sentences below, already translated.
# $reason is what a server, the system or a library reported, quoted as it
# came and usually in English; keep it inside quotation marks.
error-with-detail = { $message } Details: “{ $reason }”
# The accessible name of an error standing under the thing it is about, since a
# screen reader meets the alert without the row above it. $subject is that
# thing's name (an agent's, a participant's); $message the error's sentence.
error-about = { $subject }: { $message }

# Nothing was found under the name asked for, or a value nobody set is needed.
error-not-configured = Something this needs is missing or isn't set up.
error-driven-conversation = This conversation takes its own turns, so a message that also asks for a reply isn't accepted here.
error-wrong-post-kind = That can't be done to this post.
error-network = A network request failed.
# TRANSLATORS: the three attestation messages are security statements: say
# exactly this much. "Attestation" is the check that a server or a release is
# what it claims to be. `trusted_measurements` is a setting's name; leave it.
error-attestation = Attestation failed.
error-attestation-untrusted = Attestation failed: the server's enclave measurement is not in your trusted_measurements list. The running server version is not trusted by this client.
error-attestation-certificate = Attestation failed: the TLS certificate does not match the attested enclave.
error-no-transport = This build of Eidola has no way to reach the network.
# TRANSLATORS: $code is the HTTP status the server answered with, such as 503.
error-server = The server answered with an error (HTTP { $code }).
# A credential is what the wallet holds credits in.
error-credential = Something went wrong with a credential in the wallet.
error-no-account = No account yet — create one to start a conversation.
error-insufficient-balance = Not enough credits to send. Add credits to continue.
error-provisioning-timeout = Credits for this weren't ready in time, because an earlier request or conversion hasn't finished. Try again in a few minutes.
error-not-a-participant = That post belongs to a conversation this participant isn't part of.
error-database = The local database reported an error.
error-database-in-use = Another copy of Eidola has the local database open, so this one can't use it.
# A setting, a configuration file, or a value typed into a form.
error-config = There's a problem with a setting or a value.
# TRANSLATORS: $name is the account's id.
error-account-not-saved = The account { $name } was created, but this profile couldn't save it.
error-backend-held = { $backend } still holds an account or credits, so it wasn't removed.
error-backend-restorable = A removed backend named { $backend } still holds an account or credits. Restore it, or add this one under another name.
error-model-notice-stale = That notice about the model no longer applies, so nothing was changed.
error-internal = Something went wrong inside Eidola.
error-local-model = Something went wrong with an on-device model.
error-update = Something went wrong with the update.
# Why a check for updates failed, under "Couldn't check for updates". What the
# system said may follow in quotation marks (error-with-detail). $seconds is a
# count, $code an HTTP status such as 503.
error-update-check-unreachable = The request for the latest release failed.
error-update-check-silent =
    The server sent nothing for { $seconds ->
        [one] 1 second
       *[other] { $seconds } seconds
    }.
error-update-check-status = The server answered HTTP { $code }.
error-update-check-unreadable = The server's answer couldn't be read as a release.
error-update-check-tor-setup = Tor couldn't be set up on this computer.
error-update-check-no-proxies = The SOCKS pool has no proxies. Add one in Settings ▸ Network.
error-update-check-setup = Eidola couldn't get ready to check.
# A tool is something the model may ask the app to run while it answers.
error-tool-loop = The model's tool requests couldn't be completed, so there is no final answer.

# A request from another tool to the local proxy, refused before it was sent.
# $kind is selected on, never shown.
error-request-refused = { $kind ->
    [invalid] The request holds a value that isn't valid, so it wasn't sent.
    [too-large] The request is too large, so it wasn't sent.
   *[unsupported] The request asks for something that isn't supported, so it wasn't sent.
}

# An agent asked to open a conversation of its own and was refused. $kind is
# selected on, never shown. TRANSLATORS: $name is an agent's name or a
# capability's; $count what was asked for or is open now, $limit the most
# allowed, both figures.
error-delegation = { $kind ->
    [empty-brief] A delegated conversation needs a description of the work.
    [unknown-parent] The conversation to delegate from doesn't exist.
    [parent-archived] This conversation is archived, so no work can be delegated from it.
    [spawner] { $name } isn't a shared agent taking part in this conversation, so it can't open one of its own.
    [too-deep] Delegation can't go that deep: level { $count }, with a limit of { $limit }.
    [too-many-open] This agent has too many delegated conversations open: { $count }, with a limit of { $limit }.
    [too-many-agents] That is too many participants for one delegated conversation: { $count }, with a limit of { $limit }.
    [no-model] { $name } has no model of its own, so it would never answer in a delegated conversation.
    [capability] This conversation doesn't have { $name }, so it can't be passed on to a delegated one.
    [not-eligible] { $name } isn't a shared agent that can be invited into another conversation.
    [has-left] { $name } is no longer taking part in this conversation, so it can't be invited into one opened from it.
    [anchor] The post to delegate from isn't one this conversation shows, so there would be nowhere to report back to.
    [nothing-to-report-to] There is nothing in this conversation to reply to, so delegated work could never be reported back.
   *[other] The delegated conversation wasn't opened.
}

# A refused change to the Library. $message is why: one of the sentences above.
error-space-create = Couldn't create the space. { $message }
error-space-rename = Couldn't rename this space. { $message }
error-space-archive = Couldn't archive this space. { $message }
error-space-already-archived = Couldn't archive this space — it is no longer in your library.

# A conversation opened again while it was being thrown away for never having
# been used. Not a failure: nothing was in it.
error-space-discarded = This conversation was empty and untouched, so it was discarded when its last window closed.

# The Record holds no entry under an id that was opened. $hash is an
# attestation document's hash, $name a request's id.
error-record-no-attestation = The Record has no attestation { $hash }.
error-record-no-request = The Record has no request { $name }.
