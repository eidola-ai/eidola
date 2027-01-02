# The conversation window (src/space_view/mod.rs).
#
# English is the source locale: every message must exist here, and the build
# script generates one typed accessor per message from this file. A message
# missing from another locale falls back to English at runtime; a message that
# exists only in another locale is a build error.

# Shown in the conversation's recovery notice when a send is refused because
# the conversation has been archived — by the reader, or by retiring an agent
# that owned it. Archiving does not hide or delete anything: the transcript is
# still there to read, and what has ended is new work. Deliberately says
# "replies" rather than the internal word "turns".
space-error-archived = This conversation is archived, so it can’t take new replies.
# Shown in the conversation's recovery notice when the reader tries to act on
# work already in a conversation their agents opened between themselves —
# editing, regenerating or retrying. Reading one is unconditional oversight;
# acting on somebody else's work in one is membership, because the roster the
# models are shown has to stay truthful and a turn driven there spends the
# reader's credits. Posting is deliberately not in that set: it is what joins
# the reader, so this names it as the way through rather than as a step the
# app cannot take.
space-error-not-joined = Your agents opened this conversation between themselves. You can read all of it; to change or re-ask something here, take part first by posting.

# The quoted-reference footnote rail (src/space_view/references.rs). When a
# reference is a delegated conversation's report, the edge records how that
# conversation stopped — a value, not a sentence, so it is said here in the
# reader's language rather than stored in one. All four sit in the rail's quiet
# register: they finish the clause "this conversation …".
space-footnote-delegation-concluded = ran to a stop
# The same ending, resting on an answer that stopped at its length limit: the
# room ran out of things to say, but not on a finished thought.
space-footnote-delegation-concluded-truncated = ran to a stop, on an answer cut off at its length limit
space-footnote-delegation-paused = reached its reply limit ({ $depth } of { $limit })
# The same pause, resting on an answer that stopped at its length limit —
# resuming would continue from a mid-thought answer, so the row says both.
space-footnote-delegation-paused-truncated = reached its reply limit ({ $depth } of { $limit }), on an answer cut off at its length limit
space-footnote-delegation-budget = used all { $limit } of its turns
# The same spent budget, resting on an answer cut off at its length limit.
space-footnote-delegation-budget-truncated = used all { $limit } of its turns, on an answer cut off at its length limit
# Why a delegated conversation stopped short, by kind. The reason is a bounded
# category — never an upstream's own words — so this select covers all of them.
space-footnote-delegation-failed = stopped: { $reason ->
        [upstream] the model could not be reached
        [funding] the turn could not be paid for
        [configuration] something in its setup
       *[other] a turn could not be finished
    }

# Shown in place of an answer while it is being regenerated, from the frame the
# press was accepted in. A reasoning model can spend minutes before the first
# word of the new answer arrives, so this is often the only thing on screen for
# a long while — it says the request is out, not that anything is nearly done.
space-regenerating = Regenerating…
# Shown in the conversation's recovery notice when the model this turn would
# have used is no longer in its backend's catalog — a row retired there, while
# whoever answers here still names it. Two things carry the sentence, and both
# are load-bearing: **the model is named**, because "a model" is not something
# a reader can go and change, and **nothing answered in its place**, because
# quietly using a different model is the one outcome worse than the failure and
# the reader has to know it did not happen. Retry stays offered — picking a
# different model is what makes the next press work.
# TRANSLATORS: $model is the selection exactly as it was saved, an id rather
# than a display name. Leave it verbatim; it is what the reader looks for.
space-error-model-unavailable = { $model } is no longer offered by its backend, and nothing will answer in its place. Nothing was sent and nothing was charged — pick a different model, then try again.

# Shown in the conversation's recovery notice when the model this turn would
# have used is still offered by its backend, but nothing is serving it at the
# moment (an Eidola model whose engines are all down or restarting). The turn
# was refused before anything was sent or charged, and no other model answered.
# Unlike a model that is no longer offered, this passes: trying again later can
# work, and so can picking a different model.
# TRANSLATORS: $model is the selection exactly as it was saved, an id rather
# than a display name. Leave it verbatim.
space-error-model-not-serving = { $model } is unavailable right now: nothing is serving it, and nothing will answer in its place. Nothing was sent and nothing was charged — try again in a little while, or pick a different model.

# Shown in the conversation's recovery notice when a request's worst-case cost
# is more than this app pays for one request, so that request was refused
# before it was sent or charged. It is not a balance problem — adding credit
# need not lift it — so the copy must not point at buying more; a shorter
# conversation or a different model is what lets the next press through.
# TRANSLATORS: the promise is about the one refused request. An earlier step
# of the same reply (a tool call, an attempt the server refused) may have been
# sent and charged, so do not say that nothing at all was sent or charged.
space-error-hold-exceeds-denomination = This reply could cost more than a single request is allowed to hold, so the request was not sent and nothing was charged for it. Adding credit may not change that — try a shorter conversation or a different model.
# Shown in the conversation's recovery notice when the model this turn would
# have used runs on this computer but is not one of the models added there
# (never added, or forgotten since). Says that nothing was sent, and the ways
# on: add or download a model, or choose another one. Retry stays offered.
# TRANSLATORS: $model is the model's id (e.g. "llama3:latest@local"). Leave it
# verbatim. "Settings ▸ Backends" are the names those have in menus.ftl;
# "Local" is the backend's own name and stays.
space-error-local-model-not-added = { $model } runs on this computer but isn't one of the models added there, so nothing was sent. Add or download a model in Settings ▸ Backends ▸ Local, or pick a different one, then try again.
# Shown when an added on-device model's file is no longer where it was added
# from (deleted, moved, or its Ollama tag removed). Not a change: nothing was
# sent, and the file coming back is what lifts it.
# TRANSLATORS: $model is the model's id and $path the file it was added with.
# Leave both verbatim.
space-error-local-model-missing = { $model }'s file isn't there any more ({ $path }), so nothing was sent. Put it back, or forget the model in Settings ▸ Backends ▸ Local and pick a different one.
# Shown when an added on-device model's file now holds different bytes than
# the ones accepted when it was added (rewritten, or an Ollama tag or Hugging
# Face ref that moved). Nothing loads it until the new file is accepted.
# TRANSLATORS: $model is the model's id. Leave it verbatim.
space-error-local-model-changed = { $model }'s file has changed since it was added, so nothing was sent. If you meant to change it, accept the new file in Settings ▸ Backends ▸ Local; otherwise put the old one back.
# A quiet marker beneath a response a regeneration was asked for while one was
# already running against it somewhere this window cannot see. Not a failure:
# the first one is still going, and its result will arrive here.
space-regenerating-elsewhere = This response is already being regenerated.
# A quiet marker beneath an answer that stopped because it reached its length
# allowance rather than because the model was finished — reasoning that never
# reached an answer included. Where the answer can be continued the marker
# carries Continue beside it, so it states the fact and the way on is the verb.
space-answer-cut-off = This answer stopped at its length limit.
# The verb beside that marker: asks the same model to pick up exactly where the
# answer stopped, mid-sentence or mid-thought, as a new version of the same
# answer. Short, because it sits on the marker's line.
space-continue-answer = Continue
# What a screen reader announces for that verb — the action in full.
space-continue-answer-label = Continue this answer from where it stopped
# Shown above an answer while it is being continued, from the frame the press
# was accepted in, until the continued text starts arriving.
space-continuing = Continuing…
# The source-highlight picker (src/space_view/references.rs): the popover that
# opens when a clicked passage was quoted by more than one post, listing each
# so the reader chooses the target rather than the app guessing.
space-highlight-picker-group = Posts quoting this passage
# The same list opened from the post's own menu, when what is quoted is several
# passages of the post.
space-highlight-picker-group-post = Posts quoting passages in this post
space-highlight-picker-heading = Quoted by
# A referrer this window holds: the byline the page already shows for that post,
# plus the opening of what it says.
space-highlight-picker-here = { $byline }: { $snippet }
# A referrer from a conversation this window never loaded. The author alone does
# not identify a post — one participant can quote the same passage from two
# conversations — so the row names the conversation the click would open. The
# untitled variants are for a conversation nobody has named, where its existence
# elsewhere is the only true thing left to say.
space-highlight-picker-elsewhere = { $byline }, in { $space }
space-highlight-picker-elsewhere-untitled = { $byline }, in another space
space-highlight-picker-unnamed = A post in { $space }
space-highlight-picker-unnamed-untitled = A post in another space
# Two rows that composed to the same sentence — one author quoting the same
# passage from two conversations that share a title, or from two nobody named.
# A counter, not context: it claims only that these are different rows and this
# is the first of them, in the order the backlinks were written.
# TRANSLATORS: $n is load-bearing, not decoration. It is what makes two
# otherwise identical rows tell apart, and the picker searches upward for a
# number no other row has taken — so a wording that drops it leaves rows the
# reader cannot choose between.
space-highlight-picker-nth = { $label } ({ $n })
# The same number, painted on its own beside the row rather than inside the
# sentence — the row's text truncates at 280px and a discriminator that
# truncates discriminates nothing. Keep it in step with
# `space-highlight-picker-nth`, whose tail it is.
space-highlight-picker-ordinal = ({ $n })

# Shown in the conversation's recovery notice when this app refused the
# server's current payment key (the issuer key credits are converted under)
# because its windows do not follow the public key schedule every client can
# compute for itself. Nothing was charged; credits already held still work.
# "Payment key" is deliberately plain: the reader needs to know the app
# protected them, not the protocol's vocabulary.
space-error-issuer-key-off-calendar = Eidola’s server offered a payment key that doesn’t follow the public key schedule, so this app didn’t use it. Nothing was sent and nothing was charged, and the credits you already hold still work.
# The same notice when the server offered a different payment key for a period
# of the public key schedule from the one this app already saw for it. An
# honest server has one per period, and a second one is what a server singling
# a reader out would show, so the app refuses new credits for as long as the
# server lists it. Retrying now will not help, which is what the last sentence
# is for.
space-error-issuer-key-second-for-epoch = Eidola’s server offered a different payment key from the one this app already has for the same period. An honest server uses one key per period, so this app won’t take new credits until the server’s keys match again. Nothing was sent and nothing was charged, and the credits you already hold still work.
# The same notice when the server offered one payment key for two different
# periods. An honest server has a distinct key for each, and a key reused
# across periods would let the server swap another key in unnoticed later, so
# the app refuses it.
space-error-issuer-key-reused = Eidola’s server offered the same payment key for two different periods, which an honest server never does, so this app didn’t use it. Nothing was sent and nothing was charged, and the credits you already hold still work.

# Shown when Eidola's engine no longer held what this conversation's earlier
# replies left in it, and the credits this app already holds cannot pay to
# send the request again in full. The app deliberately converts no account
# credit for that resend (someone able to empty the engine's cache could
# otherwise choose when it converts), so it stops and says so. The refused
# request cost only its small request fee; trying again is an ordinary send,
# which converts credit as any other does.
space-error-uncached-retry-unfunded = Eidola’s engine no longer had this conversation’s earlier context ready, and the credits this app holds can’t cover sending it again in full. Nothing more was converted from your account. Try again to send it as a new request.

# Shown in the conversation's recovery notice when the account has not
# accepted the current version of the Terms of Service or Privacy Policy, so no
# more credits can be converted until it does. Credits already held still pay;
# this request needed a conversion. The way on is the Account pane.
# TRANSLATORS: "Settings ▸ Account" are the names those have in menus.ftl.
space-error-terms-required = The { -fixed-terms-of-service } or { -fixed-privacy-policy } changed, and no more credits can be converted until you accept the current version, so this request was not sent. Review and accept it in Settings ▸ Account.
