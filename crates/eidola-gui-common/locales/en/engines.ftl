# Settings ▸ Backends — a direct engine: your own Eidola inference node,
# reached straight from this app with its token (src/backends_settings/
# engine.rs), and the words every other surface uses for it.
#
# TRANSLATORS: "SEV-SNP", "TDX", "JSON" and "ASCII" are names; leave them as
# they are. For "Settings ▸ Backends", use the words menus.ftl has. $error is
# always the engine's or the system's own words, so it stays in quotation marks.

## The kind, the add flow and the list row

engines-kind = Eidola engine
# The one line the add flow shows under the kind when this one is chosen.
engines-add-lead = Your own Eidola inference node, reached directly: no gateway, no account, nothing billed.
engines-add-url-hint = Required: the address your node serves at.
engines-add-token = Token
engines-add-token-hint = The token your node was started with. You can leave it for now and set it in the engine's own settings. It is never shown again.
engines-add-note = Everything else (the measurements it is checked against, the hardware certificates) follows this version of the app until you change it in the engine's own settings.
engines-token-refused-shape = That isn't a token an Eidola node is started with: one is 16 to 1024 visible ASCII characters. Nothing was saved.
# Said on an engine's row when it has no token.
engines-attention-no-token = No token set
# How the Network and Proxy panes name an engine beside the gateways and
# servers. TRANSLATORS: $name is the engine's own name.
engines-named = { $name } (your engine)

## The detail

# TRANSLATORS: $backend is the name it was added under; leave it and
# "<model>@" as is.
engines-subtitle = Your own Eidola inference node, reached directly: no gateway, no account, nothing billed. Its model addresses as <model>@{ $backend }.
engines-disabled = This engine is off: nothing is sent to it.
engines-loading = Loading this engine's settings…
engines-url = Address
engines-url-status = Your node's address. Every connection checks its attestation first.
engines-url-change-name = Change the engine's address

engines-token = Token
engines-token-set = Set. It is never shown, and removing the engine forgets it.
engines-token-unset = Not set: nothing is sent to the engine until it is.
engines-token-set-verb = Set…
engines-token-replace = Replace…
engines-token-set-name = Set the engine's token
engines-token-replace-name = Replace the engine's token
engines-token-clear = Clear
engines-token-clear-name = Forget the engine's token
engines-token-field = The engine's token
engines-token-save-name = Save the token
engines-token-cancel-name = Cancel setting the token

engines-model = Model
engines-model-unchecked = Not checked yet. Check asks the engine which model it serves; nothing is asked until you do.
engines-model-checking = Asking the engine…
# What the engine was found serving. TRANSLATORS: $name is the model's name
# and tag ("Qwen3.5-2B (qwen3.5-2b)"), $hash its shortened weights hash.
engines-model-found = { $name } · weights { $hash }
engines-model-check = Check
engines-model-check-again = Check again
engines-model-try-again = Try again
engines-model-check-name = Ask { $backend } which model it serves

# Why a check found no model it can use, said in the engine's own detail.
# $refusal is a token selected on, never shown; $hash a shortened weights hash
# and $error the engine's or the system's own words, both left as they are.
engines-refused = { $refusal ->
        [disabled] The engine is off, so nothing was asked. Turn it on, then check again.
        [no-token] No token is set, so nothing was asked. Set the token, then check again.
        [info-unreadable] The engine didn't say which model it serves.
        [unknown-weights] The engine serves weights ({ $hash }) this version of the app doesn't know, so nothing will be sent to it.
        [unverified] The engine doesn't serve its model the way a verified deployment does, so nothing will be sent to it.
        [unbound-pin] The engine's attestation matched measurements that aren't the ones for the weights it serves ({ $hash }), so nothing will be sent to it.
        [wrong-token] The engine didn't accept the token. Replace it, then check again.
        [weights-mismatch] The engine serves other weights than the ones it described. If checking again gives the same answer, the node is misconfigured.
        [no-model] The engine doesn't serve the model it described.
        [overloaded] The engine is busy with other requests.
        [failed] The engine's answer failed partway (“{ $error }”).
        [unresponsive] The engine stopped answering in time.
        [unreachable] Couldn't reach the engine: “{ $error }”
        [attestation] The engine's attestation didn't match the measurements it is checked against, so nothing was sent: “{ $error }”
       *[other] “{ $error }”
    }

engines-pins = Trusted measurements
# $count is a number.
engines-pins-build = { $count ->
        [one] 1 measurement, built into this version of the app.
       *[other] { $count } measurements, built into this version of the app.
    }
engines-pins-override = { $count ->
        [one] 1 measurement of your own, replacing this build's.
       *[other] { $count } measurements of your own, replacing this build's.
    }
# What weights a measurement is bound to. TRANSLATORS: $name is a model's
# name ("Qwen3.5-2B"), $hash its shortened weights hash.
engines-pin-for = for { $name } ({ $hash })
engines-pin-any = for any model this build knows
# $gpus is a number.
engines-pin-gpus = { $gpus ->
        [0] no GPU
        [one] 1 GPU
       *[other] { $gpus } GPUs
    }
# Beside a measurement of this build's when measurements of your own replaced
# it.
engines-pin-not-trusted = this build's — not trusted
# TRANSLATORS: $summary is a shortened measurement (hex). Leave it as is.
engines-pin-copy-name = Copy the whole pin of { $summary }
engines-pin-untrust-name = Untrust measurement { $summary }
engines-pin-trust-name = Trust this build's measurement { $summary }
engines-pins-revert = Revert to this build's
engines-pins-revert-name = Put the engine back on this build's measurements
engines-pins-trust-new = Trust a measurement…
engines-pins-trust-new-name = Trust a measurement of your own for this engine
engines-pins-add-name = A measurement to trust, as its whole pin
engines-pins-add-hint = Paste the whole pin as JSON: its launch identity, the machine policy and the GPUs it attests. The model it serves must still be one this version of the app knows.
engines-pins-add-submit-name = Trust this measurement
engines-pins-add-cancel-name = Cancel trusting a measurement
# TRANSLATORS: $error is the parser's own words; leave it as is.
engines-pins-refused = That pin was refused: “{ $error }”
# The band's accessible name: what is overridden, and what that means.
engines-warning-name = { $summary } This engine is no longer checked against the measurements built into this version of the app.
engines-warning-body = This engine is no longer checked against the measurements built into this version of the app: you vouch for the deployment, and any model this build knows is accepted from it. Revert unless you know exactly why these are set.

## A conversation's notice when an engine could not answer

# Shown in a conversation when a direct engine refused the turn, or the app
# refused what it answered. Nothing was answered either way. $refusal is a
# token selected on, never shown; $backend the engine's name, $hash a
# shortened weights hash and $error the engine's own words, all left as they
# are.
space-error-engine = { $refusal ->
        [disabled] { $backend } is off, so nothing was sent to it. Turn it on in Settings ▸ Backends ▸ { $backend }.
        [no-token] { $backend } has no token set, so nothing was sent. Set it in Settings ▸ Backends ▸ { $backend }.
        [info-unreadable] { $backend } didn't say which model it serves, so nothing was sent. Check it in Settings ▸ Backends ▸ { $backend }.
        [unknown-weights] { $backend } serves weights ({ $hash }) this version of the app doesn't know, so nothing was sent.
        [unverified] { $backend } doesn't serve its model the way a verified deployment does, so nothing was sent.
        [unbound-pin] { $backend }'s attestation matched measurements that aren't the ones for the weights it serves ({ $hash }), so nothing was sent.
        [wrong-token] { $backend } didn't accept its token, so nothing was answered. Replace it in Settings ▸ Backends ▸ { $backend }.
        [weights-mismatch] { $backend } serves other weights than the ones it described, so nothing was answered. Check it again in Settings ▸ Backends ▸ { $backend }.
        [no-model] { $backend } doesn't serve the model it was asked for, so nothing was answered. Check it again in Settings ▸ Backends ▸ { $backend }.
        [overloaded] { $backend } is busy with other requests, so nothing was answered. Try again in a moment.
        [failed] { $backend }'s answer failed partway (“{ $error }”), so it wasn't kept. Try again.
        [unresponsive] { $backend } stopped answering in time, so its answer wasn't kept. Try again, or check that it is running.
       *[other] { $backend } refused the request: “{ $error }”
    }
