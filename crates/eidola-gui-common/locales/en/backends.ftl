# Settings ▸ Backends — the list of backends and each one's detail
# (src/backends_settings/).
#
# English is the source locale: every message must exist here, and the build
# script generates one typed accessor per message from this file. A message
# missing from another locale falls back to English at runtime; a message that
# exists only in another locale is a build error.
#
# The pane's nav label is with the other panes', in menus.ftl.

## The list

backends-title = Backends
backends-lead = Where your agents' requests can go. Open a backend to see and change it.
backends-loading = Loading backends…
backends-load-failed = Couldn't read your backends.
backends-retry = Retry
# A re-read failed over a list still shown.
backends-stale = Couldn't refresh — retry
# A row's accessible name. Its kind and state are its value.
# TRANSLATORS: $name is the backend's own name (e.g. "Eidola", "My box").
backends-row-name = { $name }
# What each kind of backend is, on its row and in the add flow.
backends-kind-eidola = Eidola service
backends-kind-local = On this computer
backends-kind-openai = OpenAI-compatible server
backends-state-on = On
backends-state-off = Off
# The local backend's row: how many models are added, and how many are
# running now. $count and $loaded are numbers.
backends-state-local = { $count ->
        [0] No models added
        [one] 1 model
       *[other] { $count } models
    }{ $loaded ->
        [0] {""}
       *[other] , { $loaded } loaded
    }
# Said on the Eidola row when any part of its trust bundle is overridden.
backends-attention-overrides = Trust overrides active
# Said on the local row when added models are changed or missing. $count is a
# number.
backends-attention-local = { $count ->
        [one] 1 needs attention
       *[other] { $count } need attention
    }
backends-add = Add backend…
backends-add-name = Add a backend

## A detail's frame

backends-back = ‹ All backends
backends-back-name = Back to the list of backends
backends-enable = Enable
backends-disable = Disable
# TRANSLATORS: $name is the backend's own name.
backends-enable-name = Enable { $name }
backends-disable-name = Disable { $name }
backends-remove = Remove
backends-remove-name = Remove { $name }
backends-disabled-marker = disabled
backends-save = Save
backends-cancel = Cancel
backends-copy = Copy
# A refusal band's accessible name: what it is about, then what it says.
backends-error-about = { $subject }: { $message }
backends-error-dismiss-name = Dismiss the message about { $subject }

## The add flow

backends-add-heading = Add a backend
backends-add-kind = Kind
# TRANSLATORS: $kind is one of the kind names above.
backends-add-kind-name = Add a backend: { $kind }
backends-add-id = Name
backends-add-id-hint = Lowercase letters, digits and hyphens. Models address as <model>@<name>.
backends-add-url = Base URL
backends-add-key = API key
backends-add-key-hint = Optional; sent as a bearer token.
backends-add-submit = Add
backends-add-submit-name = Add this backend
backends-add-cancel-name = Cancel adding a backend
backends-adding = Adding…

## The Eidola service

backends-eidola-subtitle = Confidential inference through the Eidola service: attested hardware, anonymous credits. Disable it to run with no account, on this computer only.
backends-eidola-disabled = No account, on this computer only. Enable Eidola to create or link an account and buy credits for confidential inference.
backends-eidola-loading = Loading connection settings…
# The danger band shown while any part of the trust bundle is overridden.
backends-eidola-warning-title = Trust overrides active
# TRANSLATORS: $list joins the overridden values' names below with commas.
backends-eidola-overridden = Overridden: { $list }.
backends-eidola-overridden-url = base URL
backends-eidola-overridden-measurements = trusted measurements
backends-eidola-overridden-root-ca = hardware root CA
backends-eidola-overridden-intermediate-ca = hardware intermediate CA
backends-eidola-warning-body = This client no longer verifies against the trust root built into this binary. Revert to the pin unless you know exactly why these are set.
# The band's accessible name: what is overridden, and what that means.
backends-eidola-warning-name = { $summary } This client no longer verifies against the trust root built into this binary.
backends-eidola-url = Base URL
# TRANSLATORS: $pin is the built-in URL.
backends-eidola-url-override = Override — the built-in pin is { $pin }.
backends-eidola-url-pin = Built-in pin — verified against this build's trust root.
# A trust row's state, as one spoken line: the row it belongs to, then its
# state. $row is the row's label (e.g. "Base URL"), $status its state.
backends-eidola-row-status = { $row }: { $status }
backends-eidola-revert = Revert to pin
backends-eidola-url-revert-name = Revert the base URL to the pin
backends-eidola-change = Change…
backends-eidola-url-change-name = Change the base URL
backends-eidola-measurements = Trusted measurements
# $count is a number.
backends-eidola-measurements-override = { $count ->
        [one] 1 user-trusted measurement — overriding the pin.
       *[other] { $count } user-trusted measurements — overriding the pin.
    }
backends-eidola-measurements-pin = 1 measurement — pinned at build.
backends-eidola-measurements-revert-name = Revert the trusted measurements to the pin
backends-eidola-trust-new = Trust a measurement…
backends-eidola-trust-new-name = Trust a new measurement
backends-eidola-add-measurement-name = Add a trusted measurement
backends-eidola-add-measurement-submit-name = Add the trusted measurement
backends-eidola-add-measurement-cancel-name = Cancel adding a measurement
# TRANSLATORS: $chord is the keyboard shortcut (e.g. "⇧⌘L"). Leave it as is.
backends-eidola-open-record = Inspect attestation evidence in the Record ({ $chord })
backends-eidola-open-record-name = Inspect attestation evidence in the Record
# Beside the build's pinned measurement when an override set dropped it.
backends-eidola-pin-not-trusted = pin — not trusted
# TRANSLATORS: $summary is a shortened measurement (hex). Leave it as is.
backends-eidola-measurement-copy-name = Copy measurement { $summary }
backends-eidola-untrust = Untrust
backends-eidola-untrust-name = Untrust measurement { $summary }
backends-eidola-trust = Trust
backends-eidola-trust-pin-name = Trust the build's pinned measurement
backends-eidola-root-ca = Hardware root CA
backends-eidola-intermediate-ca = Intermediate CA
backends-eidola-ca-override = Custom certificate — overriding the AMD/Intel vendor chain.
backends-eidola-ca-pin = Built-in AMD/Intel vendor chain.
# TRANSLATORS: $subject is one of the two CA names above.
backends-eidola-ca-paste-name = Paste the { $subject } PEM
backends-eidola-ca-set = Set
backends-eidola-ca-set-name = Set the { $subject }
backends-eidola-ca-cancel-name = Cancel editing the { $subject }
backends-eidola-ca-copy-name = Copy the { $subject }
backends-eidola-ca-replace = Replace…
backends-eidola-ca-replace-name = Replace the { $subject }
backends-eidola-ca-clear = Clear
backends-eidola-ca-clear-name = Clear the { $subject }
backends-eidola-ca-set-custom = Set custom certificate…
backends-eidola-ca-set-custom-name = Set a custom { $subject }
backends-eidola-domain-separator = Domain separator

## An OpenAI-compatible server

# TRANSLATORS: $backend is the server's name as models address it. Leave
# "<model>@" as is.
backends-openai-subtitle = OpenAI-compatible server. Its models address as <model>@{ $backend }.
backends-openai-no-url = no URL
backends-openai-key-set = An API key is set. It is sent as a bearer token.
backends-openai-key-unset = No API key is set.
backends-openai-change-name = Change the base URL or API key
backends-openai-key-clear = Clear key
backends-openai-key-clear-name = Forget this server's API key
backends-openai-key-keep-hint = Leave empty to keep the key already set, which will be sent to this base URL.
backends-openai-save-name = Save the base URL and API key
backends-openai-cancel-name = Cancel changing the base URL and API key
# TRANSLATORS: $models is a comma-separated list of model names.
backends-openai-pinned = Pinned models: { $models }

## The local backend

backends-local-subtitle = Models on this computer, run by a managed llama.cpp engine. No charge, no account.
# TRANSLATORS: $path is a file path. Leave it as is.
backends-local-engine = Engine: llama-server at { $path }
backends-local-no-engine = This build has no bundled engine, so models can't be loaded on this computer. (Developer builds: run `just engine`, or point the `llama_server_path` setting at a llama-server.) Adding and downloading models still works.
backends-local-added = Added models
backends-local-loading = Loading models…
backends-local-load-failed = Couldn't read the models on this computer.
backends-local-none = No models added yet. Add one found on this computer, or download one from a URL.
# Where an added model came from, then its file.
# TRANSLATORS: $source is one of the source names below; $place a path or a
# name. Leave $place as is.
backends-local-origin = { $source } · { $place }

# A model's state, on its row.
backends-local-state-available = Available
backends-local-state-unverified = Available — the file was touched since it was hashed; loading it checks it again.
backends-local-state-changed = Changed since it was added — nothing loads it until you accept the new file.
# TRANSLATORS: $path is the file the model was added with. Leave it as is.
backends-local-state-missing = Missing — nothing is at { $path }
# TRANSLATORS: $received, $total and $hashed are sizes ("3.2 GB").
backends-local-state-downloading = Downloading — { $received }
backends-local-state-downloading-of = Downloading — { $received } of { $total }
backends-local-state-hashing = Reading the file to record its hash — { $hashed } of { $total }
backends-local-state-loading = Starting the engine…
# TRANSLATORS: $port is a number. Leave "127.0.0.1" as is.
backends-local-state-loaded = Loaded — serving on 127.0.0.1:{ $port }
backends-local-state-loaded-pinned = Loaded — serving on 127.0.0.1:{ $port } · pinned
# Under a changed model: the hash it was added with, and the one it has now.
# TRANSLATORS: $hash is a shortened hash ("sha256:ab12…"). Leave it as is.
backends-local-accepted-hash = Accepted: { $hash }
backends-local-found-hash = Found now: { $hash }

# A model row's verbs and their accessible names.
# TRANSLATORS: $name is the model's name.
backends-local-load = Load
backends-local-load-name = Load { $name }
backends-local-unload = Unload
backends-local-unload-name = Unload { $name }
# Pinning keeps a loaded model from being unloaded to make room for another.
backends-local-pin = Pin
backends-local-pin-name = Pin { $name }
backends-local-unpin = Unpin
backends-local-unpin-name = Unpin { $name }
# Reads the whole file again and checks it against its hash.
backends-local-verify = Verify
backends-local-verify-name = Verify the file of { $name }
# Stops offering the model; its file stays where it is.
backends-local-forget = Forget
backends-local-forget-name = Forget { $name }
# Removes the model and its file — offered only for files Eidola keeps.
backends-local-delete = Delete
backends-local-delete-name = Delete { $name } and its file
backends-local-accept = Accept new file
backends-local-accept-name = Accept the new file of { $name }
backends-local-cancel-name = Cancel the download of { $name }

# What a local operation was refused for, in this pane's words.
# TRANSLATORS: $found and $accepted are shortened hashes. Leave them as is.
backends-local-refused-changed = The file now holds { $found }, not the accepted { $accepted }. Accept the new file to use it.
backends-local-refused-missing = Nothing is at { $path } any more.
# TRANSLATORS: $model is the model's id. Leave it as is.
backends-local-refused-not-added = { $model } isn't one of the models added here.

# A model's last download or load failed, on its row. What the system, the
# server or the engine said follows in quotation marks (error-with-detail).
# TRANSLATORS: $code is an HTTP status, such as 404. $seconds is a count.
# $file is a file name: leave it as is. A large model can come as several
# files, its "parts". $needed and $available are sizes, such as 31 GB. The
# "engine" is the program that runs models on this computer.
backends-local-failure-download = The model couldn't be downloaded.
backends-local-failure-status = The model couldn't be downloaded: the server answered HTTP { $code }.
backends-local-failure-interrupted = The download was cut off partway.
backends-local-failure-stalled =
    The download was stopped: nothing arrived for { $seconds ->
        [one] 1 second
       *[other] { $seconds } seconds
    }.
backends-local-failure-part-refused = The model couldn't be downloaded: the server answered HTTP { $code } for { $file }, which is one of the model's parts.
backends-local-failure-part-wrong = The model couldn't be downloaded: what the server sent for { $file } isn't that part of the model.
backends-local-failure-disk-space = There isn't enough disk space: this model needs { $needed }, and { $available } is free.
backends-local-failure-save = The download couldn't be saved.
backends-local-failure-name-taken = Another file named { $file } appeared in the models folder during the download. It was left as it is, and the download was dropped.
backends-local-failure-not-added = The model was downloaded but couldn't be added.
backends-local-failure-start = The engine couldn't start.
backends-local-failure-exited-loading = The engine stopped while loading the model.
backends-local-failure-timeout =
    The engine still wasn't ready after { $seconds ->
        [one] 1 second
       *[other] { $seconds } seconds
    }, so it was stopped.
backends-local-failure-exited = The engine stopped unexpectedly.
backends-local-failure-unguarded = The engine answered without asking for its key, so other accounts on this computer could have used it. It was stopped.
backends-local-failure-key = The engine refused the key it was started with, so it was stopped.
# The load was called off: the model was unloaded, or the app is quitting.
backends-local-failure-stopped = The engine was stopped before the model finished loading.

# A load was refused before any engine started. $needed, $budget and $held are
# sizes ("3.20 GB"), $backend and $model names, $file a file name. "Pin" and
# "unload" are the verbs on a loaded model's row. What the system said follows
# in quotation marks (error-with-detail).
backends-load-refused-unsupported = This version of Eidola can't run models on this device.
backends-load-refused-no-engine = This version of Eidola doesn't include an engine, so it can't run models on this computer.
backends-load-refused-wrong-backend = { $backend } doesn't run models on this computer.
backends-load-refused-backend-changed = { $backend } changed while the model was loading. Try again.
backends-load-refused-model-changed = { $model } changed while its file was being checked. Try again.
backends-load-refused-unreadable = The model's file { $file } couldn't be read.
backends-load-refused-too-large = This model needs about { $needed } of memory, more than the { $budget } that models may use on this computer.
backends-load-refused-no-room = This model needs about { $needed } of memory, but models that are pinned or in use hold about { $held }. Unpin or unload one in Settings ▸ Backends.
backends-load-refused-no-port = The engine couldn't be given a port on this computer.
backends-load-refused-key-file = The engine's key couldn't be saved, so the engine wasn't started.
backends-load-refused-quitting = Eidola is quitting, so the model wasn't loaded.

## Detection

backends-local-detected = On this computer
backends-local-detected-lead = GGUF models that Ollama, LM Studio, the Hugging Face cache, llama.cpp or your folders keep here. A model is offered once it's added; adding reads the whole file to record its hash.
backends-local-find = Find models
backends-local-find-again = Look again
backends-local-find-name = Look for models on this computer
backends-local-looking = Looking…
backends-local-detected-none = No GGUF models found.
# TRANSLATORS: $error is the system's own description. Leave it as is.
backends-local-detect-failed = Couldn't look for models: { $error }
backends-local-add = Add
backends-local-add-name = Add { $name }
backends-local-adding = Adding…
# TRANSLATORS: $model is the added model's id. Leave it as is.
backends-local-added-as = Added as { $model }
# Where a model was found: the group headings, and an added model's origin.
backends-local-source-download = Downloaded
backends-local-source-store = Eidola's models folder
backends-local-source-ollama = Ollama
backends-local-source-lmstudio = LM Studio
backends-local-source-huggingface = Hugging Face cache
backends-local-source-llamacpp = llama.cpp cache
backends-local-source-folder = Your folders
backends-local-source-file = Single files

## Folders

backends-local-folders = Folders
backends-local-folders-lead = Detection also looks in the folders you add here.
backends-local-folder-path = Folder path
backends-local-folder-add = Add folder
backends-local-folder-add-name = Add this folder
backends-local-folder-saving = Saving…
# TRANSLATORS: $path is the folder. Leave it as is.
backends-local-folder-remove-name = Stop looking in { $path }

## From a URL

backends-local-url-heading = From a URL
backends-local-url-lead = Paste a direct .gguf link or a Hugging Face file page.
backends-local-url-name = Model URL
backends-local-download = Download
backends-local-download-name = Download from the URL

## Added Eidola gateways

# The kind, on an added gateway's row and in the add flow's choice.
backends-kind-gateway = Eidola gateway
# The add flow's address field and what an added gateway takes from this build.
backends-add-gateway-url-hint = Optional. Leave it empty to use Eidola's own address.
backends-add-gateway-note = Everything else (the measurements it is checked against, the hardware certificates) follows this version of the app until you change it in the gateway's own settings.
# Offered beside a refused add whose name belongs to a removed gateway that
# still holds an account or a wallet. $backend is that name; leave it as is.
backends-add-restore = Restore { $backend }
# TRANSLATORS: $backend is the name it was added under; leave it and
# "<model>@" as is.
backends-gateway-subtitle = An Eidola gateway, checked against this build's measurements unless set otherwise below. Its models address as <model>@{ $backend }.
backends-gateway-disabled = This gateway is off: nothing is sent to it, not even a recovery, and its account and wallet stay as they are. Credentials left in flight come back once it is on again.
# The address row of an added gateway, whose own address is what it was added
# for. $pin is Eidola's own address.
backends-eidola-url-gateway = This gateway's address. Eidola's own is { $pin }.

# What a gateway holds, as a removal would keep it. $count is a number;
# $credits is $count already grouped for reading ("1,250").
backends-holding-account = An account
backends-holding-credits = { $count ->
        [one] { $credits } credit
       *[other] { $credits } credits
    }
backends-holding-spending = { $count ->
        [one] 1 request in flight or refund still to come
       *[other] { $count } requests in flight or refunds still to come
    }
backends-holding-issuances = { $count ->
        [one] 1 credit purchase still being answered
       *[other] { $count } credit purchases still being answered
    }
backends-holding-history = { $count ->
        [one] The history of 1 credential
       *[other] The history of { $count } credentials
    }

## Removing an added gateway

backends-removal-checking = Checking what this gateway holds…
# The panel's accessible name. $name is the gateway's name.
backends-removal-name = Removing { $name }
backends-removal-title = { $name } holds things a removal would keep
# TRANSLATORS: $backend is the gateway's name as it was added; leave it as is.
backends-removal-body = Removing it keeps all of this on this computer. It comes back, as it was, if you add a backend named { $backend } again.
backends-removal-export = Save the account's recovery file
backends-removal-export-name = Save this gateway's account to a recovery file
backends-removal-saving = Saving…
# TRANSLATORS: $path is a file path; leave it as is.
backends-removal-saved = Saved to { $path }. Keep it somewhere safe; it holds the account's secret.
backends-removal-confirm = Remove and keep them
backends-removal-confirm-name = Remove { $name }, keeping its account and wallet
backends-removal-keep = Keep the gateway
backends-removal-cancel-name = Keep { $name }

# A removal app-core refused because the gateway came to hold something.
# TRANSLATORS: $backend is the gateway's name; $holdings a list of the phrases
# above.
backends-refused-held = { $backend } holds { $holdings } now. Open it and choose Remove again to see what a removal would keep.
backends-refused-restorable = A removed backend named { $backend } still holds { $holdings }. Restore it to bring them back, or add this one under another name.
# A request met a gateway that is turned off. For
# "Settings ▸ Backends", use the words menus.ftl has.
backends-refused-disabled = { $backend } is off, so nothing was sent to it. Turn it on in Settings ▸ Backends to use it; its account and wallet are kept, and credentials left in flight come back once it is on.
# A backend's models could not be listed; $reason is why.
backends-models-failed = { $backend }'s models couldn't be listed: { $reason }
backends-models-retry-name = Retry listing { $backend }'s models
