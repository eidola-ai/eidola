# Command line & other tools

Eidola is not limited to its own chat window. You can connect coding editors, writing apps, and scripts to Eidola's attested hosted models (and local models) through the **local inference proxy**, or work directly from your terminal with the `eidola` command-line tool.

## The local inference proxy

Many third-party apps — code editors, terminal assistants, browser extensions, and custom scripts — let you plug in an "OpenAI-compatible API" by entering a base URL and an API key.

Eidola's **local inference proxy** gives you exactly that endpoint right on your own computer (`http://127.0.0.1:11437` by default). Requests sent through the proxy go through Eidola's normal privacy pipeline:

- Hosted requests still verify hardware attestation on every connection and pay with your anonymous credit tokens.
- Requests are logged in your local **Record** so you can audit attestations and spending.
- Nothing sent through the proxy clutters your Eidola conversations or Spaces.

### Setting up the proxy

Open **Settings → Proxy** in the desktop app:

1. **Create an API key.** Give the key a memorable label (such as the name of the editor or tool) and generate it. Every key starts with `eid-` and is **shown only once** — Eidola stores only a one-way digest, so copy it into your tool right away. You can create separate keys per tool and revoke any key individually anytime.
2. **Choose which backends to expose.** Every backend starts **unchecked** on purpose, so no external tool can spend your hosted credits until you explicitly check the box for that backend.
3. **Choose on-device model availability (optional).** If you expose your local models, decide whether external tools may use only **currently loaded models**, or **all downloaded models** (which lets a request load a model into memory automatically).
4. **Turn on "Serve requests."** Once active, point your tool at the base URL `http://127.0.0.1:11437/v1` and paste your `eid-...` API key.

### Prompt caching

Coding agents and similar tools resend a long, growing conversation on every request. For Eidola models whose engines keep a prefix cache, the proxy lets those requests reuse the work already done on their earlier turns, which makes them faster and cheaper:

- **A tool that names a cache** with OpenAI's `prompt_cache_key` field is cached automatically. Eidola never sends the tool's value: it keeps a random key of its own for each tool, model, cache name and way a prompt begins, holds it only in memory, and replaces it on the same schedule as your conversations' keys.
- **A tool that names none** is cached only if you turn on **Cache automatically** for its key in **Settings → Proxy**, or run `eidola proxy key cache <id> auto` (`named` turns it off again; `eidola proxy key list` shows each key's ID and setting). Its requests are then grouped by how each prompt begins.
- A request that repeats what an earlier one sent is priced at the model's cached rate for that part, as your own conversations are.

`eidola launch opencode` has OpenCode name a cache for each session, so a launched agent is cached without that setting.

Requests under one key can be linked to each other by the server that answers them, just as one conversation's turns can ([Privacy guarantees](../privacy-guarantees.md)).

### Model limits

`GET /v1/models` and `GET /v1/models/{id}` give each model's context window as `context_length` and its longest answer as `max_output_tokens`, both in tokens, so a tool can shorten a conversation before it stops fitting. A limit Eidola does not know is left out: an external server's when it publishes none or you pinned its model list, an on-device model's context window until the model is loaded, and an on-device model's longest answer always.

`eidola launch opencode` reads the chosen model's limits from the proxy and gives them to OpenCode, so the proxy must be running first.

### Requests a hosted model cannot answer

Each of Eidola's hosted models renders a conversation in its own prompt format, and refuses one its format cannot express. The proxy checks a request against the same rules the model's server uses before it spends credits or sends anything, and refuses one the model would refuse with a `400` error naming the field in `param`. For example:

- A `system` message after the first, on Qwen3.5 and Qwen3.8, which take one only first.
- On Qwen3.5 and Qwen3.8, a conversation with no user message other than tool responses.
- A replayed tool call whose `name` or `arguments` its model's format cannot read, such as `arguments` that are not a JSON object.
- On DeepSeek, a conversation ending in an assistant message or made of one system message, a `null` `content` on a user or tool message (leave it out instead), and a message that spells the model's image placeholder. A continued assistant message must directly follow a user message, tool results or a `system` message after the first.
- Continuing a final assistant message (`continue_final_message`) on a model whose answers cannot be continued exactly. Of Eidola's hosted models, MiMo and DeepSeek continue one. On DeepSeek, send the `reasoning_effort` or `enable_thinking` the answer began with: the setting still chooses how the continued message is rendered.
- `enable_thinking: false` beside a `reasoning_effort` other than `none`, or `enable_thinking: true` beside `none`, and turning reasoning off while continuing a message's reasoning. One of the two would not apply.

### Errors from a model's server

When a model's server refuses a request, the proxy answers with the server's status and an OpenAI-style error. `code` names a problem with the request itself, such as `context_length_exceeded` when a conversation no longer fits the model, so a tool can shorten it and try again. It is `null` when the server gave no code, and when the refusal concerns something the proxy handles for the tool, such as paying for the request or the backend's own API key.

### Reasoning effort

Eidola's hosted models reason before they answer at a level you can set per request with OpenAI's `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high` or `xhigh`), or switch on and off with `enable_thinking` (also read from vLLM's `chat_template_kwargs: {"enable_thinking": …}`). Without either, a model reasons at its own default. Each level runs at the model's nearest level at or above it, so a request never reasons less than it asked for:

| Model | `none` | `minimal` | `low` | `medium` | `high` | `xhigh` | Default |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.8 | off | low | low | medium | xhigh | xhigh | xhigh |
| Qwen4 | off | low | low | high | high | xhigh | high |
| DeepSeek-V4.1 | off | low | low | high | high | high | high |
| MiMo-V2.6 | off | on | on | on | on | on | on |
| Qwen3.5 | off | on | on | on | on | on | off |

MiMo and Qwen3.5 have one level, so every level but `none` turns reasoning on. DeepSeek's levels are its own release's reading of OpenAI's. Any other value of `reasoning_effort` is refused. Reasoning is generated output: it is charged as completion tokens and counts toward `max_completion_tokens`.

On an external OpenAI-compatible backend, the proxy sends `reasoning_effort` as you wrote it, and that backend decides what it means. It refuses `enable_thinking` there, and both fields on an on-device model, because neither can say what the model's template does with them.

### Top-k and min-p sampling

Eidola's hosted models also take vLLM's `top_k` and `min_p` sampling fields:

- `top_k` samples among the most likely tokens: an integer from -1 to 4294967295, where `0` and `-1` consider every token. Without one, a model samples at its own default, which for some models is a top-k (Qwen's is 20).
- `min_p` keeps only tokens at least that fraction as likely as the most likely one: a number from 0 to 1. Without one, or at `0`, every token is kept.

Any other value is refused before anything is spent. Speculative decoding checks drafts against the same filtered distribution, so it never changes an answer.

On an on-device model, the proxy passes both to `llama-server`, which reads a `top_k` up to 2147483647. On an external OpenAI-compatible backend, it sends both as you wrote them, and that backend decides what they mean. OpenAI's own API refuses them.

### Keep the proxy on loopback (`127.0.0.1`)

By default, the proxy listens only on `127.0.0.1` — meaning only programs running on the **same computer** can reach it.

You can edit the listening address and port in **Settings → Proxy** if you have an advanced setup, but keep one rule in mind: **the local proxy speaks plain HTTP with no TLS encryption**. If you bind it to a network address reachable by other machines, prompts and API keys travel unencrypted across that network. Eidola displays a clear warning whenever a non-loopback address is configured.

## The `eidola` command line

Every Eidola desktop installation bundles the `eidola` command-line tool built from the exact same release, so your CLI and desktop app never drift out of sync.

### Getting `eidola` on your `PATH`

- **macOS:** Open **Settings → General**, and find the **Command line** row. Choose **Install** if it is offered; otherwise copy the command shown there and run it in Terminal, which asks for your password because only an administrator can change `/usr/local/bin`.
- **Linux:** The `.deb` package installs `/usr/bin/eidola` automatically, and a Nix installation provides `eidola` in `bin/`. For servers or terminal-only machines, standalone static Linux binaries (`amd64` and `arm64`) are also published on [GitHub Releases](https://github.com/eidola-ai/eidola/releases).

### Sharing your profile with the desktop app

Eidola's local database allows only one writer at a time, so the CLI adapts automatically:

- **When the desktop app is running,** `eidola` connects to it over a local socket. Both share the exact same wallet, buffered anonymous tokens, loaded local models, and conversation history with no conflicts.
- **When the desktop app is closed,** `eidola` opens your profile directly for as long as the command takes. If a script launches two commands at once, the second waits politely for the first to finish instead of failing.

Three things need Eidola to be running: `eidola chat`, which spends credits a running Eidola has converted ahead of time; `eidola proxy`; and loading or unloading a local model. Start the app first, or run `eidola serve` in another terminal on a machine without it.

### Common workflows

**Send a quick prompt:**

```sh
eidola chat "Summarize the difference between symmetric and asymmetric encryption."
```

By default, `eidola chat` writes **only the model's answer to standard output**, while loading notices and usage summaries go to standard error — so you can pipe answers cleanly into files or other commands:

```sh
eidola chat -m qwen3.8-27b "Draft three bullet points for our release notes" > notes.md
```

To target a specific backend (for instance, a local model or an external server), append `@<backend>`:

```sh
eidola chat -m llama3:latest@local "Explain this regex in plain English"
```

If an answer stops at its length limit, `eidola` prints a warning with the exact command to continue it seamlessly:

```sh
eidola chat --continue <post-id>
```

**Inspect models and local downloads:**

```sh
# Inspect a hosted model's exact weights hash and upstream files
eidola model show qwen3.8-27b

# Find, add, download, or manage local models
eidola model scan                  # GGUF models already on this computer
eidola model add <name-or-path>    # add one; records its SHA-256
eidola model list
eidola model download <url>
eidola model accept <model>        # use a changed file's new bytes
eidola model load <model>
eidola model unload <model>
```

**Check your account, credits, and anonymous wallet:**

```sh
eidola account                        # Show your account ID
eidola account balances               # Check credit balances
eidola account prices                 # List available plans and top-ups
eidola account checkout <price-id>    # Open Stripe checkout to add credits
eidola wallet status                  # What must be spent by when, and what expired unspent
eidola wallet credentials list        # Inspect buffered anonymous tokens
eidola wallet credentials recover     # Recover any stranded refunds
eidola wallet timings                 # How long requests waited for tokens (kept in memory since the app started)
```

**Manage backends (including offline mode):**

```sh
eidola backend list
eidola backend disable eidola         # Switch to local-only, no-account mode
eidola backend enable eidola
eidola configure --transport tor      # Use Tor by default (desktop only)
eidola configure --transport direct   # Connect directly by default again
eidola backend transport <id> default # Follow the default (Eidola does unless set)
eidola backend transport <id> tor     # Always use Tor for this backend
eidola backend transport <id> direct  # Always connect directly to it
```

**Use your VPN's SOCKS5 proxies (desktop only):**

```sh
eidola transport socks preset mullvad --country se,nl   # Fill the pool from Mullvad's server list
eidola transport socks add socks5.nl1.wg.ivpn.net:1080  # Add a proxy by hand (IVPN's, for example)
eidola transport socks add 127.0.0.1:9050               # A local Tor daemon's SOCKS port works too
eidola transport socks list                             # See the pool
eidola transport socks remove <host:port>
eidola transport socks refresh                          # Fetch the provider's list again now
eidola transport socks preset none                      # Stop using the provider's list
eidola configure --transport socks5h                    # Send everything through the pool by default
eidola backend transport <id> socks5h                   # Or only this backend
```

Keep your VPN connected while you use its proxies: with it off they cannot be reached, and requests fail instead of going out directly.

**Check for verified updates:**

```sh
eidola update check
```

## Running Eidola in the background

Keeping Eidola running in the background lets the desktop app stay ready to answer CLI commands, keeps the local inference proxy available to your editors, and allows background buffering of anonymous credit tokens to run smoothly:

- **macOS:** Turn on **Open at login** in **Settings → General**.
- **Linux:** Install and manage Eidola's `systemd` user service (which runs the app windowless in the background):

```sh
eidola service install
eidola service start
eidola service stop
```

`eidola service install` writes the unit file once, and updates don't rewrite it. After an update, run `eidola service install` again with the options you first installed it with (`--headless`, or `--exec` and its path) to pick up the current unit. For example, the current unit lets local-model completions in progress finish when the service stops.
