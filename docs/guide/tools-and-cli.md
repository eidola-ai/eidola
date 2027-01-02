# Command line & other tools

Eidola is not limited to its own chat window. You can connect coding editors, writing apps, and scripts to Eidola's attested hosted models (and local models) through the **local inference proxy**, or work directly from your terminal with the `eidola` command-line tool.

## The local inference proxy

Many third-party apps — code editors, terminal assistants, browser extensions, and custom scripts — let you plug in an "OpenAI-compatible API" by entering a base URL and an API key.

Eidola's **local inference proxy** gives tools that speak OpenAI's **Responses API** that endpoint right on your own computer (`http://127.0.0.1:11437` by default). Requests sent through the proxy go through Eidola's normal privacy pipeline:

- Hosted requests still verify hardware attestation on every connection and pay with your anonymous credit tokens.
- Requests are logged in your local **Record** so you can audit attestations and spending.
- Nothing sent through the proxy clutters your Eidola conversations or Spaces.

### Setting up the proxy

Open **Settings → Proxy** in the desktop app:

1. **Create an API key.** Give the key a memorable label (such as the name of the editor or tool) and generate it. Every key starts with `eid-` and is **shown only once** — Eidola stores only a one-way digest, so copy it into your tool right away. You can create separate keys per tool and revoke any key individually anytime.
2. **Choose which backends to expose.** Every backend starts **unchecked** on purpose, so no external tool can spend your hosted credits until you explicitly check the box for that backend.
3. **Choose on-device model availability (optional).** If you expose your local models, decide whether external tools may use only **currently loaded models**, or **all downloaded models** (which lets a request load a model into memory automatically).
4. **Turn on "Serve requests."** Once active, point your tool at the base URL `http://127.0.0.1:11437/v1` and paste your `eid-...` API key.

### What the proxy answers

Tools ask for answers with `POST /v1/responses`, streamed or whole. The older Chat Completions API (`/v1/chat/completions`) is not served: in a tool that offers both, choose Responses.

The proxy keeps no conversations, so a tool sends the whole conversation in `input` each time, as tools that set `store` to `false` do. It reads text messages, reasoning, and function tools with their calls and results. What a request asks for beyond that is handled in one of two ways:

- **Refused, whatever the key's setting:** anything that would change the answer and that the proxy cannot do. Examples are a stored conversation (`store: true`, `previous_response_id`), images and files, a required output format, and penalties. The `400` error names the field in `param`. Spelling out a default, such as `store: false`, is accepted.
- **Left out:** what a model can answer without, such as a hosted tool like `web_search`, or a field the API does not have. Turn on **Refuse unknown fields** for a key, or run `eidola proxy key fields <id> strict`, to have such a request refused instead.

Some models take a system message only at the start of a conversation. The proxy gives such a model a later one as a user message, or refuses the request under a key that refuses unknown fields.

**Continuing an answer.** An answer that reached its length limit ends with an item whose `status` is `incomplete`. Send that item back as the last one in `input`, and a model that can continue exactly picks up where it stopped.

**Reasoning.** A tool that lists `reasoning.encrypted_content` in `include` gets each reasoning item's text in that field as well, so it can send the reasoning back later. Despite OpenAI's name for the field, Eidola's value is **encoded, not encrypted**: anyone who has it can read the reasoning. Treat it like the rest of the conversation.

### Prompt caching

Coding agents and similar tools resend a long, growing conversation on every request. For Eidola models whose engines keep a prefix cache, the proxy lets those requests reuse the work already done on their earlier turns, which makes them faster and cheaper:

- **A tool that names a cache** with OpenAI's `prompt_cache_key` field is cached automatically. Eidola never sends the tool's value: it keeps a random key of its own for each tool, model, cache name and way a prompt begins, holds it only in memory, and replaces it on the same schedule as your conversations' keys.
- **A tool that names none** is cached only if you turn on **Cache automatically** for its key in **Settings → Proxy**, or run `eidola proxy key cache <id> auto` (`named` turns it off again; `eidola proxy key list` shows each key's ID and setting). Its requests are then grouped by how each prompt begins.
- A request that repeats what an earlier one sent is priced at the model's cached rate for that part, as your own conversations are. Where the model is shown its earlier answer exactly as it wrote it, and the tool sends that answer back unchanged, the answer is included.

An agent started with [`eidola launch`](#launching-a-coding-agent) names a cache for each session, so it is cached without that setting.

Requests under one key can be linked to each other by the server that answers them, just as one conversation's turns can ([Privacy guarantees](../privacy-guarantees.md)).

### Model limits

`GET /v1/models` and `GET /v1/models/{id}` give each model's context window as `context_length` and its longest answer as `max_output_tokens`, both in tokens, so a tool can shorten a conversation before it stops fitting. A limit Eidola does not know is left out: an external server's when it publishes none or you pinned its model list, an on-device model's context window until the model is loaded, and an on-device model's longest answer always.

[`eidola launch`](#launching-a-coding-agent) reads the chosen model's limits from the proxy and gives them to the agent, so the proxy must be running first.

### Launching a coding agent

`eidola launch` starts a coding agent you have installed on a model the proxy offers. The settings it passes last for that session, and your own settings for the agent are not changed:

```sh
read -rs EIDOLA_PROXY_KEY && export EIDOLA_PROXY_KEY
eidola launch codex --model <model>@<backend>
```

The first line reads the key without showing it or leaving it in your shell's history. The agent, and any command it runs, can read the key from its environment. Add `--prompt '…'` to run one prompt instead of opening the terminal interface.

| Agent | Command | Needs |
| --- | --- | --- |
| Claude Code | `eidola launch claude` | Claude Code 2.1.358 or newer |
| Codex | `eidola launch codex` | Codex 0.180.0 or newer |
| goose | `eidola launch goose` | goose 1.64.0 or newer |
| OpenCode | `eidola launch opencode` | OpenCode 2.x |
| pi | `eidola launch pi` | pi 1.12.0 or newer |

**Claude Code** needs no Anthropic login. Anthropic does not support running Claude Code on other companies' models, so a new version may stop working here. Launched sessions use a Claude Code folder of their own, so your `~/.claude` is neither read nor changed:

- Your instructions, settings, permission rules, hooks, MCP servers, skills and plugins do not apply. A project's own do, once you have told Claude Code you trust the project.
- The first launch asks you to choose a theme, shows security notes, and asks whether you trust the project. It asks that once more for each project.
- Your ordinary Claude Code cannot list or continue launched conversations. Continued by it, one would be sent to Anthropic. `/resume` in a launched session lists launched ones only.
- The folder is `eidola-launch/claude`, beside Eidola's own data folder. It holds those conversations. Delete it to remove them.

Every model Claude Code can choose, for subagents and background work too, is the one you launched. To change models, launch again. WebFetch and WebSearch are removed, because both send what they look up to Anthropic. Publishing artifacts, background sessions (`/background`), telemetry, error reports and the update check are off.

A launched session starts in the mode that asks you before it edits a file or runs most commands, whatever a project's settings say. Shift+Tab changes the mode. In auto mode, the model you launched approves commands instead of you: no model here has been tested for that, and each check is charged like any other request. With `--prompt` nobody can be asked, so what needs your approval is refused, and the conversation is not saved.

If the key is revoked during a session, Claude Code suggests `/login`, which is for an Anthropic account. Launch again with a new key instead: `/resume` brings the conversation back.

A model on this device needs a key that ignores unknown fields, because Claude Code always sends a reasoning effort.

**Codex** needs no OpenAI login. Launched sessions use a Codex folder of their own, so your `~/.codex` is neither read nor changed:

- Settings, MCP servers, skills and instructions you keep in `~/.codex` do not apply. A project's own `AGENTS.md` does, unless you tell Codex you do not trust the project.
- Codex asks once more whether you trust each project. `/resume` lists launched sessions only.
- The folder is `eidola-launch/codex`, beside Eidola's own data folder (in `~/Library/Application Support` on macOS). It holds those sessions' conversations. Delete it to remove them.

Web search, viewing image files, plugins, analytics and the update check are off. Codex still fetches a public announcement file from GitHub when its terminal interface opens, which tells GitHub your IP address and nothing about the session. It warns that it has no metadata for the model, and uses at most 272,000 tokens of a larger context window. Its `/model` list names OpenAI's models, which the proxy does not offer: to change models, launch again. With `--prompt`, Codex must be in a Git repository, and can only read files there until you have answered its trust question for that project in the terminal interface.

**goose** uses your own settings file and the extensions in it, which Eidola does not change. Launched sessions have a goose folder of their own, `eidola-launch/goose`, beside Eidola's own data folder:

- Launched conversations are kept there, so your ordinary goose neither lists nor resumes them. Resumed by it, one would be sent to the OpenAI address you have set up, or to OpenAI itself. Your own conversations are not listed in a launched session. Delete the folder to remove the launched ones.
- Settings you change during a launched session, and its "always allow" answers, apply to launched sessions only. Your own "always allow" answers do not apply there.
- Plugins, your own `.goosehints` and `AGENTS.md`, and skills in goose's settings folder do not apply. A project's do, and so do skills in `~/.agents/skills`.
- An extension finds its secrets in your system keyring. If you have turned the keyring off, a launched session does not read the file goose uses instead.
- goose does not send a model's earlier reasoning back to it, so each turn starts without the reasoning of the ones before. This can make answers worse on long tasks, and the part of each request priced as cached a little smaller.
- goose's telemetry is off. Your extensions run as usual.

**OpenCode** uses your own settings, which Eidola does not change, and only the model you launched. Launched conversations are kept in a file of their own, in `eidola-launch/opencode` beside Eidola's own data folder:

- Your ordinary OpenCode does not list launched conversations, and a launched session does not list yours. Continued by your ordinary OpenCode, one would be sent to the provider of the next model you chose. Delete the folder to remove the launched ones.
- Logins you have made in OpenCode 2 do not apply, so sign in again to any MCP server that needs it. If you still have a login file from OpenCode 1, OpenCode copies it into the new folder, but launched sessions do not use those providers.
- OpenCode's request to `models.opencode.ai` for a list of models, which it makes each time it starts, is off.
- OpenCode's own log, in its usual folder, records the text you give `--prompt`.
- A conversation launched by an older version of Eidola is still in your ordinary OpenCode. To remove it, use `opencode session delete`.

**pi** uses your own settings, extensions and logins from `~/.pi`, which Eidola does not change. The model is added for the session by a small extension that Eidola keeps in `eidola-launch/pi`, beside its own data folder:

- Launched conversations are kept in that folder too, so your ordinary pi does not list them. pi continues a conversation whose model it cannot find with your default model, which would send it to that model's provider. Delete the folder to remove them.
- `/model` also lists the models of your own providers. Choosing one sends the conversation there.
- The model answers at its own default reasoning effort. pi shows no thinking levels for it.
- pi's startup requests to `pi.dev`, and its download of the `fd` and `rg` search tools, are off. Install those two yourself if you do not have them.

### Requests a hosted model cannot answer

Each of Eidola's hosted models renders a conversation in its own prompt format, and refuses one its format cannot express. The proxy checks a request against the same rules the model's server uses before it spends credits or sends anything, and refuses one the model would refuse with a `400` error naming the field in `param`. For example:

- A `system` message after the first, on Qwen3.5 and Qwen3.8, which take one only first, under a key that refuses unknown fields.
- On Qwen3.5 and Qwen3.8, a conversation with no user message other than tool responses.
- A replayed tool call whose `name` or `arguments` its model's format cannot read, such as `arguments` that are not a JSON object.
- On DeepSeek, a conversation ending in an assistant message or made of one system message, and a message that spells the model's image placeholder. A continued assistant message must directly follow a user message, tool results or a `system` message after the first.
- Turning reasoning off while continuing an `incomplete` item of reasoning. Except on MiMo, send the `reasoning.effort` the answer began with: the setting still chooses how the prompt is rendered.

### Errors from a model's server

When a model's server refuses a request, the proxy answers with the server's status and an OpenAI-style error. `code` names a problem with the request itself, such as `context_length_exceeded` when a conversation no longer fits the model, so a tool can shorten it and try again. It is `null` when the server gave no code, and when the refusal concerns something the proxy handles for the tool, such as paying for the request or the backend's own API key.

### Reasoning effort

Eidola's hosted models reason before they answer at a level you can set per request with OpenAI's `reasoning.effort` (`none`, `minimal`, `low`, `medium`, `high` or `xhigh`). Without one, a model reasons at its own default. Each level runs at the model's nearest level at or above it, so a request never reasons less than it asked for:

| Model | `none` | `minimal` | `low` | `medium` | `high` | `xhigh` | Default |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.8 | off | low | low | medium | xhigh | xhigh | xhigh |
| Qwen4 | off | low | low | high | high | xhigh | high |
| DeepSeek-V4.1 | off | low | low | high | high | high | high |
| MiMo-V2.6 | off | on | on | on | on | on | on |
| Qwen3.5 | off | on | on | on | on | on | off |

MiMo and Qwen3.5 have one level, so every level but `none` turns reasoning on. DeepSeek's levels are its own release's reading of OpenAI's. Any other value is refused. Reasoning is generated output: it is charged as output tokens and counts toward `max_output_tokens`.

On an external OpenAI-compatible backend, the proxy sends the effort as you wrote it, and that backend decides what it means. It refuses one on an on-device model, because it cannot say what the model's template does with it.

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

If an answer is cut off, at its length limit or because the connection was lost, `eidola` prints a warning with the exact command to continue it seamlessly:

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
