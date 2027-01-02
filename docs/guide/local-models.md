# Local & external models

You do not need to send your prompts to Eidola's servers — or to any server at all. Eidola can run open-weight models directly on your own computer, connect to models you already host elsewhere, or combine local and hosted models side by side.

Everything is managed from **Settings → Backends**, organized into three tabs: **Eidola**, **Local**, and **External**.

## Running models on your own device

Eidola bundles a built-in local inference runner (`llama.cpp`), so once a model file is on your computer your prompts never leave it — even if you unplug from the internet.

### Adding local models

1. Open **Settings → Backends → Local** and make sure the **Local** backend is enabled.
2. Use **Find models** to list the `.gguf` models already on this computer — the ones Ollama, LM Studio, the Hugging Face cache or llama.cpp keep, and any folder you add — and **Add** the ones you want. **Or** paste a direct download link to any compatible `.gguf` model file (for example, from Hugging Face); a finished download is added by itself. If the model comes in several files (named like `-00001-of-00003.gguf`), a link to any one of them downloads them all. Downloads run in the background, so closing the Settings window will not interrupt them.

Adding a model reads the whole file once to record its SHA-256, the fingerprint of its exact bytes. Every answer a local model gives records that fingerprint, so you can always tell which weights answered. If the file changes afterwards — rewritten, or an Ollama tag or Hugging Face revision that now points at different weights — Eidola notices before it next loads the model and refuses to use it until you accept the new file. Eidola checks each file's size and modification time before using it and re-reads it when either moved; to check the bytes themselves, use `eidola model verify`.

An added model appears in your model picker alongside any other enabled backends. When you send a message to a local model, Eidola loads it into memory automatically (the first reply takes a few extra seconds while the model loads). You can also load or unload models, forget them (the file stays where it is), or delete the ones Eidola downloaded, anytime from **Settings → Backends → Local**.

### How long a conversation can be

A model reads the whole conversation each time it answers, up to its **context window**. The longer the window, the more memory the model takes, so Eidola chooses one for each model when it loads it:

- Every model gets a window of 8,192 tokens (about 6,000 English words), unless it was trained for less.
- It gets a longer one, up to what it was trained for, as far as your computer's memory allows with room left for your other apps.

The choice depends only on the model and on how much memory the computer has, so it is the same each time. On a Mac with 16 GB, most models stay near 8,192 tokens. With 32 GB or more, many get several times that. Models that are smaller, or built to keep less for each token, get the longest windows.

An answer can take up to half of the window, and at most 32,768 tokens. While a model works with tools, it is given back what it has reasoned so far in that turn. If that no longer fits beside the conversation, the earliest reasoning is left out first.

> [!TIP]  
> **Picking the right size for your computer:** Larger models generally write better answers, but they also require more memory (RAM or unified GPU memory) and run slower. If your computer feels sluggish or responses crawl, try a smaller model.

### Fully offline, account-free mode

If you want Eidola to work strictly on your own device with no account and no connection to Eidola's hosted service:

1. Open **Settings → Backends → Eidola**.
2. Toggle the **Eidola** backend **off**.

When the Eidola backend is disabled, the **Account** and **Wallet** panes disappear from Settings, and Eidola will never contact Eidola's inference servers. You can turn it back on anytime if you later decide to try hosted models.

## Connecting your own server

If you already run models on a desktop workstation, a home server, a local tool like Ollama or LM Studio, or another provider, open **Settings → Backends → External** to connect them as an **OpenAI-compatible server:** it works with Ollama, vLLM, LM Studio, `llama-server`, or any self-hosted or third-party service that speaks the standard OpenAI chat API. Enter the server's base URL, add an API key if the server requires one, and choose or pin the models you want to use. (Model files you keep on this computer don't need a server: add them on the **Local** tab, above.)

## What changes across backends

All three options work in the same Eidola interface, so it helps to keep the privacy and billing differences clear:

|  | Eidola hosted | On-device (Local) | External server |
| --- | --- | --- | --- |
| **Where prompts go** | Eidola's confidential enclaves | Never leave your device | Wherever that server runs |
| **Hardware attestation** | Verified on every connection | Not needed (your own hardware) | None — outside Eidola's trust chain |
| **Cost** | Prepaid anonymous credits | Free (uses your hardware) | Set by whoever runs the server |
| **Account needed** | Anonymous random-ID account | None | Depends on the server |
| **Best for** | Large, capable models without needing big local hardware | Offline work, zero marginal cost, complete local control | Existing Ollama/vLLM setups or custom servers |

> [!NOTE]  
> Eidola's [privacy guarantees](../privacy-guarantees.md) apply to Eidola's attested hosted service and local app behavior. When you send prompts to an external server you configured, privacy depends on who operates that server and how you connect to it.
