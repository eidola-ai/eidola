# Anonymous credits

Paying for hosted compute privately is a harder problem than it looks. Buying credits touches a payment processor like Stripe, which knows who you are. Running a model requires proving to the server that you have paid enough to cover the work. Yet Eidola's core privacy promise is that nobody — not even Eidola, with full access to our own database — can tell which account paid for a given prompt, or whether two prompts came from the same person.

To bridge that gap, Eidola uses **Anonymous Credit Tokens (ACT)**, an emerging IETF draft specification ([Privacy Pass ACT](https://datatracker.ietf.org/doc/draft-schlesinger-privacypass-act/)). The specification supplies the cryptography, which is essential — but cryptography only protects the small slice of the system it describes. Everything around it decides whether privacy survives contact with a real deployment: how keys rotate, how much money goes into a token and when, what happens when a token has a few cents left over, how a dropped connection recovers its change, and what the database is allowed to remember.

Because ACT is still a draft standard, very little has been written about these surrounding choices — and because Eidola's threat model includes *ourselves* and *our own database*, we have to solve failure modes that many other deployments can safely ignore.

This page walks through those choices in order, starting from how the tokens work and then tackling each real-world problem that breaks a naive implementation.

## How anonymous credit tokens work

### Tokens, blind signing, and spends

Think of an anonymous credit token as a piece of digital cash stored only in your app's local wallet. It holds a credit balance (roughly equivalent to millionths of a dollar, ignoring discounts), a hidden random serial number called a **nullifier**, and the gateway's cryptographic signature vouching for its value.

A token moves through four steps:

1. **Blind issuance.** On the [linked account surface](architecture.md#linked-vs-unlinked-surfaces), your app asks to convert part of your account balance into a token. Your app invents the token's secret serial number locally and wraps it in a cryptographic blindfold. The [account service](architecture.md#the-account-service) debits your account and authorizes the conversion; your app then sends the blinded commitment with that authorization to the gateway, which signs the blindfolded token. Between them they learn *who* converted credit, *when*, and *how much* — the account service knows who, the gateway does not — but neither ever learns the serial number inside. Once your app removes the blindfold, it holds a genuinely signed token the gateway cannot recognize.
2. **Zero-knowledge spending.** When you send a prompt on the [unlinked inference surface](architecture.md#linked-vs-unlinked-surfaces), your app presents a **spend proof**. Without revealing the token's total balance or where it came from, the proof convinces the gateway of one statement: *"I hold a valid token signed by your key whose balance is at least this request's charge."* Alongside the proof, your app reveals only the amount it's attempting to spend and the token's serial number (nullifier).
3. **Double-spend prevention.** Because the gateway cannot recognize tokens, it stops you from spending the same token twice by recording every revealed nullifier in its database *before* serving the request. A second attempt with the same nullifier is rejected.
4. **Change as a fresh token.** Spending a token consumes it completely. When your request finishes, the gateway returns a **refund** message carrying any unused portion of the charge. Your app combines that refund with secret state it kept from the spend to construct a brand-new successor token — with a fresh serial number and balance the gateway has never seen — holding whatever balance remained plus the unused change.

### What the cryptography rests on

The ACT draft specifies the ristretto255 group; Eidola runs the same construction over the NIST P-384 elliptic curve, with its own encodings and domain separation. Its two security properties rest on different things:

- **Unlinkability rests on no hardness assumption.** The blinded issuance request, the re-randomized signature in each spend, and the zero-knowledge proofs are statistically independent of which token they came from, given good randomness on your device. No amount of computing power, a future quantum computer included, links them: records kept today stay unlinkable however cryptography fares.
- **Unforgeability rests on the discrete logarithm problem in P-384.** Anyone who could compute discrete logarithms in the group could forge tokens or spend proofs and so mint credit; the construction's security proof assumes a close relative of that problem (the q-strong Diffie–Hellman assumption) is hard. Breaking it would be a loss to Eidola, never a loss of privacy for you.

### Why price is the only defense

An ordinary AI service can see which account is making every request. If someone abuses it, the service can rate-limit that account, ban it, investigate its history, or issue manual refunds after reading the logs.

Eidola's inference surface has none of those tools by design. The gateway does not know which account sent a request, and cannot tell if two requests came from the same user. There is **no identity to rate-limit, ban, or investigate** on the inference path.

That leaves one defense against abuse: **price**. Every request must be paid for in full, up front, before the engine does work, using a cost fixed solely by the request itself. And because the gateway's code is measured into its enclave and pinned by every client release ([Architecture](architecture.md#fail-safe-verification)), there are no silent hotfixes if a billing edge case goes wrong. Every decision below therefore guards two things at once: your **unlinkability** and the system's **solvency**.

## Keeping tokens indistinguishable

Even with perfect blind signatures, a token is only as anonymous as the crowd it blends into — its **anonymity set**. A careless server or client can shrink that crowd down to one person without ever breaking the math.

### Key epochs and the public calendar

**The problem.** Every token is signed by an issuer key, and every spend names which key signed it. That means a token is only indistinguishable from other tokens issued under the *same* key (and the same fixed protocol context).

If a server — or a compromised database, or a legally compelled operator — wanted to single out one user, it could mint a special key just for that account, rotate keys right before and after that user converted credits, or ask the database to extend an old expired key whose nullifiers had already been deleted.

**How Eidola solves it.** Issuer keys follow a strict, **public calendar** that anyone can verify with simple arithmetic:

- Every epoch is exactly 35 days, and begins at 00:00 UTC on every fifth Thursday, counted from the Unix epoch.
- There is **one key per epoch** — never two keys issuing at once, and never a per-user or per-region key.
- Each key issues new tokens during its 35-day epoch, and remains spendable for one additional 35-day grace epoch after issuance ends. That overlap ensures a token minted near the end of an epoch still has 35 days to be spent, and decouples *when* you convert credits from *when* you spend them.
- Before being sent to the database, each issuer private key is encrypted with its exact validity dates authenticated into the ciphertext, so the database cannot silently edit a key's window or resurrect an expired key.
- **Your app enforces the calendar itself.** Every time it fetches the gateway's key list, it checks that every key matches the public calendar to the exact second, that each epoch has at most one key, and that the key matches the one it first saw for that epoch (including the upcoming epoch's key, published a full epoch in advance). If a gateway ever offers an off-calendar key or a second key for a seen epoch, your app refuses it — existing tokens keep working, and no new credit is converted until the listing is honest again.

**Why 35 days.** A longer epoch gathers more accounts under one key. Lengthening only the grace period would do the opposite: people would convert less often, and each key would have fewer accounts behind it. With both the same length, nearly everyone who uses Eidola regularly should receive tokens under every key. And because 35 days is longer than any month, a token never expires before the monthly billing period it was converted in would have ended. How long a token lasts still varies, from five weeks to ten, with when in the epoch it was converted. The cost is that a key stays in use for up to ten weeks, so a leaked one could be used to forge tokens for longer. That would cost us money, but would not link anyone's requests to an account. Withdrawing a key also stops new conversions for longer, up to 35 days.

**The trade-off.** There is **no emergency key rotation** within a release. Your app cannot tell a replacement key minted for an honest operational emergency from one minted to single you out. If an issuer key ever has to be withdrawn, the honest response is to issue no replacement and halt new conversions until the next epoch begins. Tokens already issued can keep spending, unless the key itself has leaked: then the gateway has to refuse every token under it, real or forged, because it cannot tell them apart. We could see how much each account had converted under that key, but not how much was left unspent. The only faster way to resume conversions is a new public release with a new domain separator and keys, which makes every token already issued unspendable and returns every app to its first sight of a key. Two remaining edges are disclosed in [Known gaps](gaps.md): a brand-new install, or one just updated to a release with a new domain separator, has no prior history to check its [first sight of an issuer key](gaps.md#first-sight-of-an-issuer-key), and while there are few active users the [anonymity set itself is smaller](gaps.md#anonymity-set-size).

### Fixed denominations and buffering ahead

**The problem.** Even when everyone shares one key, two easy mistakes can still link an account to a prompt:

- **Amount correlation.** When you convert credits to anonymous tokens, the account service and the gateway see the exact amount. If your app converted $0.374 right before sending a prompt whose upfront hold was $0.374, matching the conversion to the spend would be trivial.
- **Timing correlation.** Conversions happen on the linked account surface; spends happen on the unlinked inference surface. If your app always converted a token one second before spending it, anyone watching the gateway or database could pair the two events by timestamp.

**How Eidola solves it.** Your app breaks both links with two simple rules:

- **A standard size, never the request's.** Automatic conversions always convert one of four public amounts: **$1, $2, $4 or $8** (or, just in time, your entire remaining balance if that is less). Which one follows a public rule from facts the account service already holds: the largest that is at most a quarter of your monthly funds and at most half your available balance, and never less than $1. Your monthly funds are the larger of what your subscription grants per 30 days and what your account converted in the last 30 days. A large one-time purchase does not raise the size by itself, so its credit stays in your account until you use it. A prompt's cost never decides how much gets converted; it only decides whether a conversion is needed. If a single request's worst-case hold is larger than what the wallet plus one token of your size can cover, the request is refused rather than minting a custom-sized token.
- **Background buffering ahead of need.** While the desktop app or headless owner is running, a background loop wakes at random intervals (between 10 and 50 minutes, unrelated to when you chat) and checks whether your wallet still has one full token's worth of credit spendable past the next day. If it has less — and you have actually used the app within the past four weeks, so idle accounts don't mint tokens that will expire unused — it converts tokens ahead of time. Under a new epoch's key, it converts **two** tokens of your standard size so that spending two tokens together ([Draining small leftovers](#draining-small-leftovers)) looks completely ordinary for every active user, not just heavy ones. So it stops adding tokens once you hold three tokens' worth that will last past the next day. In the last day of an epoch it waits for the next key, whose tokens last longer, unless your wallet is nearly empty. Oldest tokens are always spent first, so freshly buffered tokens sit untouched until your normal usage naturally reaches them. If you use more than one Eidola gateway, each has a loop of its own with times of its own, so no gateway's view of when your app converts or recovers says anything about when another's does.
- **First credit, converted when it arrives.** When your app sees credit on an account that has never converted any, the same loop converts two $1 tokens right away (one if there is less than $2), whatever you bought and before you have sent anything. Your first message can then be paid from a token converted when your credit arrived, not when you pressed send. Converted credit can't be refunded and expires with its key, so up to $2 of a first purchase takes on both limits before you use it.

All four sizes are issued under the same key, and a spend does not show its token's size or balance, so a request that a $1 token could pay is as anonymous from an $8 token as from a $1 one. The limit on how much your app lets a model write is also the same whatever your account's size ([Output ceilings](#output-ceilings-and-automatic-continuation)).

**The trade-off.** To keep a buffer, the loop has to ask the account service about your account ([Known gaps](gaps.md#background-balance-checks)). A request too large for $1 tokens can only come from an account that converted more, so it hides among fewer people. The account service sees the size of every token you convert, and your app has to take its word for the facts the rule uses ([Known gaps](gaps.md#token-sizes-and-the-account-service)).

**What remains.** If your wallet cannot cover a request — for example, on a fresh install or after a long break — your app falls back to converting one token of your standard size just in time and spending it right away. That first spend after a just-in-time conversion can be paired with its issuance by timing ([Known gaps](gaps.md#just-in-time-issuance-timing)). Subsequent spends from that token's change are unlinkable again.

**Terms changes.** A new version of the terms of service or privacy policy may name a date from which existing accounts must accept it; one that names none must be accepted at once. While your account has not accepted a version it must, the account service refuses new conversions; tokens you already hold keep working. Your app learns this from a balance read or a refused conversion and then stops asking: a request your wallet cannot pay is refused at once, without contacting the account service, and the background loop reads your account's standing at its usual random times in place of converting. Accepting the terms resumes both.

### Draining small leftovers

**The problem.** Every token starts at its full size and shrinks as you use it. Eventually you end up with a token holding, say, $0.04 — too small to cover the upfront hold for your next prompt. If a request can only take one token, that $0.04 is stranded until the key expires. Yet merging small tokens into a fresh token on a special server endpoint would reveal the exact combined amount (a unique, recognizable value) and require minting outside the standard protocol.

**How Eidola solves it.** A single request can present **up to two tokens** at once:

- Your app sorts spendable tokens oldest-key-first, smallest-balance-first. If the first token covers the request's hold, it pays alone.
- If the first token is too small, your app **drains** it completely (offering its entire remaining balance) and **fills** the remainder of the hold from the next token that can cover it.
- The gateway verifies both tokens, records both nullifiers together, and consumes the final charge in order (from the first token first, returning unused change to the second). Each token's refund stays strictly under its own issuer key, so no value ever leaks into a different epoch.

**The trade-off.** Presenting two tokens together tells the gateway they came from the same client (which is why background buffering issues two tokens per key, keeping two-token spends inside the same anonymity set). Draining a token also reveals that token's exact remaining balance to the gateway's measured enclave code for the duration of that request. Because the gateway never logs or stores spend amounts or refund amounts outside enclave memory, nothing persists that could reconstruct a token's history — meaning privacy for drained balances rests on the measured enclave code rather than the cryptography alone ([Known gaps](gaps.md#drained-balances-visible-to-measured-code)).

## Pricing without revealing history

An account-based service can run your prompt first and bill your account after it sees how long the answer was. An anonymous service cannot — there is no account to bill afterward. Every cost has to be paid up front, without leaking anything about your history or anyone else's.

### Upfront holds and the request fee

**The problem.** Before a model runs, nobody knows how many words it will write — or even the exact token count of your prompt until the inference engine tokenizes it. Meanwhile, because the server cannot ban abusive users, any error or refusal that costs the client *nothing* becomes a free denial-of-service weapon: an attacker could replay valid proofs against invalid requests endlessly, forcing the gateway to run expensive zero-knowledge verifications and database writes for free.

**How Eidola solves it.**

- **Shared pricing contract.** Both your app and the gateway compute the worst-case cost of a request using the same deterministic formula over the request bytes and its output limit. Your app presents a hold equal to that exact worst-case cost, so work can never go unpaid and a client cannot choose an arbitrary hold amount that might distinguish it.
- **Settle on actual usage.** Once the engine answers, the gateway charges only for the actual tokens used (clamped to the hold) and returns the rest as change inside the refund token.
- **Fixed request fee.** Every request whose credentials are accepted pays a tiny fixed fee (**$0.001**), even if the request is later refused or fails before the engine produces text (an unknown model, a cache miss, no engine available). That fee makes spam economically costly without ever needing an account identity to rate-limit. The gateway's model list says whether each model has an engine taking traffic, and Eidola's app refuses a request for a model listed as unavailable itself, before spending anything. The list answers for one moment, so a request can still find no engine when it arrives and pay the fee. The local inference proxy reuses a list it read for a tool's cached conversation for that conversation's next requests, for less than a minute; a request priced or pinned by a list the gateway has since changed (a new price, a moved tag, a model gone unavailable) is refused and pays the fee once, is never sent again, and the conversation's next request reads the list afresh. A request the gateway can judge from its body alone (a member its request type does not take, a value its models do not serve, or a conversation its model's format cannot render) is refused before any spend proof is checked, so it pays nothing and costs the gateway no proof check; Eidola's app makes the same checks itself before it spends.
- **Every spend pays something.** A spend must pay at least one credit. One that pays nothing would have the gateway check, record and sign for free, so it is refused before its proof is checked, whether it arrives with a request or through refund recovery.
- **Bounded checking.** Checking a spend proof is real work that happens before anything is paid, so the gateway checks only a fixed number at once, on threads apart from the ones serving answers, lets only a few more wait briefly, and refuses the rest. For a refused request no proof is checked, and nothing about its spend is read or recorded. Your app treats it like any other request that may have arrived and recovers its spend, paying the request fee (above). Signing the refund of a spend already recorded shares those threads but is never refused, and goes ahead of every unchecked proof waiting, so a flood of unpaid requests cannot hold back the change owed on a paid one. Signing a new token, and the account service's check of a conversion request before it debits, are bounded the same way: a conversion refused for load stays pending in your app, which asks again without being debited twice.

### Prompt-length tiers

A model can publish up to two prompt-length thresholds with replacement prompt, cached-prompt and completion rates. Thresholds are in real prompt tokens, as counted by the engine. The last inclusive threshold reached replaces all three rates for the whole request. These are whole-request prices, not marginal bands. In the current catalog, Qwen4-35B-A3B declares two tiers, from 131,072 and from 524,288 prompt tokens; the other models declare none.

Both your app and the gateway compute the hold from the same request-fixed upper bound: the shared byte contract's chargeable prompt count (its items, among them reasoning and tool calls, and its tools; what each counts is in `eidola_common::items`), capped at the model's published context length, or, when the request declares a cached prefix, its cached tokens plus its new-token budget, which the gateway refuses if it passes the context length. An answer can be sent back with the lengths of the tokens it was generated in; its text is then counted by its bytes or by the number of those tokens, whichever is more. The byte contract over-counts tokens, and no engine computes a prompt longer than its model's context, so the cap keeps a long prompt payable without lowering any charge. They price the full bound and maximum output at the base rates and at each tier whose threshold is at or below that bound, then hold the largest result. Each candidate includes the request fee and rounds each token term up separately to whole credits. Rates from different tiers are never combined. This also covers tiers with decreasing rates.

At settlement, the engine's reported prompt count, capped at that bound, selects the tier. The gateway charges prompt and completion usage within the request's limits at those rates, with the same rounding, and refunds the unused hold. For example, a 100,000-token prompt whose byte bound exceeds 262,145 is held for a reachable tier at 262,145 but settles at the base rates. Neither the hold nor settlement uses the engine's cache-hit count, nor its count of reasoning tokens, which are completion tokens and charged as such. The output-ceiling ladder considers every reachable schedule using only public prices and request inputs.

If an admitted stream ends early, the gateway uses the latest reported counts, including output queued toward a disconnected client. Before any usage report arrives, it charges the largest prompt-only candidate, with no completion charge. A completed response without usage retains the whole hold. An explicit refusal before work costs only the request fee; a dispatch deadline does too for an unadmitted cached declaration, but retains the hold for an ordinary request whose work may have started. A gateway that is shutting down records no new spend and gives the requests it still serves a few seconds to finish. It then ends each one and settles it as if it had reached its deadline. A gateway crash, or a settlement still unwritten when a shutdown runs out of time, leaves the provisional full-hold charge. Every settlement is capped by the hold.

### Declared prefix caching

**The problem.** In a multi-turn conversation, each new turn re-sends the whole conversation so far. Reusing the inference engine's cached computation from the previous turn makes long conversations dramatically faster and cheaper.

But ordinary "automatic cache discounts" break anonymous billing in two ways:

1. **Information leak.** If the gateway discounts your bill whenever the engine happens to find a cache hit, the refund amount reveals whether that prompt prefix was already in memory — leaking state about previous requests (or, in a shared cache, other users' requests).
2. **Broken upfront holds.** A post-hoc discount doesn't lower the upfront hold required to send the request, so long conversations would still hit the single-token hold ceiling.

**How Eidola solves it.** A request's price **never** depends on what an engine happens to have in its cache — only on what your app **declares** up front:

- Because your app tracks its own conversation turns under its rotated [prefix-cache key](architecture.md#what-stays-on-your-device), it knows what the previous turn left cached. On the next turn, it explicitly declares how many leading tokens are already cached and a tight token budget for the new text appended after them.
- Both your app and the gateway price the declared cached tokens at the cached rate and the new tokens at the prompt rate. The hold covers each schedule reachable within cached tokens plus the new-token budget. The final bill selects rates from the engine's reported total prompt length within that bound; only the reported new tokens are charged, while the declared cached tokens remain fixed.
- Before computing anything, the inference engine checks whether both statements are true (the prefix is actually cached under that key, and the remaining prompt fits the declared budget). If either fails — say, because the engine restarted or evicted the entry under memory pressure — the engine refuses the request immediately before doing compute. The gateway refunds everything except the $0.001 request fee.
- Your app settles the refund, clears its memory of what was cached, and automatically resends the request once without a cache declaration. Crucially, **that uncached retry never triggers a new account conversion** — it pays only from tokens already in your wallet, or stops and asks you to retry. Otherwise, someone who could restart an engine could force users with long conversations to convert account credits on cue, creating a timing correlation.

### Output ceilings and automatic continuation

**The problem.** Modern reasoning models can output tens of thousands of tokens in a single response. Nobody knows beforehand how long an answer will be, so your app has to choose a limit and hold the credit for all of it. A low limit cuts answers short, sometimes partway through a tool call. A high one sets aside much more credit than most answers use. And letting your app pick the limit based on how much money is left in your wallet would leak your wallet balance to the server.

**How Eidola solves it.** The app uses the model's published limits, prices and the request itself to choose the output ceiling. Your wallet balance and spending settings never determine the ceiling sent to the server.

Every request asks for the model's full output limit, unless holding credit for that would take more than $1, the smallest standard token. Then the app steps down a public ladder of limits, which starts at 8,192 tokens and doubles up to the model's maximum, until the hold fits or it reaches the lowest rung. It uses $1 for everyone, whatever size of token the account converts. A model with a lower maximum always uses that lower limit. The usual spending checks still apply.

The credit an answer doesn't use comes back when the request settles. Until then it is set aside, so once your account has no more credit to convert, a nearly empty wallet can be refused a request that a lower limit would have let it pay for. The engine still caps output at the remaining context. If the answer reaches the model's own limit, or the engine says it cannot be resumed exactly, the app keeps it and marks it as cut off.

When a model reaches a rung below its maximum and the engine confirms the answer can resume exactly, the app continues it under the same prefix-cache key. It declares the original prompt as cached when eligible and joins the output into one answer. If a continuation fails or runs out of funds, the app keeps the answer so far and offers to continue later when possible.

Long answers that need multiple requests produce sequential database writes and can cross request size buckets. See [Known gaps](gaps.md#database-spend-timing).

## Surviving crashes and dropped connections

Real networks drop packets, laptops go to sleep mid-stream, and servers occasionally restart. With ordinary accounts, retrying is trivial. With anonymous cash, a naive retry either charges you twice or destroys the entire balance left on your token.

### Idempotent issuance

**The problem.** Suppose your app asks to convert $1.00 from your account into a blind-signed token, and your Wi-Fi drops before the response arrives. Was your account debited or not? If your app simply sends a fresh request, you could be debited twice. If it gives up, your $1.00 vanishes.

**How Eidola solves it.** Before sending an issuance request, your app saves its blind secrets, the exact request payload, and a random **idempotency key** to disk. At the account service, debiting your account and recording that exact request happen inside one locked database transaction keyed by that idempotency key.

If a response is lost, your app waits a short interval and asks again with the exact same request and idempotency key — never converting a new token while an earlier conversion is unresolved. If the account service already debited you, it re-issues an authorization for the recorded request without charging you a second time, and your app sends that authorization to the gateway. Re-presenting an authorization is harmless: it is bound to your blinded request, which already fixes the token's serial number, so the gateway can only sign the exact same token — and a token can only be spent once. This costs zero privacy: issuance already happens on the linked account surface, and the account service stores only the issuer key, the amount, and a digest of the blinded request, so keeping that record until the key expires reveals nothing about when or where the token is later spent.

### Sealed refunds and crash recovery

**The problem.** Now imagine the much scarier failure: your app spends a $1.00 token on a $0.05 prompt, the gateway records the nullifier (so the old token is permanently spent), and then your connection drops — or the gateway crashes mid-answer — before you receive the $0.95 change token.

Without recovery, a single dropped connection would wipe out the token's *entire* remaining balance, not just the prompt's cost. Yet if the gateway simply saved the plain refund in the database so you could come back and fetch it later, anyone with read access to the database would see the exact refund amount for every spend — leaking how long every prompt and answer was and making it possible to reconstruct the chain of spends.

**How Eidola solves it.** Three mechanisms work together so a dropped connection loses nothing and a gateway crash loses at most the single request's hold:

1. **Client-keyed sealed refunds.** With every spend, your app sends a one-time **refund recovery key** derived from secret state it already holds locally. Inside the enclave, the gateway encrypts the stored refund under that key and never logs or persists the key itself. The database stores only a fixed-length ciphertext that neither PlanetScale nor Eidola can open — even with all server secrets. When your app comes back to recover a lost refund, it presents the original spend proof and recovery key to unlock it.
2. **Provisional refunds written atomically with the nullifier.** When the gateway records a spend's nullifier before serving the request, it writes a *provisional* sealed refund (returning your untouched remainder, minus the hold) in the exact same database write, while tracking the active request in enclave memory. When the request finishes, the final sealed refund (returning the unused part of the hold too) atomically overwrites the provisional one. If your connection drops while the request is still running, recovery tells your app the refund is still provisional so it waits; once the request finishes — or immediately if the gateway crashed and restarted — recovery hands back the final word. Because both provisional and final refunds map to the same successor serial number, a client can never double-spend by redeeming both.
3. **Always-streamed settlement.** Every chat answer is streamed from the engine to the gateway and from the gateway to your app. If you close the app, lose your connection, or hit an engine failure partway through an answer, the gateway cancels the engine immediately and settles your bill using the latest counts it received, including queued output. Disconnecting does not erase reported usage. Before any count arrives, an admitted stream pays the prompt-only fallback described above.

*(What still cannot be recovered: if the gateway process itself crashes between recording a nullifier and settling the request, or is stopped before the settlement is written, the provisional refund becomes final and you recover the rest of your token minus that one request's hold; see [Known gaps](gaps.md#expiring-tokens-and-mid-spend-crashes).)*

### Going on with an answer whose connection dropped

**The problem.** A long answer can lose its connection halfway. You have read that part and paid for it, and starting over would charge you for it again. But a request the app makes by itself spends your credit without asking you, and somebody who can cut your connection could use it to choose the moment your app acts.

**How Eidola solves it.** The app keeps the text that arrived and asks the model to go on from its end. These rules limit what that can cost or reveal:

- **The lost request settles first.** While the gateway still calls its refund provisional, the app spends nothing. If the refund isn't final after 90 seconds, the app stops trying.
- **Only tokens you already hold are spent.** Going on never converts account credit, even when there is plenty.
- **A turn goes on at most three times**, whatever happens in between, and an attempt that adds no text is the last. Each one is an ordinary request: it holds its worst case and pays the request fee and its prompt, at the cached price where the app can declare it.
- **Ten minutes after the last text arrived, the app doesn't go on by itself.** A laptop that slept through an answer wakes up to what had arrived.
- **Nothing is built on text that can't be resumed exactly.** The stream says when an answer can no longer be resumed, and the app drops what came after that point.

When the app stops, it keeps the answer so far, marks it as cut off and offers to continue it when possible. An answer you asked to have rewritten is never replaced by one that a lost connection cut off, unless the new one had already reached an output limit, and then only up to there.

If the end of the answer had arrived and only the refund was lost, the answer is complete, and the app only recovers the refund.

### A request that never left

**The problem.** Sometimes a request fails before it leaves your device at all: Tor cannot build a circuit, a SOCKS proxy cannot be reached, the connection cannot be opened, or the server fails attestation. Recovery would treat the spend as a request that never arrived and charge you the request fee, for a request that was never made.

**How Eidola solves it.** Your app writes a request only once its connection is open and attested, so it knows for certain when a failure happened before any byte was sent. In that case it simply releases the hold: the token is spendable again with its whole balance, and nothing is asked of the gateway. No server saw the spend proof, so the token's next spend is, as far as any server can tell, its first. Every other failed request goes through recovery, because it may have arrived.

### When a key expires

**The problem.** Nullifiers cannot be kept in the database forever, and purchased credits carry their own legal expiry (a billing period for subscriptions, one year for one-time purchases). If change from a spend were signed under *today's* newest key instead of the spent token's key, someone could keep value alive indefinitely by spending one tiny fraction of a cent every week.

**How Eidola solves it.** Every refund is always signed under the **same key** as the token it replaced. Every token therefore lives for at least five weeks (and up to ten if minted early in its epoch) and stops being accepted at its key's hard deadline. The gateway keeps each key for one extra hour solely to finish in-flight settlements and refund recoveries, then prunes all of that key's nullifiers once nothing under it can ever be spent again.

**The trade-off.** Any unspent change still sitting inside a token when its key expires is lost. Unlinkable rollover — exchanging expiring value for a token under a newer key without linking the two — requires its own privacy design and is not implemented. Small standard sizes, oldest-first spending, two-token draining, and pausing background buffering for inactive accounts keep the amount at risk small ([Known gaps](gaps.md#expiring-tokens-and-mid-spend-crashes)). Your app shows how much of your wallet must be spent by each key's deadline, including change still settling, warns you a week before a meaningful amount reaches one, and shows what has already expired unspent. It works this out from its own records alone: nothing about it is sent anywhere, and it changes nothing about when or how credits are converted or spent.

## What lives outside the enclave

Even when the gateway runs inside a hardware-attested enclave, it has to coordinate with pieces outside the enclave: the shared database, the account service, billing processes, telemetry, and your own device.

### What the database may hold

Our Postgres database runs outside the enclave (hosted on PlanetScale) and is treated as adversarial — we assume its host or anyone holding its credentials could inspect live queries, backups, or replication logs.

Because Postgres is the one place both sides of Eidola touch, the schema keeps them strictly apart:

| Surface | What Postgres stores | What it never stores |
| --- | --- | --- |
| **Account & billing** | Random account ID, hashed secret, Stripe customer reference, terms acceptances, credit ledger (purchases; conversions with amounts, times, and a digest of each blinded request), queued billing jobs, encrypted issuer keys | Prompts, answers, models used, or which spend came from which conversion |
| **Inference spends** | Issuer key ID, spent nullifier, fixed-length client-encrypted refund | Account ID, cost, refund amount, model, prompt content, or timestamp column |

**What the database can still observe.** Even without a timestamp column, a live database observer (or replication log) sees *when* each spend row is inserted (request start) and updated (request end), and sees when two nullifier rows commit in the same transaction for a two-token spend. That exposes request durations and bursts of follow-up turns, never amounts or content ([Known gaps](gaps.md#database-spend-timing)).

**Separation from billing operations.** The account service and a separate billing worker share the database to manage accounts and handle Stripe purchases, refunds, chargebacks, and account closures ([Architecture](architecture.md#the-account-service)). They touch only the account side and never read or write anonymous spend records — once account balance has been converted into anonymous tokens, nothing in billing, support, or Stripe can identify, trace, or recall those tokens.

### Your local wallet

Your device is the one place where your account, your anonymous tokens, your in-flight spend recovery keys, and your conversation history are meant to live together. Your app takes spends one at a time inside a local lock (one per gateway) so concurrent requests never accidentally spend the same token twice (a request waiting for change to come back waits outside it, and chooses its tokens afresh when it comes back in), and persists every pre-issuance and pre-spend recovery record to durable storage *before* a single byte leaves your device. Tokens are kept per gateway: your app spends at a gateway only tokens that gateway issued, recovers a refund or a lost issuance only from the gateway it belongs to, and never shows one gateway another's token. Removing a gateway that still holds your account or tokens has to be asked for explicitly; they stay on your device, nothing is sent to that gateway, and restoring it brings them back with the configuration they were made under.

That local database is yours alone — it is never uploaded or included in telemetry. On macOS and Linux the app keeps the folder it lives in, and the database's own files, readable and writable by your user account only, so another account on the same computer cannot read it; beyond that, its protection is the security of your own device ([Privacy guarantees §8.1](privacy-guarantees.md#8-bounded-claims-what-this-document-does-not-promise)).
