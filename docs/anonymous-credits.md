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

**The problem.** Every token is signed by an issuer key, and every spend names which key signed it. A token is therefore only indistinguishable from other tokens issued under the *same* key and domain separator.

If a server — or a compromised database, or a legally compelled operator — wanted to single out one user, it could mint a special key just for that account, rotate keys right before and after that user converted credits, or ask the database to extend an old expired key whose nullifiers had already been deleted.

**How Eidola solves it.** Issuer keys follow a strict, **public calendar** that anyone can verify with simple arithmetic:

- Every epoch is exactly 35 days, and begins at 00:00 UTC on every fifth Thursday, counted from the Unix epoch.
- There is **one key per epoch** — never two keys issuing at once, and never a per-user or per-region key.
- Each key issues new tokens during its 35-day epoch, and remains spendable for one additional 35-day grace epoch after issuance ends. That overlap ensures a token minted near the end of an epoch still has 35 days to be spent, and decouples *when* you convert credits from *when* you spend them.
- Before being sent to the database, each issuer private key is encrypted with its exact validity dates authenticated into the ciphertext, so the database cannot silently edit a key's window or resurrect an expired key.
- **Your app enforces the calendar itself.** Every time it fetches the gateway's key list, it checks that every key matches the public calendar to the exact second, that each epoch has at most one key, and that the key matches the one it first saw for that epoch (including the upcoming epoch's key, published a full epoch in advance). If a gateway ever offers an off-calendar key or a second key for a seen epoch, your app refuses it — existing tokens keep working, and no new credit is converted until the listing is honest again.

**Why 35 days.** Both windows have a job to do. A 35-day issuance window is wide enough that nearly everyone who uses Eidola regularly ends up sharing each key. A 35-day grace window is longer than any calendar month — so even a token minted on the last day of an epoch outlives a monthly billing period — without sitting around so long that light users skip future epochs altogether.

**The trade-off.** Longer epochs come with two costs. First, there is **no emergency key rotation** within a release: your app cannot tell a replacement key minted for an honest emergency from one minted to single you out. If a key ever has to be withdrawn, the honest response is to issue no replacement and pause new conversions until the next epoch begins (up to 35 days). Already-issued tokens can keep spending — unless the key itself leaked, in which case the gateway must refuse every token under it because it cannot tell real tokens from forged ones (we could see how much each account converted under that key, but never how much remained unspent). The only faster way to resume conversions is a new public release with a new domain separator, which invalidates every existing token. Second, a key stays accepted for up to ten weeks, giving an undiscovered key leak a longer window to forge tokens — a financial loss to Eidola, never a privacy loss for you. Two remaining edges are disclosed in [Known gaps](gaps.md): a brand-new install, or an app just updated to a new domain separator, has no prior history to check its [first sight of an issuer key](gaps.md#first-sight-of-an-issuer-key), and when few people are active the [anonymity set itself is smaller](gaps.md#anonymity-set-size).

### Fixed denominations and buffering ahead

**The problem.** Even when everyone shares one key, two easy mistakes can still link an account to a prompt:

- **Amount correlation.** When you convert credits to anonymous tokens, the account service and the gateway see the exact amount. If your app converted $0.374 right before sending a prompt whose upfront hold was $0.374, matching the conversion to the spend would be trivial.
- **Timing correlation.** Conversions happen on the linked account surface; spends happen on the unlinked inference surface. If your app always converted a token one second before spending it, anyone watching the gateway or database could pair the two events by timestamp.

**How Eidola solves it.** Your app breaks both links with three simple rules:

- **Standard sizes, never tied to a prompt.** Automatic conversions always pick one of four public amounts — **$1, $2, $4, or $8** (or your remaining balance if you have less than $1 left when converting just in time). Which rung you get follows a public rule based only on facts the account service already knows: the largest rung that stays within a quarter of your monthly funds (the larger of your 30-day subscription grant and what you converted in the past 30 days) and half your available balance, with a floor of $1. A large one-time top-up doesn't bump your size on its own, so unused credit stays in your account until you actually spend at a higher pace. A prompt's cost never decides how much gets converted — only whether a conversion is needed. If a single request's worst-case hold exceeds what your wallet plus one token of your size can cover, it is refused rather than minting a custom-sized token.
- **Background buffering ahead of need.** While the desktop app or headless owner is running, a background loop wakes at random intervals (between 10 and 50 minutes, unrelated to when you chat) and checks whether your wallet still holds at least one full token's worth of credit spendable past the next day. If it has less — and you have used the app within the past four weeks, so idle accounts don't mint tokens that will expire unused — it converts ahead of time. Under a new epoch's key it mints **two** tokens of your standard size (up to a cap of three tokens' worth), so spending two tokens together ([Draining small leftovers](#draining-small-leftovers)) looks ordinary for every active user, not just heavy ones. Near the end of an epoch it waits for the next key's longer-lived tokens unless your wallet is nearly empty, and oldest tokens always spend first so freshly buffered ones wait until normal use reaches them. If you configure more than one Eidola gateway, each runs its own loop on its own random schedule, so one gateway's conversion or recovery timing reveals nothing about another's.
- **First credit converted on arrival.** When a running app sees credit on an account that has never converted any, the background loop converts two $1 tokens right away (or one if your balance is under $2), before you send anything. That way your very first message can be paid from a token minted when your credit arrived rather than when you pressed send. Because converted credit is non-refundable and expires with its key, up to $2 of a first purchase takes on those limits before you use it.

All four sizes share the same issuer key, and a spend never reveals its token's size or balance — so a request that fits inside a $1 token is just as anonymous paid from an $8 token as from a $1 one. Your app also sets the same output limit regardless of your token size ([Output ceilings](#output-ceilings-and-automatic-continuation)).

**The trade-off.** Keeping a buffer ready means the background loop has to check in with the account service periodically ([Known gaps](gaps.md#background-balance-checks)). Requests too large for $1 tokens can only come from accounts that converted larger sizes, narrowing the crowd they hide in, and because the account service is unattested, your app has to take its word for the balance facts the sizing rule uses ([Known gaps](gaps.md#token-sizes-and-the-account-service)).

**What remains.** If your wallet cannot cover a request — for example, on a fresh install or after a long break — your app falls back to converting one token of your standard size just in time and spending it right away. That first spend after a just-in-time conversion can be paired with its issuance by timing ([Known gaps](gaps.md#just-in-time-issuance-timing)). Subsequent spends from that token's change are unlinkable again.

**Terms changes.** When the terms of service or privacy policy change, the new version takes effect either right away or on a set date. Until you accept it, the account service stops new conversions while tokens already in your wallet keep working. Once your app sees that, it stops asking to convert — any request your wallet cannot cover is refused locally without contacting the account service, while the background loop keeps checking your account status on its usual random schedule until you accept.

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
- **Fixed request fee.** Every request whose credentials are accepted pays a tiny fixed fee (**$0.001**), even if the request is later refused or fails before the engine produces text (an unknown model, a cache miss, or no engine available). That fee makes spam economically costly without ever needing an account identity to rate-limit. If a request is clearly invalid on its own — unknown fields, unsupported settings, or a conversation the model's format cannot render — the gateway refuses it before checking any spend proof, so it costs nothing on either side. Your app runs those same checks locally before spending, and also refuses models listed as unavailable. Because the model list is only a snapshot (and the local inference proxy reuses it for under a minute across a tool's cached conversation), a price, tag, or engine's availability can still change before a request arrives; when that happens, the request pays the fee once, isn't retried automatically, and the next request fetches a fresh list.
- **Every spend pays something.** A spend has to charge at least one credit. A zero-credit spend would make the gateway verify a proof, write to the database, and sign a refund for free, so it is refused before its proof is checked — whether it arrives with a request or through refund recovery.
- **Bounded verification.** Checking a spend proof takes real CPU work before anyone has paid, so an attacker can't be allowed to flood the gateway with unchecked proofs. The gateway verifies only a fixed number at a time on threads separate from the ones streaming answers, lets only a few wait briefly, and refuses the rest without checking or recording their spends. Your app treats a refusal like any uncertain failure and recovers its token (paying the request fee). Signing refunds for spends already recorded shares those threads, is never refused, and jumps ahead of unchecked proofs — so a flood of unpaid traffic cannot hold up your change. Signing new tokens, and the account service's check before debiting an account, are bounded the same way: a conversion turned away under load simply stays pending in your app and retries without debiting you twice.

### Prompt-length tiers

**The problem.** Long prompts take disproportionately more memory and compute, so some models charge different rates once a prompt passes a token-length threshold. Before the engine actually tokenizes your prompt, though, neither your app nor the gateway knows the exact token count — which makes computing a worst-case upfront hold trickier when the rate itself could jump at a threshold.

**How Eidola solves it.** A model can publish up to two prompt-length thresholds, where reaching a threshold replaces the prompt, cached-prompt, and completion rates for the whole request (whole-request pricing, not marginal bands):

- **Conservative worst-case hold.** Both your app and the gateway compute the same request-fixed upper bound on prompt tokens: the byte-based estimate of your prompt and tools (capped at the model's context length so long prompts stay payable), or — when declaring a cached prefix — the declared cached tokens plus the new-token budget. They price that bound plus the output limit at the base rates and at every tier whose threshold the bound could reach, then hold the largest result (rounding each token term up to whole credits, and never mixing rates across tiers).
- **Fair settlement on real tokens.** Once the engine tokenizes the prompt, its actual prompt token count (capped at that bound) picks the tier. The gateway charges actual prompt and completion usage — including reasoning tokens — at that tier's rates and refunds the unused hold. So a prompt whose conservative byte estimate crossed a threshold still settles at the lower tier if its real token count stays below it. Neither the hold nor settlement ever looks at the engine's actual cache hits.
- **Early endings and shutdowns.** If an active stream ends early, the gateway settles using the latest usage counts reported so far (including output already queued for a disconnected client), or charges the largest prompt-only tier if no usage arrived yet. Refusals before compute starts pay only the request fee; a gateway shutting down gracefully stops accepting new spends, gives in-flight requests a few seconds to finish, and settles any still running. A sudden crash — or a shutdown that runs out of time — leaves the provisional full-hold charge. Every settlement is capped at the hold.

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

**The problem.** Modern reasoning models can output tens of thousands of tokens in a single response. Because nobody knows beforehand how long an answer will run, your app has to pick a limit and hold credit for all of it up front. Too low, and answers get cut off — sometimes partway through a tool call; too high, and a short reply locks up a large hold. Yet letting your app lower the limit based on what is left in your wallet would leak your wallet balance to the server.

**How Eidola solves it.** Your app picks each request's output ceiling solely from the model's published limits, prices, and the request itself — never from your wallet balance, your token size, or your spending settings:

- **Full limit by default, capped at $1 for everyone.** Every request asks for the model's full output limit unless the upfront hold would exceed **$1** (the smallest standard token). When it would, your app steps down a public ladder — starting at 8,192 tokens and doubling up to the model's maximum — until the hold fits or hits the lowest rung. Every account uses that same $1 cap regardless of whether it converts $1 or $8 tokens, so output limits never hint at your account's size.
- **Automatic continuation when stepped down.** If the model hits a rung below its maximum and the engine confirms the answer can resume cleanly, your app continues it under the same prefix-cache key (declaring the original prompt as cached when eligible) and stitches the output into one answer. That includes an answer cut off partway through a tool call, where the model can pick the call up again: no tool runs until the whole answer is over, so each call runs once. If a continuation fails or runs out of credit, your app keeps what arrived so far and offers to continue later where possible. If an answer hits the model's own limit — or the engine reports it cannot be resumed cleanly — your app keeps it and marks it as cut off.

Unused credit always returns when the request settles, and the engine caps output at the remaining context. While a request is in flight, though, the hold stays set aside — so once your account has nothing left to convert, a nearly empty wallet can be refused a request a lower limit would have let through.

**The trade-off.** Long answers split across several continuations produce back-to-back database writes and can cross request size buckets ([Known gaps](gaps.md#database-spend-timing)).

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

**The problem.** Nullifiers cannot be kept in the database forever, and purchased credits carry their own legal expiry (a billing period for subscriptions, one year for one-time purchases). If change from a spend were signed under *today's* newest key instead of the spent token's key, someone could keep value alive indefinitely by spending a fraction of a cent each epoch.

**How Eidola solves it.** Every refund is signed under the **same key** as the token it replaced. Every token therefore lives for at least five weeks (and up to ten if minted early in its epoch) and stops being accepted at its key's hard deadline. The gateway keeps each key for one extra hour solely to finish in-flight settlements and refund recoveries, then prunes all of that key's nullifiers once nothing under it can ever be spent again.

**The trade-off.** Any unspent change still sitting inside a token when its key expires is lost. Unlinkable rollover — exchanging expiring value for a token under a newer key without linking the two — requires its own privacy design and is not implemented. Small standard sizes, oldest-first spending, two-token draining, and pausing background buffering for inactive accounts keep the amount at risk small ([Known gaps](gaps.md#expiring-tokens-and-mid-spend-crashes)). Your app also shows how much of your wallet is due to expire by each deadline (including change still settling), warns you a week before a meaningful amount lapses, and records anything that expired unspent — all computed locally, without contacting the server or changing when credits are converted or spent.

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

Your device is the one place where your account, your anonymous tokens, your in-flight spend recovery keys, and your conversation history are meant to live together. Your app takes spends one at a time per gateway behind a local lock so concurrent requests never accidentally spend the same token twice — if a request is waiting for change to come back, it waits outside the lock and picks fresh tokens when it tries again. Before a single byte leaves your device, every pre-issuance and pre-spend recovery record is saved to durable storage. Each gateway's tokens also stay separate: your app only spends, refunds, or recovers a token with the gateway that issued it. If you remove a gateway that still has an account or tokens, the app asks you to confirm; those local records stay on your device without contacting the gateway, and adding it back restores them with their original configuration.

That local database is yours alone — it is never uploaded or included in telemetry. On macOS and Linux, the app limits the database folder and its files to your user account so other accounts on the same computer cannot read them; beyond that, its protection rests on the security of your own device ([Privacy guarantees §8.1](privacy-guarantees.md#8-bounded-claims-what-this-document-does-not-promise)).
