# State & async — the Eidola doctrine

How application state is owned, shared, mutated, and synchronized across the GUI and app-core. This is the contract for all state-touching code; `crates/eidola-gui/AGENTS.md` and the top-level `AGENTS.md` link here rather than restating it.

## Principles

1. **The entity graph is the application; views are disposable lenses.** Domain state lives in long-lived gpui entities. A window closing must never destroy domain state; a window opening must never need to re-derive it. Two views of the same thing observe the same entity — sync between them is structural, not a feature.
2. **The database is durable truth; stores are its in-memory projection.** Views never own domain data and never copy it into view fields. If a view field duplicates something queryable, it's a bug waiting for a second window.
3. **Tasks are values; cancellation is drop.** In-flight async work is a `Task` stored in a field on the entity that owns the operation. Replacing the field cancels the predecessor; dropping the entity (or window) cancels everything it owned. `.detach()` is forbidden for domain work — it is permitted only for app-lifetime work spawned once at startup, with a comment justifying why nothing ever needs to cancel it.
4. **No shared busy flags, ever.** "In flight" is the presence of a task field or a `Loading` state on the specific operation. A request must never be silently dropped because an unrelated request is running — that class of bug (wave-2's missing model list) is the reason this doctrine exists.
5. **Every write emits.** All durable writes go through app-core, and app-core announces each commit on the invalidation bus. Reads subscribe. Nothing polls its own database, and nothing assumes it is the only writer.
6. **Honest state machines.** The product rule "no fake states" applies internally: every spinner maps to a live task, every "stale" marker to a received invalidation, every error to a typed `AppError`. State enums over boolean soup.

## The pieces

### Loadable — the universal async cell

```rust
enum Loadable<T> {
    /// Never requested. Render nothing or a quiet placeholder.
    NotLoaded,
    /// A real request is in flight (initial load). `Task` lives in a
    /// sibling field on the store, not here — Loadable stays cloneable.
    Loading,
    /// Data present. `stale` means an invalidation arrived after this
    /// snapshot; a refresh task may already be replacing it.
    Loaded { value: T, stale: bool },
    /// The last attempt failed; `value` may retain the previous snapshot
    /// so the UI can show old-data-plus-error instead of a blank page.
    Failed { error: AppError, prior: Option<T> },
}
```

Stores expose `Loadable<T>` snapshots; views match on it exhaustively. A refresh over existing data keeps `Loaded { stale: true }` visible rather than flashing through `Loading` — re-fetches must never blank a page.

**A view must render `Failed`, not just `Loading`/value — "Failed is not empty."** A failed *initial* load (`Failed { prior: None }`) whose `list()` returns an empty slice must **not** read as a plausible-empty surface with live controls (an empty roster with a live Add, an empty registry that reads as "Default missing") — that hides a real error behind a normal-looking UI, and any load-once cell (`ensure`-style, which declines to re-fetch once a `Failed` exists) then stays blank forever with no way back. Render the error **plus an explicit Retry** that re-fetches (the shared `participants::load_error_panel` helper is the house pattern; the inspector's Participants section, the Space Templates pane, the Library and the space window's own transcript all use it). **The rule bites hardest where the failed cell is also what mints the controls**: a space whose initial transcript read fails has no posts *and* no composer, so the page is not merely wrong, it is inert — nothing on it can cause another read. A retry is the only affordance, which is why the surface owes one. A failed *refresh* over existing data (`Failed { prior: Some }`) keeps the stale value shown and adds a quiet retry — never a blank. **The quiet retry is the half most easily skipped**, because the surface looks fine without it: the value is on screen, so the omission costs nothing visible and silently makes the data undated. It is owed even where the surface has other live controls — a *write* is not a way to re-run a *read*, and a reader with nothing to write has no way to ask again at all (the space window's transcript is the worked example: `library.rs`'s "Couldn't refresh — retry" strip is the house wording). Per-operation state (a write's `op_error`) must be **keyed the same way its snapshots are** (per-space for a space-keyed store), or two windows cross-contaminate each other's banners.

### Domain stores (app-global)

One gpui entity per domain, created at startup, held by `AppGlobal`, observed by any view that renders the domain. Each store owns: its `Loadable` snapshots, its in-flight `Task` fields, its subscription to the invalidation bus, and *all* mutations of its domain. Views call store methods; views never call `AppCore` directly.

| Store | Owns | Notes |
|---|---|---|
| `ConfigStore` | `ConfigState` snapshot; set/clear overrides, default model; each Eidola gateway's trust bundle and account, and each direct engine's bundle (whether a token is set, never the token), keyed by backend id | Synchronous reads, write-through; emits `Config`; an engine write's refusal stands under its control (`EngineControl`) |
| `BackendsStore` | the backend registry (configured inference destinations) | Refreshed at launch + on `Backends`; add/enable/remove ops with optimistic list edits, each refusal the typed `AppError` keyed by the control that made it (`BackendOp`) and each refused edit taken back by id before the resolving read |
| `ModelsStore` | per-backend model catalogs (one `Loadable` + fetch slot per fetch-based backend) | Read at launch (the added gateways' first fetches each after an independent random delay); on `Config` / `Backends` only the backends whose route moved (`AppCore::catalog_route`: a gateway's prefix-cache trust domain, the SOCKS pool's digest included for one carried through it) are fetched again, a failed one stands until then or until the reader's Retry in its backend's detail, and a key replaced from this app is announced by `BackendsStore` (`RowWritten`) so that backend alone is; `refresh_backend(id)` re-fetches one — a dead server never blanks another's list (the first window's list comes from here). A direct engine's cell is filled only by the reader's Check (`discover_engine`), generation-guarded, never at launch, by a refresh or by `refresh_backend`, and kept while its route stands |
| `LocalModelsStore` | engine-domain snapshot (the added local models with their files' integrity, downloads and adds in flight, running engines, engine binary, detection folders) + what detection last found | Refreshed at launch + on `LocalModels`; detection only when asked; ops are thin initiating calls — the downloads/engine supervisors are core-owned tasks that survive any window — and each refusal is the typed `AppError` keyed by its control (`LocalOp`: a model row, a transfer, a detected file, the folders) |
| `AccountStore` | per Eidola gateway (cells keyed by backend id): balances, prices, subscription standing, the required-terms snapshot, account lifecycle, checkout | The checkout *poll* is view-owned (see scoping); its result lands here via invalidation. The subscription cell is a live read that persists nothing, so no `Change` ever invalidates it — and the balance moves on a webhook nothing local commits for either, so **both are re-read when the Account pane is selected** (`SettingsView::sync_active_pane` → `AccountView::pane_activated`; the panes are all built at window creation, so construction is not activation) and by the section's own always-offered re-check. **An identity switch clears it**, via `account_identity_changed` (clear + re-read) called on the **commit**, never on the attempt: creating and linking both refuse outright when credentials already exist, so clearing when the request went out blanked the cell for an operation that never happened. Clear *and* refresh together — a bare refresh leaves the previous account's value visible as `Loaded { stale }`, which on a billing surface is the wrong account's answer under the right account's name. The **terms** cell is the same shape for the same reason — public data that nothing on the bus invalidates — so the consent surface asks for it when it opens (`refresh_terms`) and hands the snapshot it rendered straight back to `request_account_create`, which is what keeps agreement and submission describing the same bytes. **A consent surface's own "I agree" state is view-owned and holds the snapshot's `(document, sha256)` pairs, never a `bool`** — the store cell is refreshed on the view's own schedule, so a flag would go on meaning "checked" across a snapshot it was never checked for; see `crates/eidola-gui/AGENTS.md` → Onboarding. **`Change::Account(backend)` re-reads that gateway's balance, and only if a surface has read it** — never another gateway's, and a lagged bus re-reads no account cell at all: a lag is no gateway's event, and reads at every gateway at once would line their accounts up |
| `WalletStore` | per Eidola gateway (cells keyed by backend id): credential lifecycle list, recovery | A read lands in its gateway's cell, so a pane that switched gateways is never handed the previous one's listing; `Change::Wallet(backend)` re-reads that gateway's listing, if a surface has read it |
| `SpacesStore` | the Library index **and** the space-entity registry (below); creating a new space | Also owns rename/archive — the space inspector's title row writes through it; both edit the cached row optimistically and compose `write; re-list` in a **per-space** mutation slot, so a refusal stands in that space's `op_error` (`None` keys a create) and the index reconciles on every exit |
| `SpaceSettingsStore` | per-space settings (cascade limit, router model) | Keyed per space; refreshed on `Change::Space` for **cached** spaces only (every post emits it); write-through with the ordered refresh/mutation slot split, each setter advancing the cached snapshot as its write leaves |
| `UpdateStore` | `UpdateCheckSnapshot`, polling, accept-claims | Mostly exists already; the pattern to which everything else converges |
| `ProxyStore` | the local inference proxy's stored configuration **and** its listener | Refreshed on `Proxy`, and the refresh is what reconciles the socket with the settings; writes take the keyed, chained shape (see `crates/eidola-gui/AGENTS.md` → Stores) |
| `NetworkStore` | the profile's default transport, the Tor client's status, the SOCKS pool | Refreshed on `Backends`, the status on `Tor` too; writes keyed and chained, slots keyed by the cell a write assigns (the preset's refresh in the preset's chain) and refusals by the control that made it, each control's newest write reporting, and each chain's restore point covering every cell any edit in it changes; choosing Tor (or a status read finding Tor newly in use) warms the client, whose landing re-reads rather than adopts. Each backend's own transport is `BackendsStore`'s (`set_transport`, the same keyed shape over one column) |

Store method shape (the only sanctioned async idiom):

```rust
pub fn refresh_balances(&mut self, cx: &mut Context<Self>) {
    let core = self.app_core.clone();
    self.balances = self.balances.to_loading();          // honest state
    self.balances_task = Some(cx.spawn(async move |this, cx| {
        let result = bridge(core, |c| async move { c.account_balances().await }).await;
        this.update(cx, |this, cx| {
            this.balances = Loadable::from(result);
            this.balances_task = None;
            cx.notify();
        }).ok();
    }));                                                  // replace = cancel
}
```

No generation counters: because the previous task is cancelled at the moment of replacement, the completing task is always the latest one. Where ordering spans *operations* (a submit racing an initial load), both operations are owned by the same entity and serialized there — which retires the `transcript_generation` workaround.

Stores expose two method shapes, distinguished by who owns the task:

- **`refresh_*` — fire-and-notify.** The store owns the slot; callers get the result by observing. For state whose lifetime outlives any one window (balances, models, listings).
- **`request_*` — awaitable.** Returns a receiver; the *caller* awaits it inside the caller's own slot, so the work dies with the caller (a checkout poll dies with its window). The store still performs the write and the bus still emits; only task ownership moves. Ownership = cancellation authority, decided per operation.

### Concurrency patterns

"Task as a field" gives one slot of mutually-exclusive work per *field*, replace-cancels. The field's **type** sets the concurrency width — entity granularity is driven by identity and observation, never by concurrency needs. The banned thing is ownerless work (`detach`), not parallel work.

| Need | Pattern | Slot shape |
|---|---|---|
| Latest request wins (most reads) | supersede | `Option<Task<()>>` |
| Independent per-key work (detail panes, image loads) | keyed | `HashMap<K, Task<()>>` |
| All must run, in order (submits to a space) | queue + runner | `VecDeque<Op>` + `Option<Task<()>>` runner |
| Concurrent callers want one result (two windows opening one space) | join-existing | keyed `Shared` future (Zed's `open_buffer` pattern) |
| Wait-for-quiet (search-as-you-type) | debounce | `timer(DEBOUNCE).await` at the head of a supersede slot — replacement cancels the pending timer |
| Rate limit | throttle | supersede slot + `last_ran: Instant` in entity state |
| One operation with parallel parts | join inside | one slot, `futures::join!` in the body |

Notes:

- **Supersede is keep-newest.** The deleted `busy` flag was keep-oldest (drop the new request) — that inversion caused the wave-2 bug class. UI-shaped work almost always wants keep-newest.
- **Cancelling another slot's fetch creates a debt.** An operation that supersedes a *different* slot's in-flight load (a mutation cancelling a bus-driven transcript refresh) implicitly promises that its own completion re-establishes that data — and the promise binds **every** exit, failure included. A success-only reload silently loses whatever the cancelled fetch carried (another writer's change, or durable rows the failed operation itself committed whose bus event was dropped while the operation was in flight). Route all failure exits through one shared completion that restarts the load — the `Space` entity's `fail_mutation` is the house example (PR #206's codex finding).
- **A refresh never shares a mutation's slot.** Refreshes are driven by the bus, on signals the store does not raise — including, for a store whose own write emits one, that write's *own* signal arriving mid-flight. Sharing a slot makes an unrelated refresh cancel the gpui half of a write in progress: the core write still completes (`bridge` drops the tokio `JoinHandle`), but the continuation carrying its `op_error` and its re-list never runs, so a *refused* write becomes indistinguishable from a successful one — silence read as success, the honest-states rule broken by a scheduling accident. Give the mutation its own slot, then *order* the two rather than leaving them merely parallel: the mutation takes over the read (dropping an in-flight refresh, which may predate the write — a debt its unconditional re-list discharges on every exit), and a refresh signalled while it runs is deferred to its completion, where it can only be fresher. `TemplatesStore` / `ParticipantsStore` are the house example (PR #265's codex finding).
- **A cancelled load's replacement must *resolve* the cell, not merely fill it.** The debt above is discharged by a re-list, and a re-list can fail too. Applying it only on success leaves the cell exactly as the cancelled load left it — `Loading` with **no live task behind it**, the `Loadable` invariant inverted, which renders as a permanent spinner or a plausible-empty page that nothing corrects until an unrelated invalidation happens along. So route the replacement's result through `Loadable::resolve` on **both** arms: failure becomes `Failed { error, prior }`, which keeps prior data visible and gives the view its honest retry door. A *write's* error is a different question from a *read's* and belongs in its own slot (`op_error`) rather than overwriting it — and the view's failed-load branch, if it owns the whole body, must render both (`stores::settle_mutation` is the shared rule; PR #265's codex finding, the second half).
- **A write a control derives its *next* value from must advance the cell it will re-read.** Supersede is keep-newest and a round trip is slower than a second click, so a ±1 stepper reading the store's snapshot steps twice from the same number and the second write supersedes the first — two presses persist as one. The setter therefore applies its own value to the cached snapshot as the write leaves. The optimism is bounded by the *same* unconditional re-read that discharges the cancellation debt: a refused write is reconciled back to the truth with its refusal in `op_error`, so a failed write still lands on honest state. (A superseded write's orphaned core call still emits, and the bus re-reads any cached space, so even a late commit reconciles.) `SpaceSettingsStore` is the house example (PR #272's codex finding); `BackendsStore`'s optimistic list edits are the same rule over a list.
- **An optimistic edit is a promise the *failure* exit has to keep.** The same shape without the bounding re-read is a fake state with a longer fuse: `SpacesStore`'s rename/archive applied their edit, then dropped the write's `Err` — so a refused rename left the Library, the window title, and the inspector's title field all reading a name nothing persisted, until an unrelated refresh took it back with no explanation (silence read as success again, one indirection out). Optimism is only honest when the operation reconciles the cell on **every** exit and says why: the write's refusal in `op_error`, the truth from the re-list. Where the write's answer is *not* an `Err` — app-core's `archive_space` answers `Ok(false)` when it changed nothing — the operation still owes the **report**, because the row it removed was not its to remove; what it does not owe is the **undo**, because `Ok(false)` says the space was already archived or already gone, so the removal was *right* and merely not this operation's doing. Reading that as a refusal let a child's archive reinsert a row its parent's successful subtree archive had already closed. So a write answers in three states and not two (`WriteVerdict`: applied, already-so, refused), and only the last takes an edit back. And the promise outlives the mechanism that usually keeps it: when the re-list *also* fails, `Failed { prior }` keeps the pre-resolve rows on screen (correctly — "Failed is not empty"), which for an optimistic store means the edit the database just refused. Reconciliation-by-re-read is exactly what is missing in that quadrant, so capture the snapshot the edit replaced and restore it on the refused exit — before resolving, so a successful re-read still supersedes it, and only for a *refused* write, since one that landed durably is honest to keep showing.
- **Independent operations need keyed slots, and their reports need the same key.** A supersede slot shared by operations that are not alternatives is the loss above wearing a scheduler's clothes: the second replaces the first, and an in-flight write's continuation (its `op_error`, its re-list) dies with it while the core write runs on — or, if the first was never polled, the operation simply never happens. Key by whatever makes two of them independent (`SpacesStore`: the space id; `Space`: the turn seq), and defer a pending refresh to the **last** key settling, not the first. The **op-error slot takes the same key**: a store-wide slot read by a per-space surface cannot distinguish "no refusal" from "someone else's refusal replaced mine", which is the honest-states rule broken by an unrelated space's failure. What remains keyed *together* is genuinely one control's writes (two renames of one space), where last-wins is the intended reading and the residual is one lost message about the space the winner also reports on (PR #275's codex finding). **And a key several *doors* open onto is not last-wins at all**: where the second call is the same request with the same argument — Settings ▸ Backends ▸ Local's Retry and the paste-a-URL row both start one download of one URL — there is no newer value for a successor to carry, so supersede can only drop a working operation's continuation (or, unpolled, lose it outright). Make re-entry on a pending key a **no-op** in the store (`UpdateStore::check_now`'s flag and `Space`'s exclusive `post_runner` are the same shape), and let the surfaces gate their controls as *presentation* over an operation that is already safe — a control gated door-by-door leaves every door added later to remember the rule.
- **Concurrency turns an optimistic cell into a shared one — and the two rules above have to compose.** Keyed slots let several writes edit one snapshot at once, so: (1) **the resolving read must be *taken* after the last write, not merely applied then** — deferring *which captured listing gets used* is not enough, because every captured listing was read right after its own operation's write, which may be long before a sibling's commits; the operation that happens to be last then resolves the cell with a snapshot predating an accepted write (and a failed read preserves it as `prior`, hiding a durable write behind a refresh error). Issue the read only once no write is in flight and the property is structural rather than a race one loses. The deferral re-arms recursively — a write starting during that read drops it and owes the next — which is bounded and honest: the newest batch-end read wins, and until it lands the cell shows the writes' own edits. (2) **A refused write takes back its own edit as an inverse, never as a snapshot of the whole value — and the inverse stores no position.** Siblings compose by delta; an absolute snapshot erases a concurrent edit that has not settled, and a snapshot taken *after* another op's edit resurrects that op's refused edit when it is restored later. **And where an inverse cannot land it is owed rather than lost**: a sibling can hold the very row an inverse has to correct — an ancestor's archive removes a delegated child while that child's own rename is settling, and the two are different mutation keys, so neither supersedes the other and the row comes back only if that archive is itself refused. So an inverse answers whether it landed, and one that found nothing is retried at the end of the batch: the first moment every refused removal has put its rows back, and the last before the resolving read. That is why inverses are `Fn` and idempotent — they address rows by id and *set* values rather than applying deltas, so a retry that finds its work already done changes nothing. **The forward edit is owed the same way**, because a sibling can hide a row before an edit as easily as before an inverse: a rename started from a child's own inspector while an ancestor's archive holds that child records neither a value nor an inverse, and if it is *accepted* the archive's refused restore puts the row back under the name the database has replaced. Nothing can re-derive it there — the re-list is the failure, and the row is the only place a title lives — so the operation that earned it carries it (`Optimism::owed`), applied at the batch's end after the inverses and only where the write was accepted. The archive edit owes the same way in the mirror case, so a sibling's refused restore cannot reopen a conversation this operation closed. A *positional* inverse fails the same way one level down: a recorded slot is stale once a sibling's removal shifts the collection, so two undone removals can seat their rows in an order the database never held. Where the collection has a sort key its rows carry (the Library index: `last_activity_at DESC`), derive the seat from the row; where identity suffices (a title), key by id. Position that is never stored cannot be stale. (3) A write that supersedes another on the same key **undoes the loser's edit before applying its own** — the loser's inverse dies with its cancelled task, and the winner would otherwise restore the loser's optimistic value. The inverse is not a re-application of optimism onto fetched truth: it runs only while the cell still stands on the pre-fetch value, and a fetched value replaces the cell wholesale with no inverse outstanding.
- **Queues are state, not executor side-effects.** A queue lives in entity fields so it is renderable ("1 queued" — honest states) and dies with its owner. The runner re-enters via `this.update(cx, …)` between awaits; it never holds `&mut self` across an await.
- **Composition rules.** (1) Within one logical operation: compose inside the task (sequential awaits, `join!`). (2) Across stores: compose by event — write through app-core, let the bus drive each store's own refresh; store A never orchestrates store B's tasks (retires wave-2's nested allocate→refresh spawns). (3) View-scoped flows: the view awaits a `request_*` receiver inside its own slot.

### Atomicity & cancellation

Cancellation is the *easy* way for a task to die — crash and power loss are the hard ways, and in-memory rollback protects against neither. So atomicity is never the task's job:

1. **Atomicity lives below the cancellation boundary.** A multi-part-but- atomic operation is one app-core method wrapping one DB transaction on the core runtime. The gpui `Task` is a *subscription to the outcome*, not the operation: dropping it abandons the oneshot receiver while the core-side work runs to completion, and the bus (emit-after-commit) delivers the state change to every store even if the initiator died. Queue runners perform each op as a single core-side call, so the invariant holds: **cancellation may only ever land between durable operations, never inside one.**
2. **Multi-part and interruptible (cross-system) → saga with durable intent.** Where one transaction can't span the parts (DB write → HTTP call → settlement): persist intent before the side effect, make every step idempotent, recover resumably at startup/on demand. The wallet's spend flow is the house example — `pre_credential` refund intent written before the spend, the `spending` lifecycle state as the visible intermediate, `recover_spending_credentials` as compensation. If an operation survives `kill -9`, task cancellation is a strictly weaker adversary and needs no special handling. No in-memory rollback machinery: it covers only polite cancellation, hides the intermediate state, and then lies about it having never happened.
3. **Owner = blast radius.** A view may own a task only if killing it at any await point is harmless (a poll, a fetch). If a half-done operation would be bad when a window closes, promote ownership to a store (app lifetime) or push the effects core-side.

Hygiene corollaries: Rust has no async-drop — `Drop`-guard cleanup in a cancelled task is synchronous-only, fit for in-memory tidying and nothing else (one more reason effects live below the boundary). And `Loading` must imply a live task: never cancel-without-replace unless the `Loadable` is reset in the same update, or the entity shows a spinner forever — a fake state.

### Space entities — shared, registried

`Space` is a gpui entity owning everything about one conversation: the transcript (`Loadable<Vec<...>>`), the in-flight streaming turns (a `Vec` of per-turn buffers plus a **keyed** `HashMap<seq, Task>` of turn runners — a post's notification plan can fan out to several concurrent responders, each turn independently owned and independently failing), the exclusive save-side mutation task (`post_runner`), and the recorded failed turn (Retry's target). `SpacesStore` holds `HashMap<SpaceId, WeakEntity<Space>>`; opening a space goes through `SpacesStore::open(space_id)` which gets-or-creates. **Two windows on one space hold the same entity** — posts, streams, and edits appear in both, structurally (fixes wave-2 bug 4). There is no per-space model selection: who responds (and with what model) is Participants configuration, resolved core-side per turn.

- **A space is created when its window opens, not when its first message sends.** ⌘N mints the id client-side (`SpacesStore::create`) and hands back a registered entity in the same breath; the row — the default template instantiated — commits behind the window, whose page is answered-and-empty from the first frame, so the blank page stays instant and every per-space surface (participants, settings) works from birth. The insert is owned by the store, not the window, so closing the window a keystroke later still leaves a whole space; a refused insert drops the registry entry and the entity says so (`Space::row_is_gone`) rather than showing a composer that would write nowhere.
- **And it goes with its window when nothing was ever done with it.** The store owns the disposal for the same reason it owns the insert — the window that triggered it is already gone — and the layering is the general one: the GUI answers only *was that the last window* (the entity's own window list), while every judgement about whether the space is untouched belongs to app-core, inside the transaction that deletes. A close arriving over an in-flight insert is **deferred to the insert's completion**, never skipped: a write into state another operation is still creating orders itself behind that operation, and so does a delete.
- **A terminal negative is not a cell to refresh.** Once a surface knows the thing it describes does not exist, the honest state is settled and a reload can only destroy it: `Loadable::to_loading` turns a valueless `Failed` into `Loading`, and a read that is going to refuse resolves nothing — leaving a spinner where an error was. So a read against a settled-negative subject does not start. The general rule: *a debt-driven reload owes its restart only where a later read could learn something.*
- **A destructive operation never races a write the client has already issued.** `bridge` cancels nothing, so a core call outlives the gpui task that issued it — which means "the task is gone" is not "the write is done", and a delete decided from the first reading destroys the second. The rule that falls out: *ask whether anything is still writing at the last moment every owner is alive to answer, and let a destructive act proceed only on silence.* Here that moment is the view's release and the owners are four (the `Space` entity, and the three stores holding per-space write slots); erring towards "still writing" only keeps state, which is the direction a delete must always be wrong in.
- **Only the mutations wait on that insert; the frame never does.** The insert and the first save are independent work on one runtime, so nothing orders them — and losing that race is not a delay but a loss: the save is refused for a space that then exists, and its failure completion's reload takes the thought the reader had already typed off the screen with it. So the entity holds whether its id is known to name a row (`Space::row`, a `RowState`) and every save-side mutation — and the transcript load — awaits it **inside its own task**, after the draft has already been accepted on the frame. That is the shape the general rule takes here: *a write into state another operation is still creating orders itself behind that operation, at the layer that owns the write* — never by blocking the surface, and never by hoping the round trip is slower than the reader. A refusal is handed to the waiters as the refusal, so a save against a space that was never created fails for the reason it actually failed.
- `Space` is an `EventEmitter<SpaceEvent>` (`MessagesChanged`, `StreamDelta`, `StreamEnded`, `Failed`, `CascadePaused`) so views can react semantically (e.g. tail-scroll only on `StreamDelta`), while plain `cx.observe` covers re-render.
- The composer draft is **not** in `Space` — it is window-local by design: two windows on one space are two cursors, and two drafts is the intuitive behavior. (Revisit only if real usage disagrees.)

### Window-scoped readers (the Record pattern)

Paginated/exploratory reads (Record listings, detail panes) are window-scoped reader entities: they hold an immutable snapshot + cursor + their own fetch tasks, and die with the window. They subscribe to the bus only to mark themselves `stale` and surface a quiet "new entries — refresh" affordance — they never mutate rows under the user's scroll position (offset-shifting rug-pulls are a fake state of position).

### The invalidation bus (app-core)

```rust
pub enum Change {
    Config,
    Account(String),    // balances, account lifecycle — at the Eidola backend named
    Wallet(String),     // credentials, lifecycle states — at the Eidola backend named
    SpaceIndex,         // create/archive/rename/title
    Space(SpaceId),     // actions/messages within one space
    Record,             // attestations / requests / spend trail appended
    UpdateState,
    LocalModels,        // local model downloads / engine lifecycle
    Backends,           // the backend registry (add/update/enable/remove)
    Participants,       // a space's membership / participant config
    Templates,          // the space-template registry
    Proxy,              // the local proxy's settings, exposed backends, keys
    Tor,                // the Tor client's status moved (in memory, not a durable write)
}
```

- A `tokio::sync::broadcast::Sender<Change>` lives in `AppCore`. Every app-core write path emits **after** its durable commit. Because the CLI uses the same AppCore methods, its writes emit too (within its own process).
- The GUI installs **one** bridge at startup: a task on the core runtime forwards bus events through a channel into a single gpui main-thread loop, which dispatches to stores. No store talks tokio directly.
- The bus is behind a narrow trait (`ChangeSource`) with the in-process broadcast as the v1 implementation. The documented v2 seam is **Turso CDC tailing** (`PRAGMA capture_data_changes_conn` → `turso_cdc`), which extends the same `Change` stream across *processes* — the CLI-writes- while-GUI-open gap. Not in scope now; the seam is.

### Input-state sharing (the ⌥ pattern)

gpui dispatches `ModifiersChangedEvent` along the **focused element's ancestor path only** (verified at pin 969a67fc) — a listener on a sibling branch never fires (wave-2 bug 2). Therefore: exactly one listener per window, on the window-root view (the one whose tracked focus handle is always an ancestor of focus), mirroring into a per-window `WindowInput` entity (`alt_held`, future modifier/chord state). Descendant views observe `WindowInput`; **no view below the root may register `on_modifiers_changed`**. This backs `SpaceView`'s ⌥-reveal of the composer's Post affordance. *(Settings used to use it too, for a ⌥-hold "advanced" reveal — but that pattern was unusable for the editors it gated (releasing ⌥ to type hid the field). Settings dropped its `WindowInput` wiring entirely; its trust editors are now always-visible rows that reveal their inputs in place on click — no modifier, no disclosure.)*

### Lists

Any list that can exceed roughly one screen renders through gpui's virtualized primitives: `uniform_list` for fixed-height rows (Record, Library), `list` with measured items for variable heights (transcript, eventually). Appending pages must not grow per-frame work linearly (fixes wave-2 bug 3). Large raw payloads (Record details) render through a cached parse — parse-on-state-change, not parse-per-frame.

### Scoping decision table

| State | Scope | Owner |
|---|---|---|
| Config / overrides / default model | global | `ConfigStore` |
| Backend registry | global | `BackendsStore` |
| Per-backend model catalogs | global | `ModelsStore` |
| Local models + engines | global | `LocalModelsStore` (snapshots; the work itself is core-owned) |
| Balances, prices, subscription standing, required terms, account lifecycle | global, keyed per gateway | `AccountStore` |
| Credential lifecycle | global, keyed per gateway | `WalletStore` |
| Which gateway the Account / Wallet pane shows | per-window | the pane (`gateway_switch`) |
| Library index | global | `SpacesStore` |
| Transcript, streaming turns (keyed fan-out), submit, failed-turn record | per-space, shared | `Space` entity (registry) |
| Update check state | global | `UpdateStore` |
| Local inference proxy (settings, exposed backends, keys, listener) | global | `ProxyStore` |
| Default transport, Tor's status, SOCKS pool | global | `NetworkStore` |
| Record listings, cursors, detail | per-window | reader entity |
| Checkout balance poll | per-window task | initiating view (dies with window; outcome lands in `AccountStore` via the bus) |
| Per-space settings (cascade limit, router model) | global, keyed per space | `SpaceSettingsStore` |
| Composer draft, scroll, hover, disclosure, picker-open, inspector open, ⌥ | per-window | view / `WindowInput` |

### Testing doctrine

- Stores get stub constructors (fixture `Loadable` values) — replacing `Core::stub`'s field-poking. Views are tested against stores, never against private copies.
- Every ordering bug gets a deterministic replay test: `TestAppContext` + `run_until_parked` between the interleaved steps that produced it. The four wave-2 bugs each get one as part of their fix.
- The bus gets unit tests in app-core (emit-on-commit, not emit-on-error) and one GUI test proving a write in store A invalidates a subscriber B.

## Out of scope (documented seams)

- Cross-process invalidation (CDC tailing) and any sync/multi-device story — the `ChangeSource` seam is the contract.
- Turso live materialized views — revisit when our pinned version stabilizes them; they would slot in *below* the bus as query acceleration, not replace it.
- Offline mutation queueing.
