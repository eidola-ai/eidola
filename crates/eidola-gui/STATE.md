# State & async — the Eidola doctrine

State ownership, async tasks, and cross-window sync for `eidola-gui`.

## Core principles

1. **Entity graph = app; views = disposable lenses.** Domain state lives in long-lived gpui entities; closing windows never destroys it, and shared observation syncs windows.
2. **Database = durable truth; stores = projections.** Views never own or copy domain data.
3. **Tasks are values; cancellation is drop.** Hold in-flight `Task`s in entity fields (replace = cancel; drop = cancel). `.detach()` is forbidden for domain work (one-shot startup tasks only, with a comment).
4. **No shared busy flags.** "In flight" is a task slot or `Loading` on that operation; never drop work for an unrelated request.
5. **Every write emits.** Durable writes go through `AppCore` and emit `Change` after commit; stores subscribe instead of polling.
6. **Honest state machines.** Spinners map to live tasks, `stale` to invalidations, errors to typed `AppError`s; prefer enums over booleans.

## `Loadable<T>` & "Failed is not empty"

```rust
enum Loadable<T> {
    NotLoaded,
    Loading,                                   // initial load; sibling Task slot
    Loaded { value: T, stale: bool },          // refresh keeps data visible
    Failed { error: AppError, prior: Option<T> },
}
```

- Re-fetches set `Loaded { stale: true }`, never `Loading`. `Loading` always implies a live task.
- **Failed is not empty** (match exhaustively):
  - `Failed { prior: None }`: show error + explicit **Retry**, never an empty surface.
  - `Failed { prior: Some }`: keep prior value + quiet **Retry**.
- Store write errors in a separate `op_error` slot keyed like its control/snapshot.

## Store method idiom

```rust
pub fn refresh_balances(&mut self, cx: &mut Context<Self>) {
    let core = self.app_core.clone();
    self.balances = self.balances.to_loading();
    self.balances_task = Some(cx.spawn(async move |this, cx| {
        let res = bridge(core, |c| async move { c.account_balances().await }).await;
        this.update(cx, |this, cx| {
            this.balances = Loadable::from(res);
            this.balances_task = None;
            cx.notify();
        }).ok();
    })); // replace = cancel
}
```

- `bridge(core, f)` runs tokio work on `AppCore` and awaits on gpui.
- `refresh_*`: fire-and-notify (store owns task). `request_*`: returns receiver awaited in caller's slot (cancels with caller).
- Single supersede slots need no generation counters.

## Slot separation, chaining & optimistic rollback

- **Slots:** `Option<Task<()>>` (supersede/debounce/throttle), `HashMap<K, Task<()>>` (keyed), `VecDeque<Op>` + runner (ordered).
- **Separate refresh & mutation slots:** Mutations cancel any in-flight refresh (owning an unconditional reload on every exit) and defer bus refreshes until the last mutation settles.
- **Resolve both arms:** Run post-mutation re-lists through `Loadable::resolve` (`stores::settle_mutation`) on `Ok` and `Err` so failures never strand `Loading`.
- **Keyed slots & chaining:** Key task and `op_error` slots per control/item. Same-key writes **chain** (successor awaits predecessor; only the newest reports) because dropping a `Task` does not abort `bridge`: use `stores::write_queue::WriteQueue`, which documents the rules. Duplicate doors make pending re-entry a no-op.
- **Optimistic-edit rollback:** Controls deriving their next value from cached state advance it on send:
  - Issue the resolving read only **after** the last write settles.
  - Use `WriteVerdict` (applied / already-so / refused); only **refused** writes roll back, before the resolving read.
  - Roll back with an idempotent field/id **inverse**, never a whole snapshot or array index.
- **Atomicity below cancellation:** Multi-part writes are single `AppCore` DB transactions; cross-system flows use durable intent/sagas. Compose across stores via the bus.

## Global stores vs window readers

- **App-global stores (`Stores` in `AppGlobal`):** Own `Loadable` snapshots, tasks, bus subscriptions, and mutations across all domains (Account/Wallet keyed per gateway).
- **Shared `Space` entity:** Registried by `SpacesStore` (`WeakEntity<Space>`). Shared across windows. New spaces mint IDs on open, order writes behind background insert, and dispose on last close only if untouched and quiet.
- **Shared drafts (`DraftsStore`):** A draft's text, parent and quotes are one value per space, mirrored into each window's own editor (`space_view::shared_drafts`); the store, not the window, owns the debounced save. Publish every composer edit through `publish_draft`. An empty composer is not a draft. A draft never counts as a use of its space, and its save is never asked about before a disposal.
- **Unsaved post edits (`space_view::shared_edits`):** A draft in the same store that names the post it revises, shown in place in every window and ended in every window. Showing one is not composing: ask `composing_edit()` about the keyboard and other posts' verbs, and `editing` only about what the post's body holds.
- **Windows to reopen (`open_windows`):** Every space, Library, Settings and Record window is followed and the list saved as it changes. gpui reports a quit and a close alike, so whatever takes every window away at once calls `open_windows::set_aside` first; a window that closes otherwise is struck off, and an untouched space goes with its last one. Every door that opens a window calls `open_windows::restore` first.
- **Window-scoped readers:** Record listings/details own snapshots, cursors, and fetch tasks; die with the window and mark `stale` without shifting scroll.
- **Window-local UI & `WindowInput`:** Composer editors (caret, undo, which draft is active), scroll, pickers, `⌥` state. Register `on_modifiers_changed` only on the window root (gpui dispatches along focused ancestors only).
- **Bus & lists:** `AppCore` emits `Change` behind `ChangeSource` (v2: Turso CDC). Virtualize unbounded lists (`uniform_list`); never reload terminal-negative cells.

## Testing doctrine

- Test views with `Stores::stub_with`; test concurrency/bus with tempdir `AppCore` (`Stores::for_test`).
- Every ordering bug gets a deterministic `TestAppContext` + `run_until_parked` replay test.
- Test emit-on-commit (not on error) in app-core and cross-store invalidation in GUI store tests.
