# The client database's schema and migrations

Every Eidola client keeps one local database, written by one process at a time and upgraded by the app itself when it opens. The server's Postgres schema follows the same conventions with a different way of applying them ([`crates/eidola-schema`](../../eidola-schema/README.md)).

## Layout

- `schema.sql` is the baseline: a new database is made from it. It always equals the anchor with every numbered migration applied.
- `migrations/0000_v0.1.0.sql` is the anchor: `schema.sql` exactly as v0.1.0 released it, the oldest database this build upgrades. Never edit it.
- `migrations/NNNN_name.sql` are the numbered migrations, applied in order. Each is listed in `db::MIGRATIONS`.
- `fixtures/0000_v0.1.0.sql` is a profile at the anchor's schema with at least one row in every table.

`PRAGMA user_version` is the database's version: the anchor's is `db::ANCHOR_VERSION`, and each migration adds one.

## Changing the schema

1. Edit `schema.sql` to the new shape.
2. Add `migrations/NNNN_name.sql`, using the next number, and its line in `db::MIGRATIONS`. It is plain SQL, with no `BEGIN`, `COMMIT` or `PRAGMA`.
3. If it changes rows on purpose, list each change in `CHANGED` (`src/db/migration_tests.rs`), and test what it does to the rows that matter.
4. Run `cargo test -p eidola-app-core --lib db::`.

The tests compare the replay with `schema.sql` in full: columns, checks, keys, unique and partial indexes, references and their actions, triggers and views. Then they carry the fixture through, and every row and value must come out as it went in, apart from `CHANGED`.

**Rebuilding a table** (create, copy, drop, rename) loses its indexes and triggers, so make them again. `PRAGMA foreign_key_check` does nothing in this engine: it reports no rows even when a reference is broken. Delete or null what a rebuild would leave dangling, and rely on the fixture test, which checks every reference itself.

**A merged migration never changes.** Databases that applied it will not apply it again, so fix it forward. CI refuses a pull request that modifies or deletes one.

## How an upgrade runs

- **All pending migrations run in one transaction**, with the version they reach. A database is only ever at a version that some build was made at, and a failed upgrade leaves it for the earlier build to open.
- **On the desktop the database is copied first**, to `eidola.db.v<version>.backup`, readable by its owner only. If there is no room for the copy, the app refuses to open and nothing is upgraded. There is one copy at most, and the first open more than seven days later deletes it. To go back, quit Eidola, move `eidola.db` and `eidola.db-wal` away, rename the copy to `eidola.db`, and open it with the earlier version. Credits spent since the copy was made are spent, whatever the copy says. Prefix-cache keys are forgotten before the copy is made, so a retired key is never kept in it.
- **On mobile an update on trial holds its migration in memory** until the shell confirms the bundle. If the trial fails, the previous bundle finds its database untouched.
- **A database newer than the build, or older than the anchor, is refused untouched.**

## Combining migrations before a release

Don't. Each merged migration stays as it is, and a release carries as many as it needs: they run in one transaction, and the cost is the work they do, not how many there are.

The one exception is a set of migrations no tag includes yet (release candidates count as tags) that rewrite the same large table repeatedly, or undo one another. Combining those saves real work on a large profile. Do it in a pull request of its own that edits the CI step to name the files it replaces, so the exception is reviewed, and reset every development profile that ran them.

## Dropping old migrations

A release that the updater cannot skip (a [checkpoint](../../../docs/releases.md)) lets a later one drop the migrations before it, since every profile that arrives through the updater has been opened by it.

- **Drop them after the checkpoint release, not in it.** The checkpoint itself has to upgrade everything the release before it could. Later releases can start from the checkpoint's schema.
- **Wait until the checkpoint is at least a year old.** Direct downloads and Nix installs do not go through the updater, and can jump over it.
- **Replace the anchor** with the checkpoint's `schema.sql`, delete the migrations it covers, and raise `ANCHOR_VERSION` to the version it was. Keep the numbers: the anchor takes the number of the last migration it covers (`0140_v0.9.0.sql`), and the next migration follows it. Make a fixture for the new anchor.
- **Say what to do.** The message for a database older than the anchor must name the checkpoint: install that version, open it once, then update. It must also say that nothing was changed. The checkpoint's release stays available to download.
- **Edit the CI step to name the files**, as above.
