# eidola-schema

The PostgreSQL schema shared by the gateway, the account service, the billing worker and the support CLI. This crate also holds the migrations that bring the live database to that schema. The crate itself exposes `schema.sql` as `eidola_schema::SCHEMA`, for tests.

## Doctrine: procedures in binaries, invariants in the schema

- **Invariants live in the schema.** That covers tables, columns, constraints, foreign keys, unique keys and indexes.
- **Procedures live in the binaries.** Functions, and views that encode behaviour, ship as SQL in the binary that runs them. Old and new binaries overlap during a rollout, and each one runs its own logic. A migration then only has to keep the tables compatible with every binary still running.
- **Existing functions retire over time.** First a release stops calling a function. Then a deferred step drops it, once no running binary calls it.
- **Nothing still in use changes.** Never drop, rename, re-sign or change the meaning of anything a running binary uses.

## Layout

- `schema.sql` is the fresh-start baseline: new databases and tests start from it. It always equals the anchor with every numbered migration applied, in order.
- `migrations/0000_v0.1.0.sql` is the anchor. It is `schema.sql` exactly as v0.1.0 released it, the live database's starting point. Never edit it.
- `migrations/NNNN_name.sql` are numbered migrations, applied in order. Add an optional `NNNN_name.md` beside one when there is more to say than its header holds.
- `migrations/deferred/name.sql` are contract steps that are waiting, usually for older binaries to retire. They are not yet reflected in `schema.sql`.

`tests/migrations.rs` checks the layout and headers, and that the anchor is unchanged, without a database. Given one (`just test-schema`, as a role that may create databases), it checks two more things:

- The anchor with the numbered migrations applied leaves the same catalog as a fresh `schema.sql`. "Same" covers relations, columns in order, constraints, indexes, function text, comments and seeded rows in `public`, and which schemas and extensions exist.
- Every deferred step applies cleanly to a fresh `schema.sql`.

It also lints every migration but the anchor (see [Lint](#lint)), without a database.

## Phases

- **Expand** steps work with every running binary: new tables, nullable or defaulted columns, new indexes. Apply one before rolling out the binary that needs it.
- **Contract** steps remove or tighten something: drops, `NOT NULL`, stricter checks. Apply one only after every binary that depends on the old shape has retired.

One change can need both. Its expand step is a numbered migration. Its contract step goes in `deferred/`, in the same change, so the cleanup is written down while the reason is fresh.

## File format

Each migration opens with a comment header:

```sql
-- Phase: expand | contract
-- Requires: what must hold first ("nothing", or e.g. "no gateway older than v0.2.0 is running")
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>, and any step beyond the database
-- Transaction: none   (only when a statement cannot run in a transaction)
```

- **Statements are plain SQL.** No psql meta-commands or variables, and function bodies are dollar-quoted. The tests refuse what they cannot split into statements as psql does.
- **By default a migration is one transaction**, wrapped in `BEGIN;` … `COMMIT;`. Start it with `SET LOCAL lock_timeout = '5s';`, so that a blocked `ALTER` fails rather than queueing every query behind it, and `SET LOCAL statement_timeout`, to bound the whole step. The linter requires both.
- **`Transaction: none`** is for statements such as `CREATE INDEX CONCURRENTLY` and `DROP INDEX CONCURRENTLY`. These cannot run in a transaction, so each statement commits on its own. Set the timeouts with plain `SET`, which lasts for psql's session, and give `statement_timeout` room for the whole build. Make every statement re-runnable (`IF NOT EXISTS` / `IF EXISTS`), because a failure leaves the earlier ones applied; the tests apply such a migration twice. A failed `CREATE INDEX CONCURRENTLY` leaves an `INVALID` index behind; drop it and run the step again.
- **Function and comment text must match `schema.sql` exactly.** The catalog comparison is literal.
- **A merged numbered migration never changes.** Databases that applied it will not apply it again, so fix it forward with a new migration. CI refuses a pull request that modifies or deletes one.

## Lint

`tests/migrations.rs` lints every numbered migration after the anchor, and every deferred step, with [squawk](https://squawkhq.com)'s linter (the `squawk-linter` crate, pinned exactly), judging by PostgreSQL 17.

**Rules.** Every rule squawk has is on, its opt-in ones included, except two:

- `require-table-schema`: the schema is `public`, and statements name their objects unqualified.
- `ban-add-column`: adding a nullable column is how an expand step starts, and binaries name the columns they read.

A rule a newer squawk adds is on once the pin moves. The test refuses to run without `require-concurrent-index-creation`, `require-timeout-settings` (`require-lock-timeout` and `require-statement-timeout`), `adding-not-nullable-field`, `ban-drop-column`, `constraint-missing-not-valid` and `adding-foreign-key-constraint`. The rules fall in two groups:

- **Locks and rewrites on a live table:** the timeout rules, `require-concurrent-index-creation` and `-deletion`, `constraint-missing-not-valid`, `adding-foreign-key-constraint`, `changing-column-type`, `adding-field-with-default` and the like.
- **Binaries still running:** the `ban-drop-*` and `renaming-*` rules, `adding-required-field`, `adding-not-nullable-field`, `ban-new-write-restriction`, `ban-set-default`, `ban-revoke`, `ban-replace-view-function`, and the policy and row-level-security rules. A contract step usually breaks one of these on purpose, so it carries an exception saying why that is safe once its `Requires` holds.

**Exceptions** are squawk's own comments. Each names the rules it excuses, and ends in one line saying why:

```sql
-- squawk-ignore ban-drop-column -- no running binary reads it (Requires)
ALTER TABLE issuer_key DROP COLUMN note;
```

`squawk-ignore` covers the statement after it; `squawk-ignore-file` covers the whole file. The test fails on an exception that names no rule, gives no reason, or excuses nothing, and on `squawk-disable-assume-in-transaction`: whether a file runs in a transaction is what its `BEGIN` or its `Transaction: none` header says. Never turn a rule off for every file to make one pass. A statement squawk cannot parse fails the test too, rather than going unlinted.

**The anchor is not linted.** Its bytes are frozen, so it can neither carry an exception nor fix a finding. It is also a fresh start, run into an empty database with no traffic, where the lock, timeout and compatibility rules have nothing to protect. Every change after it is a numbered migration, and is linted.

## Changing the schema

1. Edit `schema.sql` to the new shape.
2. Add `migrations/NNNN_name.sql`, using the next number, to take the previous shape there.
3. Put any contract step that has to wait in `migrations/deferred/name.sql`. Leave it out of `schema.sql` for now.
4. Run `just test-schema` against a disposable database, and `just test-billing` if code changes with it. The lint runs in plain `cargo test -p eidola-schema` too.

If another change takes the same number first, rebase and renumber. The layout test refuses repeated numbers and gaps.

## Promoting a deferred step

A deferred step is promoted once its `Requires` holds, and it is applied right after. Promotion happens in one commit:

1. Move the file to the next number with `git mv migrations/deferred/name.sql migrations/NNNN_name.sql`.
2. Make the same change in `schema.sql`.

## Applying by hand

Migrations are applied by hand, in order, once merged. Apply an expand step before deploying a binary that needs it. Apply a contract step only after the binaries its `Requires` names have retired.

```sh
psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f crates/eidola-schema/migrations/NNNN_name.sql
```

`-X` skips `~/.psqlrc`, which could otherwise change how the file runs, for instance by turning `AUTOCOMMIT` off. Keep the password out of the URL, since a process's arguments are visible to other users of the host: psql prompts for it, or reads it from `~/.pgpass` (or the file `PGPASSFILE` names).

With `sslmode=verify-full`, psql trusts the roots in `~/.postgresql/root.crt`, not `DATABASE_SSL_CERT`. For a database whose certificate chains to a private root, set `PGSSLROOTCERT` to that root's PEM file, or to `system` for the operating system's roots.

Follow every step the header's `Apply` line gives, including those beyond the database.
