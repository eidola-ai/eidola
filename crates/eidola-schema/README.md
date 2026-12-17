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
- `tests/fixtures/0000_v0.1.0.sql` is a database at the anchor's schema with at least one row in every table.

`tests/migrations.rs` checks the layout and headers, and that the anchor is unchanged, without a database. Given one (`just test-schema`, as a role that may create databases), it checks more:

- The anchor with the numbered migrations applied leaves the same catalog as a fresh `schema.sql`. "Same" covers relations, columns in order, constraints, indexes, function text, comments and seeded rows in `public`, and which schemas and extensions exist.
- Every deferred step applies cleanly to a fresh `schema.sql`.
- The fixture comes through the numbered migrations, and then every deferred step, with the same rows and values in every column that is still there.
- Everything the migrations make belongs to `pg_database_owner`.

It also lints every migration but the anchor (see [Lint](#lint)), without a database.

## Phases

- **Expand** steps work with every running binary: new tables, nullable or defaulted columns, new indexes. Apply one before rolling out the binary that needs it.
- **Contract** steps remove or tighten something: drops, `NOT NULL`, stricter checks. Apply one only after every binary that depends on the old shape has retired.

One change can need both. Its expand step is a numbered migration. Its contract step goes in `deferred/`, in the same change, so the cleanup is written down while the reason is fresh.

## What a database has had

`schema_migration` records the numbered migrations a database has had, when, and by whom. Each migration adds its own row, which names the one before it, so a migration run twice or out of order fails. The table's first row stands for itself and everything before it: a database made from `schema.sql` starts with one row, for the newest migration at the time. Deferred steps record nothing until they are promoted.

```sh
psql -X "$DATABASE_URL" -c 'SELECT * FROM schema_migration ORDER BY number'
```

Each service names the newest migration its own queries need (`SCHEMA_MIGRATION`, in the gateway's `db.rs` and in `eidola-billing`'s `store.rs` for the account service and the worker). A service is not ready on a database that has not had it, or a later one, and its log says which is missing; the worker, which answers no health check, only logs. Raise the number in the change that adds the first query to need a later migration. A later migration than a service knows of is never a reason to refuse, since old and new binaries share the database.

## File format

Each migration opens with a comment header:

```sql
-- Phase: expand | contract
-- Requires: what must hold first ("nothing", or e.g. "no gateway older than v0.2.0 is running")
-- Apply: psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f <this file>, and any step beyond the database
-- Transaction: none   (only when a statement cannot run in a transaction)
```

- **It runs as the schema's owner.** The first statement after `BEGIN;` is `SET LOCAL ROLE pg_database_owner;` (`SET ROLE pg_database_owner;`, first of all, under `Transaction: none`), so what it makes belongs to that role whoever applies it. 0001 and 0002 don't set it; see [Applying by hand](#applying-by-hand).
- **It ends by recording itself**, just before `COMMIT;`:

  ```sql
  INSERT INTO schema_migration (number, name, previous) VALUES (4, '0004_example', 3);
  ```

  Under `Transaction: none` this is the last statement, and ends in `ON CONFLICT (number) DO NOTHING`, so the file can be run again after a failure. A deferred step leaves it out. The tests give the exact line when it is missing.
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
2. Add `migrations/NNNN_name.sql`, using the next number, to take the previous shape there, and name it in the row `schema.sql` puts in `schema_migration`.
3. Put any contract step that has to wait in `migrations/deferred/name.sql`. Leave it out of `schema.sql` for now.
4. Run `just test-schema` against a disposable database, and `just test-billing` if code changes with it. The lint runs in plain `cargo test -p eidola-schema` too.

If another change takes the same number first, rebase and renumber. The layout test refuses repeated numbers and gaps.

## Promoting a deferred step

A deferred step is promoted once its `Requires` holds, and it is applied right after. Promotion happens in one commit:

1. Move the file to the next number with `git mv migrations/deferred/name.sql migrations/NNNN_name.sql`.
2. Add the line that records it, and name it in the row `schema.sql` puts in `schema_migration`.
3. Make the same change in `schema.sql`.

## Applying by hand

Migrations are applied by hand, in order, once merged. A release that brings any is rolled out in this order:

1. **Apply the expand steps**, before deploying any binary of the release.
2. **Rerun the deployment's grants** if a migration added a table. A new table grants nothing to the services until then.
3. **Deploy the binaries.** Each one's readiness checks that the migration it needs is there.
4. **Apply a contract step** only after the binaries its `Requires` names have retired.

```sh
psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -f crates/eidola-schema/migrations/NNNN_name.sql
```

A new database's objects must belong to `pg_database_owner` from the start, or no later migration can change them. Load `schema.sql` as that role, after making the one extension it needs, which takes a privilege that role lacks:

```sh
psql -X "$DATABASE_URL" -v ON_ERROR_STOP=1 -c 'CREATE EXTENSION pgcrypto' \
    -c 'SET ROLE pg_database_owner' -f crates/eidola-schema/schema.sql
```

The local development database is loaded as its superuser instead, and is recreated rather than migrated.

Apply migrations as a role that may become `pg_database_owner`: the database's owner, or a member of the role that owns it. 0001 and 0002 don't become it themselves, so for those two put `-c 'SET ROLE pg_database_owner'` before `-f`.

`-X` skips `~/.psqlrc`, which could otherwise change how the file runs, for instance by turning `AUTOCOMMIT` off. Keep the password out of the URL, since a process's arguments are visible to other users of the host: psql prompts for it, or reads it from `~/.pgpass` (or the file `PGPASSFILE` names).

With `sslmode=verify-full`, psql trusts the roots in `~/.postgresql/root.crt`, not `DATABASE_SSL_CERT`. For a database whose certificate chains to a private root, set `PGSSLROOTCERT` to that root's PEM file, or to `system` for the operating system's roots.

Follow every step the header's `Apply` line gives, including those beyond the database.

## Combining and dropping migrations

**Never combine numbered migrations**, even ones no release includes yet. Any merged file may already have been applied. Combining can also join what has to stay apart: an expand and a contract step, or a transaction and a `CREATE INDEX CONCURRENTLY`. To save work in a rollout, apply several in one sitting instead.

**Old ones can be dropped** once the live database has had them and no backup that might still be restored is older than them. Replace the anchor with `schema.sql` as it was at the last migration dropped, and give it that migration's number (`0140_v0.9.0.sql`), so the next one follows it: numbers never restart. Update the anchor's digest, its first row and the fixture in the tests. CI refuses a pull request that deletes a migration, so edit its step to name the files; the exception is then reviewed with the change.
