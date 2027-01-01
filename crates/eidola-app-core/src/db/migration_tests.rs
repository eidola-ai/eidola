//! The migrations (`schema/README.md`): that replaying them makes
//! `schema.sql`, that a populated profile comes through with every reference
//! whole, and that one which cannot is left as it was, with a copy beside it.

use std::collections::BTreeMap;
use std::time::{Duration, SystemTime};

use super::fixture::{ANCHOR, make_anchor, make_v0_1_0_profile, write_v0_1_0_profile};
use super::*;

/// SHA-256 of the anchor's bytes: those of
/// `crates/eidola-app-core/schema/schema.sql` at the v0.1.0 tag. A change to
/// the schema is a migration, never an edit to the anchor, which would make
/// the replay agree with `schema.sql` while no installed database changes.
const ANCHOR_SHA256: &str = "b90fcfe3e2213768b535bc3ee8cf121a1ebf511182d40ea8d538fa427b653d5b";

/// Everything the migrations change in the fixture's rows, besides adding
/// columns and dropping them. Add a line here only for a change the migration
/// means to make.
const CHANGED: &[&str] = &[
    // 0001: only an attested connection keeps its row.
    "connection plain: gone",
    // 0010: no key is recorded for an epoch. The fixture's issuer key passed
    // both its deadlines long ago and keeps them.
    "issuer_key_epoch eidola,https://gateway.example,7: gone",
    "request r-plain.connection_id: plain -> NULL",
];

async fn memory() -> (Database, Connection) {
    let db = Builder::new_local(":memory:").build().await.unwrap();
    let conn = db.connect().unwrap();
    (db, conn)
}

/// The anchor brought up to date by [`migrate`], with no seeds.
pub(super) async fn open_memory_migrated() -> Database {
    let (db, conn) = memory().await;
    make_anchor(&conn).await;
    migrate(&conn, ANCHOR_VERSION).await.unwrap();
    db
}

async fn open_file(path: &Path) -> (Database, Connection) {
    let db = Builder::new_local(path.to_str().unwrap())
        .build()
        .await
        .unwrap();
    let conn = db.connect().unwrap();
    (db, conn)
}

/// Every row of `sql`, each value as text.
async fn rows(conn: &Connection, sql: &str) -> Vec<Vec<String>> {
    let mut stmt = conn.prepare(sql).await.unwrap();
    let mut rows = stmt.query(()).await.unwrap();
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.unwrap() {
        out.push(
            (0..row.column_count())
                .map(|i| match row.get_value(i).unwrap() {
                    Value::Null => "NULL".to_string(),
                    Value::Integer(n) => n.to_string(),
                    Value::Real(f) => f.to_string(),
                    Value::Text(text) => text,
                    Value::Blob(bytes) => format!("x'{}'", hex::encode(bytes)),
                })
                .collect(),
        );
    }
    out
}

async fn tables(conn: &Connection) -> Vec<String> {
    rows(
        conn,
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' \
         ORDER BY name",
    )
    .await
    .into_iter()
    .map(|mut row| row.remove(0))
    .collect()
}

// ---------------------------------------------------------------------------
// The schema, compared whole
// ---------------------------------------------------------------------------

/// `sql` as words and punctuation: comments and quoting of names dropped,
/// keywords and names in lower case, strings as they are.
fn tokens(sql: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = sql.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            c if c.is_whitespace() => {}
            '-' if chars.peek() == Some(&'-') => {
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
            }
            '\'' | '"' => {
                let mut text = String::new();
                while let Some(d) = chars.next() {
                    if d != c {
                        text.push(d);
                    } else if chars.peek() == Some(&c) {
                        chars.next();
                        text.push(c);
                    } else {
                        break;
                    }
                }
                out.push(if c == '\'' {
                    format!("'{text}'")
                } else {
                    text.to_lowercase()
                });
            }
            c if c.is_alphanumeric() || c == '_' => {
                let mut word = c.to_string();
                while let Some(d) = chars.next_if(|d| d.is_alphanumeric() || *d == '_') {
                    word.push(d);
                }
                out.push(word.to_lowercase());
            }
            c => out.push(c.to_string()),
        }
    }
    out
}

/// One `sqlite_master` statement in a canonical form. The engine rewrites a
/// table it alters, moving each column's `REFERENCES` to the end as a table
/// constraint, so a table is given as its columns in order, then its
/// constraints sorted, every reference among them.
fn canonical(sql: &str) -> String {
    let tokens = tokens(sql);
    if tokens[..2] != ["create", "table"] {
        return tokens.join(" ");
    }
    let open = tokens.iter().position(|t| t == "(").expect("a body");
    let mut items: Vec<Vec<String>> = vec![Vec::new()];
    let mut depth = 0;
    let mut end = open;
    for (i, token) in tokens.iter().enumerate().skip(open) {
        match token.as_str() {
            "(" => depth += 1,
            ")" => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            end = i;
            break;
        }
        if i == open {
            continue;
        }
        if depth == 1 && token == "," {
            items.push(Vec::new());
        } else {
            items.last_mut().unwrap().push(token.clone());
        }
    }
    let mut columns = Vec::new();
    let mut constraints = Vec::new();
    for mut item in items {
        if ["foreign", "check", "unique", "primary", "constraint"].contains(&item[0].as_str()) {
            constraints.push(item.join(" "));
            continue;
        }
        if let Some(at) = item.iter().position(|t| t == "references") {
            // `references t (c)`, then any `on update|delete <action>`.
            let close = at + item[at..].iter().position(|t| t == ")").expect("a column");
            let mut stop = close + 1;
            while item.get(stop).is_some_and(|t| t == "on") {
                let two_words = ["set", "no"].contains(&item[stop + 2].as_str());
                stop += if two_words { 4 } else { 3 };
            }
            let reference: Vec<String> = item.drain(at..stop).collect();
            constraints.push(format!(
                "foreign key ( {} ) {}",
                item[0],
                reference.join(" ")
            ));
        }
        columns.push(item.join(" "));
    }
    constraints.sort();
    format!(
        "{}\n  {}\n  {}\n{}",
        tokens[..open].join(" "),
        columns.join("\n  "),
        constraints.join("\n  "),
        tokens[end + 1..].join(" ")
    )
}

/// Every table, index, trigger and view, whole: names, columns in order with
/// their types, defaults and checks, keys, unique and partial indexes,
/// references and their actions, trigger and view bodies.
async fn schema_of(conn: &Connection) -> BTreeMap<String, String> {
    rows(
        conn,
        "SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL",
    )
    .await
    .into_iter()
    .map(|row| (format!("{} {}", row[0], row[1]), canonical(&row[2])))
    .collect()
}

async fn fresh_schema() -> BTreeMap<String, String> {
    let (_db, conn) = memory().await;
    conn.execute_batch(SCHEMA).await.unwrap();
    schema_of(&conn).await
}

/// The anchor with every migration applied is a fresh `schema.sql`.
#[tokio::test]
async fn migrations_match_schema() {
    let fresh = fresh_schema().await;
    let db = open_memory_migrated().await;
    let migrated = schema_of(&db.connect().unwrap()).await;
    for kind in ["table", "index", "trigger", "view"] {
        assert!(
            fresh.keys().any(|name| name.starts_with(kind)),
            "no {kind} was read"
        );
    }
    let names = |schema: &BTreeMap<String, String>| schema.keys().cloned().collect::<Vec<_>>();
    assert_eq!(names(&fresh), names(&migrated), "schema.sql, migrated");
    for (name, want) in &fresh {
        let got = &migrated[name];
        assert_eq!(
            want, got,
            "{name} differs.\n--- schema.sql ---\n{want}\n--- migrated ---\n{got}"
        );
    }
}

/// The comparison sees what a table rebuild can drop without an error.
#[tokio::test]
async fn the_schema_comparison_sees_what_a_rebuild_can_lose() {
    let fresh = fresh_schema().await;
    for (from, to) in [
        // A trigger.
        (
            "CREATE TRIGGER backend_kind_is_fixed",
            "CREATE TRIGGER another_name",
        ),
        // An index's uniqueness, and its condition.
        (
            "CREATE UNIQUE INDEX idx_one_spend_per_credential",
            "CREATE INDEX idx_one_spend_per_credential",
        ),
        ("WHERE relation = 'reply'", "WHERE relation = 'reference'"),
        // A column's uniqueness, default and check.
        (
            "key_hash           TEXT NOT NULL UNIQUE",
            "key_hash           TEXT NOT NULL",
        ),
        (
            "cascade_limit INTEGER NOT NULL DEFAULT 4",
            "cascade_limit INTEGER NOT NULL DEFAULT 5",
        ),
        (
            "CHECK (spend_until <= accept_until)",
            "CHECK (spend_until < accept_until)",
        ),
        // A reference's action, and a reference.
        (
            "REFERENCES participant (id, scope) ON UPDATE CASCADE",
            "REFERENCES participant (id, scope)",
        ),
        (
            "connection_id     TEXT REFERENCES connection(id)",
            "connection_id     TEXT",
        ),
    ] {
        assert!(SCHEMA.contains(from), "schema.sql no longer has `{from}`");
        let (_db, conn) = memory().await;
        conn.execute_batch(&SCHEMA.replacen(from, to, 1))
            .await
            .unwrap();
        assert_ne!(schema_of(&conn).await, fresh, "unseen: `{from}` -> `{to}`");
    }
}

#[test]
fn the_anchor_is_v0_1_0s_schema() {
    use sha2::Digest;
    assert_eq!(hex::encode(sha2::Sha256::digest(ANCHOR)), ANCHOR_SHA256);
}

/// Every file in `schema/migrations` after the anchor is numbered in order and
/// is the migration [`MIGRATIONS`] applies at that place, so none is written
/// and left out.
#[test]
fn every_migration_file_is_applied_in_order() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("schema/migrations");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names.first().map(String::as_str), Some("0000_v0.1.0.sql"));
    assert_eq!(names.len(), MIGRATIONS.len() + 1, "files: {names:?}");
    for (i, name) in names.iter().enumerate().skip(1) {
        assert!(
            name.starts_with(&format!("{i:04}_")) && name.ends_with(".sql"),
            "migration {i} is named {name}"
        );
        let sql = std::fs::read_to_string(dir.join(name)).unwrap();
        assert_eq!(
            sql,
            MIGRATIONS[i - 1],
            "{name} is not MIGRATIONS[{}]",
            i - 1
        );
    }
}

// ---------------------------------------------------------------------------
// A profile's rows
// ---------------------------------------------------------------------------

/// `table key` to the row's columns.
type Rows = BTreeMap<String, BTreeMap<String, String>>;

/// Every row of every table, by its primary key.
async fn rows_of(conn: &Connection) -> Rows {
    let mut out = Rows::new();
    for table in tables(conn).await {
        let info = rows(conn, &format!("PRAGMA table_info('{table}')")).await;
        for row in rows(conn, &format!("SELECT * FROM {table}")).await {
            let key: Vec<&str> = info
                .iter()
                .zip(&row)
                .filter(|(column, _)| column[5] != "0")
                .map(|(_, value)| value.as_str())
                .collect();
            let columns = info.iter().map(|column| column[1].clone());
            let key = format!("{table} {}", key.join(","));
            let twice = out.insert(key.clone(), columns.zip(row.clone()).collect());
            assert!(twice.is_none(), "{key} names two rows");
        }
    }
    out
}

/// How `after` differs from `before` in the rows and columns `before` has,
/// and any row it did not have. A column only one of them has is left out.
fn row_changes(before: &Rows, after: &Rows) -> Vec<String> {
    let mut out = Vec::new();
    for (key, was) in before {
        let Some(is) = after.get(key) else {
            out.push(format!("{key}: gone"));
            continue;
        };
        for (column, was) in was {
            if let Some(is) = is.get(column)
                && is != was
            {
                out.push(format!("{key}.{column}: {was} -> {is}"));
            }
        }
    }
    for key in after.keys().filter(|key| !before.contains_key(*key)) {
        out.push(format!("{key}: new"));
    }
    out
}

/// Every row whose foreign key names no row. The engine's own
/// `PRAGMA foreign_key_check` is not implemented and reports none whatever the
/// database holds, so this asks each key's question itself.
async fn dangling(conn: &Connection) -> Vec<String> {
    let mut out = Vec::new();
    for table in tables(conn).await {
        let mut keys: BTreeMap<String, (String, Vec<(String, String)>)> = BTreeMap::new();
        for row in rows(conn, &format!("PRAGMA foreign_key_list('{table}')")).await {
            let [id, _, parent, from, to] = &row[..5] else {
                unreachable!()
            };
            assert_ne!(to, "NULL", "{table}.{from}: name the referenced column");
            let key = keys.entry(id.clone()).or_default();
            key.0 = parent.clone();
            key.1.push((from.clone(), to.clone()));
        }
        for (parent, pairs) in keys.values() {
            let set: Vec<String> = pairs
                .iter()
                .map(|(from, _)| format!("c.{from} IS NOT NULL"))
                .collect();
            let matched: Vec<String> = pairs
                .iter()
                .map(|(from, to)| format!("p.{to} = c.{from}"))
                .collect();
            let found = rows(
                conn,
                &format!(
                    "SELECT count(*) FROM {table} c WHERE {} AND NOT EXISTS \
                     (SELECT 1 FROM {parent} p WHERE {})",
                    set.join(" AND "),
                    matched.join(" AND ")
                ),
            )
            .await;
            if found[0][0] != "0" {
                out.push(format!("{table} -> {parent}: {}", found[0][0]));
            }
        }
    }
    out
}

/// **A populated profile comes through the migrations.** The fixture has a row
/// in every table of the anchor; nothing in it changes but what [`CHANGED`]
/// lists, and every reference still names a row.
#[tokio::test]
async fn a_populated_profile_is_carried_into_the_current_schema() {
    let (db, conn) = memory().await;
    make_v0_1_0_profile(&conn).await;
    let before = rows_of(&conn).await;
    for table in tables(&conn).await {
        assert!(
            before
                .keys()
                .any(|key| key.split(' ').next() == Some(&table)),
            "the fixture has no row in {table}"
        );
    }
    assert_eq!(dangling(&conn).await, Vec::<String>::new());

    migrate(&conn, ANCHOR_VERSION).await.unwrap();
    assert_eq!(row_changes(&before, &rows_of(&conn).await), CHANGED);
    assert_eq!(dangling(&conn).await, Vec::<String>::new());

    // An ordinary open of it, and then another.
    let conn = connect(&db).await.unwrap();
    initialize(&conn).await.unwrap();
    let settled = rows_of(&conn).await;
    initialize(&conn).await.unwrap();
    assert_eq!(row_changes(&settled, &rows_of(&conn).await), [""; 0]);
}

/// **0010 retires what was held under the earlier calendar's keys**: nothing
/// more is spent under them, what was unspent shows as expired as of now, a
/// spend still waiting for its refund is not waited for, an issuance still
/// waiting for its answer bars no new one, and no epoch has a key recorded. A
/// key that had already lapsed keeps its dates.
#[tokio::test]
async fn credentials_of_the_earlier_calendar_are_retired() {
    let (db, conn) = memory().await;
    make_v0_1_0_profile(&conn).await;
    conn.execute_batch(
        "INSERT INTO issuer_key (backend_id, id, params_hash, public_key_data, params_data,
                                 spend_until, accept_until, created_at)
             VALUES ('eidola', 'lapsed', 'params', x'01', x'02', 100, 200, 10);
         UPDATE issuer_key SET spend_until = 32000000000000, accept_until = 32000000000100
             WHERE id = 'key-1';
         INSERT INTO pre_credential (id, backend_id, type, issuer_key_id, data, credits,
                                     idempotency_key, issuance_request, account_id, created_at)
             VALUES ('issued-2', 'eidola', 'issuance', 'key-1', x'03', 500, randomblob(32), x'04',
                     'acct-1', 11);
         INSERT INTO credential (nonce, backend_id, pre_credential_id, issuer_key_id, data,
                                 credits, generation, created_at)
             VALUES ('in-flight', 'eidola', 'issued-2', 'key-1', x'07', 500, 0, 11);
         INSERT INTO spend_group (id, backend_id, created_at) VALUES ('group-2', 'eidola', 12);
         INSERT INTO pre_credential (id, backend_id, type, credential_nonce, issuer_key_id, data,
                                     spend_amount, spend_proof_data, spend_group, created_at)
             VALUES ('refund-2', 'eidola', 'refund', 'in-flight', 'key-1', x'08', 40, x'09',
                     'group-2', 12);",
    )
    .await
    .unwrap();
    const STATES: &str = "SELECT nonce, state FROM credential_lifecycle ORDER BY nonce";
    assert_eq!(
        rows(&conn, STATES).await,
        [
            ["in-flight", "spending"],
            ["spent", "spent"],
            ["unspent", "active"]
        ]
    );

    let clock = async || -> i64 {
        rows(&conn, "SELECT strftime('%s', 'now') * 1000").await[0][0]
            .parse()
            .unwrap()
    };
    let before = clock().await;
    migrate(&conn, ANCHOR_VERSION).await.unwrap();
    let after = clock().await;
    let conn = connect(&db).await.unwrap();

    for state in rows(&conn, STATES).await {
        assert_eq!(state[1], "expired", "{state:?}");
    }
    let in_flight = list_spending_credentials(&conn, "eidola").await.unwrap();
    assert_eq!(in_flight.len(), 0);
    let pending = list_pending_issuances(&conn, "eidola", after)
        .await
        .unwrap();
    assert_eq!(pending.len(), 0);
    let keys = rows(
        &conn,
        "SELECT id, spend_until, accept_until FROM issuer_key ORDER BY id",
    )
    .await;
    assert_eq!(keys.len(), 2);
    for deadline in &keys[0][1..] {
        let deadline: i64 = deadline.parse().unwrap();
        assert!((before..=after).contains(&deadline), "{deadline}");
    }
    assert_eq!(keys[1], ["lapsed", "100", "200"]);
    let recorded = rows(&conn, "SELECT count(*) FROM issuer_key_epoch").await;
    assert_eq!(recorded, [["0"]]);
}

/// **0008 moves a delegation's ending out of the note it was kept in**, and
/// leaves every note a person wrote, including one that only mentions the
/// marker.
#[tokio::test]
async fn an_ending_kept_in_a_note_moves_to_its_own_column() {
    let (db, conn) = memory().await;
    make_v0_1_0_profile(&conn).await;
    let edges = [
        ("eidola:delegation/concluded", "NULL", "concluded"),
        (
            "eidola:delegation/paused/4/4/truncated",
            "NULL",
            "paused/4/4/truncated",
        ),
        ("eidola:delegation/failed/funding", "NULL", "failed/funding"),
        ("see here", "see here", "NULL"),
        ("concluded", "concluded", "NULL"),
        (
            "an eidola:delegation/concluded marker",
            "an eidola:delegation/concluded marker",
            "NULL",
        ),
        (
            "Eidola:Delegation/concluded",
            "Eidola:Delegation/concluded",
            "NULL",
        ),
    ];
    for (i, (note, _, _)) in edges.iter().enumerate() {
        conn.execute(
            "INSERT INTO action_antecedent \
             (action_id, antecedent_action_id, ordinal, relation, annotation) \
             VALUES ('answer', 'ask', ?1, 'reference', ?2)",
            (100 + i as i64, note.to_string()),
        )
        .await
        .unwrap();
    }

    migrate(&conn, ANCHOR_VERSION).await.unwrap();

    let moved = rows(
        &conn,
        "SELECT annotation, delegation_end FROM action_antecedent \
         WHERE ordinal >= 100 ORDER BY ordinal",
    )
    .await;
    let want: Vec<Vec<String>> = edges
        .iter()
        .map(|(_, note, end)| vec![note.to_string(), end.to_string()])
        .collect();
    assert_eq!(moved, want);

    // And the endings read back as what they were written as.
    let conn = connect(&db).await.unwrap();
    let ends: Vec<Option<DelegationEnd>> = reference_antecedents(&conn, "answer")
        .await
        .unwrap()
        .into_iter()
        .filter(|edge| edge.ordinal >= 100)
        .map(|edge| edge.delegation_end)
        .collect();
    assert_eq!(
        ends[..4],
        [
            Some(DelegationEnd::Concluded { truncated: false }),
            Some(DelegationEnd::Paused {
                depth: 4,
                limit: 4,
                truncated: true,
            }),
            Some(DelegationEnd::TurnFailed {
                reason: crate::DelegationFailure::Funding,
            }),
            None,
        ]
    );
}

#[tokio::test]
async fn a_dangling_reference_is_seen() {
    let (_db, conn) = memory().await;
    make_v0_1_0_profile(&conn).await;
    conn.execute("PRAGMA foreign_keys = OFF", ()).await.unwrap();
    conn.execute("DELETE FROM action WHERE id = 'ask'", ())
        .await
        .unwrap();
    let found = dangling(&conn).await;
    assert!(
        found
            .iter()
            .any(|line| line == "content_block -> action: 2"),
        "{found:?}"
    );
}

// ---------------------------------------------------------------------------
// The backup, and what a failure leaves
// ---------------------------------------------------------------------------

/// A data directory holding the fixture, closed.
async fn fixture_profile() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_v0_1_0_profile(dir.path()).await;
    dir
}

fn backup_names(dir: &Path) -> Vec<String> {
    backups(dir)
        .unwrap()
        .iter()
        .map(|path| path.file_name().unwrap().to_str().unwrap().to_string())
        .collect()
}

/// **A migration leaves the profile it found beside the one it made**, whole
/// and its owner's alone, until the first open a week later.
#[tokio::test]
async fn the_profile_is_backed_up_before_a_migration() {
    let dir = fixture_profile().await;
    let path = dir.path().join("eidola.db");
    let (schema, before) = {
        let (_db, conn) = open_file(&path).await;
        (schema_of(&conn).await, rows_of(&conn).await)
    };
    std::fs::write(dir.path().join("eidola.db.v31.backup"), "an earlier one").unwrap();
    std::fs::write(dir.path().join(BACKUP_PARTIAL), "cut short").unwrap();

    {
        let db = open(dir.path()).await.unwrap();
        let conn = db.connect().unwrap();
        assert_eq!(get_user_version(&conn).await.unwrap(), LATEST_VERSION);
    }
    assert_eq!(backup_names(dir.path()), ["eidola.db.v32.backup"]);
    assert!(!dir.path().join(BACKUP_PARTIAL).exists());
    let backup = dir.path().join("eidola.db.v32.backup");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&backup).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    // The copy is the whole profile as it was, but for the cache key, which is
    // nowhere in its bytes: put in place, it opens.
    let key = &before["prefix_cache_key home,guest"]["key_bytes"];
    let key = hex::decode(key.trim_start_matches("x'").trim_end_matches('\'')).unwrap();
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        let path = entry.unwrap().path();
        let bytes = std::fs::read(&path).unwrap();
        assert!(!bytes.windows(32).any(|w| w == key), "a key in {path:?}");
    }
    let restored = tempfile::tempdir().unwrap();
    std::fs::copy(&backup, restored.path().join("eidola.db")).unwrap();
    {
        let (_db, conn) = open_file(&restored.path().join("eidola.db")).await;
        assert_eq!(get_user_version(&conn).await.unwrap(), ANCHOR_VERSION);
        assert_eq!(schema_of(&conn).await, schema);
        assert_eq!(
            row_changes(&before, &rows_of(&conn).await),
            ["prefix_cache_key home,guest: gone"]
        );
    }
    open(restored.path()).await.unwrap();

    // Kept for a week, through every open, then deleted.
    let made_days_ago = |days: u64| {
        std::fs::File::options()
            .write(true)
            .open(&backup)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(days * 24 * 60 * 60))
            .unwrap();
    };
    made_days_ago(6);
    open(dir.path()).await.unwrap();
    assert!(backup.exists(), "deleted within the week");
    made_days_ago(8);
    open(dir.path()).await.unwrap();
    assert!(!backup.exists(), "kept past the week");
    assert!(path.exists());
}

/// Cache keys are forgotten whole or not at all: a delete that fails leaves
/// the keys as they were, never overwritten rows that would be sent as keys.
#[tokio::test]
async fn cache_keys_are_never_left_overwritten() {
    let (_db, conn) = memory().await;
    make_v0_1_0_profile(&conn).await;
    let before = rows_of(&conn).await;
    conn.execute_batch(
        "CREATE TRIGGER refuse BEFORE DELETE ON prefix_cache_key
         BEGIN SELECT RAISE(ABORT, 'refused'); END;",
    )
    .await
    .unwrap();
    forget_every_cache_key(&conn).await.expect_err("refused");
    assert_eq!(row_changes(&before, &rows_of(&conn).await), [""; 0]);
    conn.execute("DROP TRIGGER refuse", ()).await.unwrap();
    forget_every_cache_key(&conn).await.unwrap();
    assert_eq!(
        row_changes(&before, &rows_of(&conn).await),
        ["prefix_cache_key home,guest: gone"]
    );
}

/// A new profile, and one already current, has nothing to back up.
#[tokio::test]
async fn an_open_without_a_migration_makes_no_backup() {
    let dir = tempfile::tempdir().unwrap();
    for _ in 0..2 {
        open(dir.path()).await.unwrap();
        assert!(backup_names(dir.path()).is_empty());
    }
}

/// **No backup, no migration.** A copy that cannot be made refuses the open and
/// leaves the profile at its version.
#[tokio::test]
async fn a_profile_that_cannot_be_backed_up_is_not_migrated() {
    let dir = fixture_profile().await;
    std::fs::create_dir(dir.path().join(BACKUP_PARTIAL)).unwrap();
    let refused = open(dir.path()).await.expect_err("no backup could be made");
    assert!(
        refused.to_string().contains("did not upgrade it"),
        "{refused}"
    );
    let (_db, conn) = open_file(&dir.path().join("eidola.db")).await;
    assert_eq!(get_user_version(&conn).await.unwrap(), ANCHOR_VERSION);
}

/// **A migration that fails leaves the profile as the earlier build wrote
/// it**, even when migrations before it in the same upgrade succeeded.
#[tokio::test]
async fn a_failed_migration_leaves_the_profile_as_it_was() {
    let dir = fixture_profile().await;
    let path = dir.path().join("eidola.db");
    let (schema, before) = {
        let (_db, conn) = open_file(&path).await;
        let found = (schema_of(&conn).await, rows_of(&conn).await);
        let broken = "DELETE FROM credential; INSERT INTO no_such_table VALUES (1);";
        let failed = run_migrations(&conn, ANCHOR_VERSION, &[MIGRATIONS[0], broken])
            .await
            .expect_err("the second migration fails");
        assert!(failed.to_string().contains("left as it was"), "{failed}");
        found
    };
    let (_db, conn) = open_file(&path).await;
    assert_eq!(get_user_version(&conn).await.unwrap(), ANCHOR_VERSION);
    assert_eq!(schema_of(&conn).await, schema);
    assert_eq!(row_changes(&before, &rows_of(&conn).await), [""; 0]);
    migrate(&conn, ANCHOR_VERSION).await.unwrap();
}

/// A first open that does not finish leaves an empty database, which the next
/// one makes whole.
#[tokio::test]
async fn an_unfinished_first_open_leaves_nothing_behind() {
    let (_db, conn) = memory().await;
    apply_schema(
        &conn,
        &[SCHEMA, "INSERT INTO no_such_table VALUES (1);"],
        LATEST_VERSION,
    )
    .await
    .expect_err("the second batch fails");
    assert_eq!(get_user_version(&conn).await.unwrap(), 0);
    assert!(schema_of(&conn).await.is_empty());
    initialize(&conn).await.unwrap();
}

// ---------------------------------------------------------------------------
// Versions this build cannot read
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_database_from_a_newer_build_is_refused() {
    let (_db, conn) = memory().await;
    set_user_version(&conn, LATEST_VERSION + 1).await.unwrap();
    let msg = initialize(&conn)
        .await
        .expect_err("a newer schema is refused")
        .to_string();
    assert!(msg.contains("newer build"), "{msg}");
    assert_eq!(get_user_version(&conn).await.unwrap(), LATEST_VERSION + 1);
}

/// A profile too old to upgrade is refused untouched, and its reader is never
/// told to delete it: it may hold their wallet.
#[tokio::test]
async fn a_database_from_before_the_anchor_is_refused() {
    let (_db, conn) = memory().await;
    set_user_version(&conn, ANCHOR_VERSION - 1).await.unwrap();
    let msg = initialize(&conn)
        .await
        .expect_err("an older schema is refused")
        .to_string();
    assert!(
        msg.contains("from before v0.1.0") && msg.contains("Nothing in it was changed"),
        "{msg}"
    );
    assert!(!msg.contains("delete"), "{msg}");
    assert_eq!(get_user_version(&conn).await.unwrap(), ANCHOR_VERSION - 1);
}

// ---------------------------------------------------------------------------
// What each migration does
// ---------------------------------------------------------------------------

/// **A v0.1.0 Record is carried into the current schema.** Requests keep
/// the destination their connection named; a connection that passed no
/// attestation is gone and no request names it; an attested one stays,
/// with every request it carried. The seeds and foreign keys of an
/// ordinary open hold afterwards.
#[tokio::test]
async fn a_v0_1_0_record_is_carried_into_the_current_schema() {
    let db = Builder::new_local(":memory:").build().await.unwrap();
    let conn = db.connect().unwrap();
    conn.execute_batch(ANCHOR).await.unwrap();
    set_user_version(&conn, ANCHOR_VERSION).await.unwrap();
    conn.execute_batch(
        "INSERT INTO provider (id, name, kind, created_at) VALUES ('p', 'Eidola', 'inference', 1);
         INSERT INTO attestation (hash, doc, created_at) VALUES ('h', x'00', 1);
         INSERT INTO connection (id, provider_id, base_url, transport, attestation_hash, opened_at, closed_at, created_at)
             VALUES ('attested', 'p', 'https://gateway.example', 'tor', 'h', 1, 2, 1),
                    ('plain', 'p', 'https://accounts.example', 'clearnet', NULL, 1, NULL, 1);
         INSERT INTO request (id, connection_id, method, path, request_at, created_at) VALUES
             ('r-attested', 'attested', 'POST', '/v1/chat/completions', 1, 1),
             ('r-plain', 'plain', 'GET', '/v1/models', 1, 1),
             ('r-none', NULL, 'POST', '/v1/chat/completions', 1, 1);",
    )
    .await
    .unwrap();

    let conn = connect(&db).await.unwrap();
    initialize(&conn).await.unwrap();
    assert_eq!(get_user_version(&conn).await.unwrap(), LATEST_VERSION);

    let mut rows = conn
        .query(
            "SELECT id, connection_id, origin, transport FROM request ORDER BY id",
            (),
        )
        .await
        .unwrap();
    let mut requests = Vec::new();
    while let Some(row) = rows.next().await.unwrap() {
        requests.push((
            row.get::<String>(0).unwrap(),
            row.get::<Option<String>>(1).unwrap(),
            row.get::<Option<String>>(2).unwrap(),
            row.get::<Option<String>>(3).unwrap(),
        ));
    }
    let some = |s: &str| Some(s.to_string());
    assert_eq!(
        requests,
        vec![
            (
                "r-attested".into(),
                some("attested"),
                some("https://gateway.example"),
                some("tor")
            ),
            ("r-none".into(), None, None, None),
            (
                "r-plain".into(),
                None,
                some("https://accounts.example"),
                some("clearnet")
            ),
        ]
    );

    let mut rows = conn
        .query(
            "SELECT id, base_url, transport, attestation_hash FROM connection",
            (),
        )
        .await
        .unwrap();
    let row = rows.next().await.unwrap().expect("the attested connection");
    assert_eq!(row.get::<String>(0).unwrap(), "attested");
    assert_eq!(row.get::<String>(1).unwrap(), "https://gateway.example");
    assert_eq!(row.get::<String>(3).unwrap(), "h");
    assert!(
        rows.next().await.unwrap().is_none(),
        "the plain one is gone"
    );

    // Foreign keys are on again: a request naming no connection that
    // exists is refused.
    let dangling = conn
        .execute(
            "INSERT INTO request (id, connection_id, method, path, request_at, created_at) \
             VALUES ('r-dangling', 'plain', 'GET', '/', 1, 1)",
            (),
        )
        .await;
    assert!(
        dangling.is_err(),
        "foreign keys are enforced after a migration"
    );

    // Reopening is an ordinary open of a current database.
    initialize(&conn).await.unwrap();
}

/// **A profile as v0.1.1 left it opens, and keeps its wallet and its
/// proxy keys.** v0.1.1's schema is v0.1.0's, the anchor. Every key it
/// held, live or revoked, comes through with its settings, and drops a
/// request's unknown members until its reader says otherwise.
#[tokio::test]
async fn a_v0_1_1_profile_keeps_its_wallet_and_proxy_keys() {
    let db = Builder::new_local(":memory:").build().await.unwrap();
    let conn = db.connect().unwrap();
    conn.execute_batch(ANCHOR).await.unwrap();
    set_user_version(&conn, ANCHOR_VERSION).await.unwrap();
    conn.execute_batch(
        "INSERT INTO backend (id, kind, display_name, base_url, role, created_at, updated_at)
             VALUES ('eidola', 'eidola', 'Eidola', 'https://gateway.example', 'gateway', 1, 1);
         INSERT INTO issuer_key (backend_id, id, params_hash, public_key_data, params_data,
                                 spend_until, accept_until, created_at)
             VALUES ('eidola', 'k1', 'h', x'01', x'02', 10, 20, 1);
         INSERT INTO pre_credential (id, backend_id, type, issuer_key_id, data, credits,
                                     idempotency_key, issuance_request, account_id, created_at)
             VALUES ('pc', 'eidola', 'issuance', 'k1', x'03', 500, zeroblob(32), x'04', 'a', 1);
         INSERT INTO credential (nonce, backend_id, pre_credential_id, issuer_key_id, data,
                                 credits, created_at)
             VALUES ('n1', 'eidola', 'pc', 'k1', x'05', 500, 2);
         INSERT INTO proxy_key (id, label, prefix, key_hash, created_at, last_used_at,
                                revoked_at, auto_prompt_cache)
             VALUES ('live', 'editor', 'eid_a', 'h-live', 1, 5, NULL, 1),
                    ('gone', 'old', 'eid_b', 'h-gone', 2, NULL, 9, 0);",
    )
    .await
    .unwrap();

    let conn = connect(&db).await.unwrap();
    initialize(&conn).await.unwrap();
    assert_eq!(get_user_version(&conn).await.unwrap(), LATEST_VERSION);

    let mut rows = conn
        .query("SELECT nonce, credits, data FROM credential", ())
        .await
        .unwrap();
    let row = rows.next().await.unwrap().expect("the credential");
    assert_eq!(row.get::<String>(0).unwrap(), "n1");
    assert_eq!(row.get::<i64>(1).unwrap(), 500);
    assert_eq!(row.get::<Vec<u8>>(2).unwrap(), vec![5]);
    assert!(rows.next().await.unwrap().is_none());

    let keys = list_proxy_keys(&conn).await.unwrap();
    let summary: Vec<_> = keys
        .iter()
        .map(|k| {
            (
                k.id.as_str(),
                k.label.as_str(),
                k.last_used_at,
                k.revoked_at,
                k.auto_prompt_cache,
                k.strict_fields,
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            ("gone", "old", None, Some(9), false, false),
            ("live", "editor", Some(5), None, true, false),
        ]
    );
    let live = find_live_proxy_key(&conn, "h-live").await.unwrap().unwrap();
    assert!(!live.strict_fields && live.auto_prompt_cache);
    assert!(
        set_proxy_key_strict_fields(&conn, "live", true)
            .await
            .unwrap()
    );
    assert!(
        !set_proxy_key_strict_fields(&conn, "gone", true)
            .await
            .unwrap()
    );
    let live = find_live_proxy_key(&conn, "h-live").await.unwrap().unwrap();
    assert!(live.strict_fields);

    // Reopening is an ordinary open of a current database.
    initialize(&conn).await.unwrap();
}

/// **A v0.1.1 profile's agents come through at their models' own
/// reasoning, and can then be set.** Its wallet comes through beside them.
#[tokio::test]
async fn a_v0_1_1_profiles_agents_keep_their_models_reasoning() {
    let db = Builder::new_local(":memory:").build().await.unwrap();
    let conn = db.connect().unwrap();
    conn.execute_batch(ANCHOR).await.unwrap();
    set_user_version(&conn, ANCHOR_VERSION).await.unwrap();
    conn.execute_batch(
        "INSERT INTO backend (id, kind, display_name, base_url, role, created_at, updated_at)
             VALUES ('eidola', 'eidola', 'Eidola', 'https://gateway.example', 'gateway', 1, 1);
         INSERT INTO issuer_key (backend_id, id, params_hash, public_key_data, params_data,
                                 spend_until, accept_until, created_at)
             VALUES ('eidola', 'k1', 'h', x'01', x'02', 10, 20, 1);
         INSERT INTO pre_credential (id, backend_id, type, issuer_key_id, data, credits,
                                     idempotency_key, issuance_request, account_id, created_at)
             VALUES ('pc', 'eidola', 'issuance', 'k1', x'03', 500, zeroblob(32), x'04', 'a', 1);
         INSERT INTO credential (nonce, backend_id, pre_credential_id, issuer_key_id, data,
                                 credits, created_at)
             VALUES ('n1', 'eidola', 'pc', 'k1', x'05', 500, 2);
         INSERT INTO participant (id, scope, kind, label, model_ref, system_prompt,
                                  notify_policy, created_at)
             VALUES ('ada', 'global', 'agent', 'Ada', 'qwen@eidola', 'Be brief.', 'human', 3);",
    )
    .await
    .unwrap();

    let conn = connect(&db).await.unwrap();
    initialize(&conn).await.unwrap();
    assert_eq!(get_user_version(&conn).await.unwrap(), LATEST_VERSION);

    let ada = get_participant(&conn, "ada").await.unwrap().unwrap();
    assert_eq!(
        (
            ada.persona.label.as_str(),
            ada.persona.model_ref.as_deref(),
            ada.persona.system_prompt.as_deref(),
            ada.persona.notify_policy.as_str(),
            ada.persona.reasoning_effort,
        ),
        ("Ada", Some("qwen@eidola"), Some("Be brief."), "human", None)
    );

    let set = |effort| PersonaWrite {
        reasoning_effort: Some(effort),
        ..PersonaWrite::default()
    };
    assert!(
        set(Some(ReasoningEffort::High))
            .apply(&conn, "ada", 4)
            .await
            .unwrap()
    );
    let ada = get_participant(&conn, "ada").await.unwrap().unwrap();
    assert_eq!(ada.persona.reasoning_effort, Some(ReasoningEffort::High));
    assert!(set(None).apply(&conn, "ada", 5).await.unwrap());
    let ada = get_participant(&conn, "ada").await.unwrap().unwrap();
    assert_eq!(ada.persona.reasoning_effort, None);
    // Only OpenAI's levels are stored.
    assert!(
        conn.execute(
            "UPDATE participant SET reasoning_effort = 'max' WHERE id = 'ada'",
            ()
        )
        .await
        .is_err()
    );

    let mut rows = conn
        .query("SELECT nonce, credits FROM credential", ())
        .await
        .unwrap();
    let row = rows.next().await.unwrap().expect("the credential");
    assert_eq!(row.get::<String>(0).unwrap(), "n1");
    assert_eq!(row.get::<i64>(1).unwrap(), 500);
    assert!(rows.next().await.unwrap().is_none());

    initialize(&conn).await.unwrap();
}

/// **A profile as v0.1.1 left it opens with its wallet, and its
/// participants unseeded.** Every existing participant reads with no seed
/// (its turns draw a fresh one per request, as before); a seed can then
/// be set and cleared, and the column refuses one no backend takes.
#[tokio::test]
async fn a_v0_1_1_profile_keeps_its_wallet_and_its_participants_unseeded() {
    let db = Builder::new_local(":memory:").build().await.unwrap();
    let conn = db.connect().unwrap();
    conn.execute_batch(ANCHOR).await.unwrap();
    set_user_version(&conn, ANCHOR_VERSION).await.unwrap();
    conn.execute_batch(
        "INSERT INTO backend (id, kind, display_name, base_url, role, created_at, updated_at)
             VALUES ('eidola', 'eidola', 'Eidola', 'https://gateway.example', 'gateway', 1, 1);
         INSERT INTO issuer_key (backend_id, id, params_hash, public_key_data, params_data,
                                 spend_until, accept_until, created_at)
             VALUES ('eidola', 'k1', 'h', x'01', x'02', 10, 20, 1);
         INSERT INTO pre_credential (id, backend_id, type, issuer_key_id, data, credits,
                                     idempotency_key, issuance_request, account_id, created_at)
             VALUES ('pc', 'eidola', 'issuance', 'k1', x'03', 500, zeroblob(32), x'04', 'a', 1);
         INSERT INTO credential (nonce, backend_id, pre_credential_id, issuer_key_id, data,
                                 credits, created_at)
             VALUES ('n1', 'eidola', 'pc', 'k1', x'05', 500, 2);
         INSERT INTO participant (id, scope, kind, label, model_ref, system_prompt,
                                  notify_policy, role, created_at)
             VALUES ('agent', 'global', 'agent', 'Critic', 'm', 'Be terse.',
                     'human', 'member', 3);",
    )
    .await
    .unwrap();

    let conn = connect(&db).await.unwrap();
    initialize(&conn).await.unwrap();
    assert_eq!(get_user_version(&conn).await.unwrap(), LATEST_VERSION);

    let mut rows = conn
        .query("SELECT nonce, credits, data FROM credential", ())
        .await
        .unwrap();
    let row = rows.next().await.unwrap().expect("the credential");
    assert_eq!(row.get::<String>(0).unwrap(), "n1");
    assert_eq!(row.get::<i64>(1).unwrap(), 500);
    assert_eq!(row.get::<Vec<u8>>(2).unwrap(), vec![5]);
    assert!(rows.next().await.unwrap().is_none());

    let agent = get_participant(&conn, "agent").await.unwrap().unwrap();
    assert_eq!(
        (
            agent.persona.label.as_str(),
            agent.persona.system_prompt.as_deref(),
            agent.seed
        ),
        ("Critic", Some("Be terse."), None)
    );
    let seed_write = |seed| PersonaWrite {
        seed: Some(seed),
        ..Default::default()
    };
    assert!(
        seed_write(Some(MAX_PARTICIPANT_SEED))
            .apply(&conn, "agent", 4)
            .await
            .unwrap()
    );
    let agent = get_participant(&conn, "agent").await.unwrap().unwrap();
    assert_eq!(agent.seed, Some(MAX_PARTICIPANT_SEED));
    assert!(seed_write(None).apply(&conn, "agent", 5).await.unwrap());
    assert_eq!(
        get_participant(&conn, "agent").await.unwrap().unwrap().seed,
        None
    );
    for out_of_range in [-1, i64::from(u32::MAX)] {
        assert!(
            conn.execute(
                "UPDATE participant SET seed = ?1 WHERE id = 'agent'",
                (Value::Integer(out_of_range),),
            )
            .await
            .is_err(),
            "{out_of_range}"
        );
    }

    // Reopening is an ordinary open of a current database.
    initialize(&conn).await.unwrap();
}

// ---------------------------------------------------------------------------
// 0009: a turn's output as items
// ---------------------------------------------------------------------------

/// Conversations as every version since v0.1.0 wrote them: two branches under
/// one answer, a tool round that reasoned and narrated, answers cut off after
/// some text and before any, a regenerated one, and a room opened from one.
const CONVERSATIONS: &str = "
    INSERT INTO space (id, title, linkability, created_at) VALUES ('talk', 'Talk', 'unlinked', 40);
    INSERT INTO space_participant (space_id, participant_id, participant_scope, role, joined_at) VALUES
        ('talk', 'user', 'global', 'owner', 40), ('talk', 'helper', 'global', 'member', 40);
    INSERT INTO space (id, parent_space_id, title, linkability, created_at)
        VALUES ('room', 'talk', 'A room', 'unlinked', 50);
    INSERT INTO space_participant (space_id, participant_id, participant_scope, role, joined_at)
        VALUES ('room', 'helper', 'global', 'member', 50);
    INSERT INTO action (id, space_id, participant_id, participant_scope, item_id, action_type, status, truncated, resumable, created_at) VALUES
        ('t-ask', 'talk', 'user', 'global', 't-ask', 'user_input', 'complete', 0, 0, 41),
        ('t-call', 'talk', 'helper', 'global', 't-call', 'tool_call', 'complete', 0, 0, 42),
        ('t-result', 'talk', 'helper', 'global', 't-result', 'tool_result', 'error', 0, 0, 43),
        ('t-answer', 'talk', 'helper', 'global', 't-answer', 'inference', 'complete', 0, 0, 44),
        ('t-left', 'talk', 'user', 'global', 't-left', 'user_input', 'complete', 0, 0, 45),
        ('t-right', 'talk', 'user', 'global', 't-right', 'user_input', 'complete', 0, 0, 46),
        ('t-cut', 'talk', 'helper', 'global', 't-cut', 'inference', 'complete', 1, 1, 47),
        ('t-thinking', 'talk', 'helper', 'global', 't-thinking', 'inference', 'complete', 1, 1, 48),
        ('r-brief', 'room', 'helper', 'global', 'r-brief', 'brief', 'complete', 0, 0, 51),
        ('r-answer', 'room', 'helper', 'global', 'r-answer', 'inference', 'complete', 0, 0, 52);
    INSERT INTO action (id, space_id, participant_id, participant_scope, item_id, supersedes_action_id, supersedes_item_id, action_type, created_at)
        VALUES ('t-again', 'talk', 'helper', 'global', 't-answer', 't-answer', 't-answer', 'inference', 49);
    INSERT INTO action_antecedent (action_id, antecedent_action_id, ordinal, relation) VALUES
        ('t-call', 't-ask', 0, 'reply'), ('t-result', 't-call', 0, 'reply'),
        ('t-answer', 't-ask', 0, 'reply'), ('t-again', 't-ask', 0, 'reply'),
        ('t-left', 't-answer', 0, 'reply'), ('t-right', 't-answer', 0, 'reply'),
        ('t-cut', 't-left', 0, 'reply'), ('t-thinking', 't-right', 0, 'reply'),
        ('r-answer', 'r-brief', 0, 'reply');
    INSERT INTO content_block (id, action_id, ordinal, block_type, text_content, tool_name, tool_call_id, data) VALUES
        ('b01', 't-ask', 0, 'text', 'What is the tide?', NULL, NULL, NULL),
        ('b02', 't-call', 0, 'thinking', 'Two sources,
  then compare.', NULL, NULL, NULL),
        ('b03', 't-call', 1, 'text', 'Looking it up — twice.', NULL, NULL, NULL),
        ('b04', 't-call', 2, 'tool_use', NULL, 'search', 'c1', '{\"q\": \"tide\" }'),
        ('b05', 't-call', 3, 'tool_use', NULL, 'search', 'c2', ''),
        ('b06', 't-result', 0, 'tool_result', 'High at noon.', NULL, 'c1', NULL),
        ('b07', 't-result', 1, 'tool_result', 'error: no query', NULL, 'c2', NULL),
        ('b08', 't-answer', 0, 'thinking', 'One worked.', NULL, NULL, NULL),
        ('b09', 't-answer', 1, 'text', 'High at **noon**.', NULL, NULL, NULL),
        ('b10', 't-left', 0, 'text', 'Why?', NULL, NULL, NULL),
        ('b11', 't-right', 0, 'text', 'And low?', NULL, NULL, NULL),
        ('b12', 't-cut', 0, 'thinking', 'The moon.', NULL, NULL, NULL),
        ('b13', 't-cut', 1, 'text', 'The moon pulls ', NULL, NULL, NULL),
        ('b14', 't-thinking', 0, 'thinking', 'Half a period la', NULL, NULL, NULL),
        ('b15', 't-again', 0, 'text', 'At noon.', NULL, NULL, NULL),
        ('b16', 'r-brief', 0, 'text', 'Explain tides.', NULL, NULL, NULL),
        ('b17', 'r-answer', 0, 'text', 'They rise and fall. 🌊', NULL, NULL, NULL);
    INSERT INTO context_assembly (id, action_id, created_at) VALUES ('t-assembly', 't-answer', 44);
    INSERT INTO context_assembly_action (context_assembly_id, action_id, position) VALUES
        ('t-assembly', 't-ask', 0), ('t-assembly', 't-call', 1), ('t-assembly', 't-result', 2);
    INSERT INTO prefix_cache_key (space_id, participant_id, backend_id, model, trust_domain, generation, key_bytes, created_at, last_used_at, resume_prompt_digest, resume_message_count, resume_prompt_tokens)
        VALUES ('talk', 'helper', 'eidola', 'model-a', 'domain', 1, randomblob(32), 44, 44, zeroblob(32), 3, 900);
";

/// Where 0009, which made conversations items, is in [`MIGRATIONS`].
const ITEMS: usize = 8;

/// The fixture and [`CONVERSATIONS`], at the schema `migrations` of the
/// anchor's reach.
async fn with_conversations(conn: &Connection, migrations: usize) -> i64 {
    make_v0_1_0_profile(conn).await;
    if migrations > 0 {
        run_migrations(conn, ANCHOR_VERSION, &MIGRATIONS[..migrations])
            .await
            .unwrap();
    }
    conn.execute_batch(CONVERSATIONS).await.unwrap();
    get_user_version(conn).await.unwrap()
}

/// **Every conversation comes through to items**, from the oldest schema and
/// from the one before 0009: no row or value of them differs, and each turn reads back as
/// the items it was, a cut-off one as what its continuation goes on from.
#[tokio::test]
async fn conversations_are_carried_into_items() {
    use crate::turn_items::{chat_messages, said, values};
    for migrated in [0, ITEMS] {
        let (_db, conn) = memory().await;
        let version = with_conversations(&conn, migrated).await;
        let before = rows_of(&conn).await;
        migrate(&conn, version).await.unwrap();
        let changed = row_changes(&before, &rows_of(&conn).await);
        let expected: Vec<&str> = CHANGED
            .iter()
            .copied()
            .filter(|change| migrated == 0 || change.starts_with("issuer_key"))
            .collect();
        assert_eq!(changed, expected);
        assert_eq!(dangling(&conn).await, Vec::<String>::new());

        let given = rows(
            &conn,
            "SELECT count(*) FROM content_block WHERE phase IS NOT NULL \
             OR tool_namespace IS NOT NULL OR token_lengths IS NOT NULL",
        )
        .await;
        assert_eq!(given[0][0], "0", "nothing is said that was not known");

        let call = values(&action_items(&conn, "t-call").await.unwrap());
        assert_eq!(
            call,
            [
                serde_json::json!({"type": "reasoning", "content": "Two sources,\n  then compare."}),
                serde_json::json!({"type": "message", "role": "assistant", "content": "Looking it up — twice."}),
                serde_json::json!({"type": "function_call", "call_id": "c1", "name": "search", "arguments": "{\"q\": \"tide\" }"}),
                serde_json::json!({"type": "function_call", "call_id": "c2", "name": "search", "arguments": ""}),
            ]
        );
        let cut = continuation_source(&conn, "t-cut").await.unwrap().unwrap();
        assert!(cut.truncated && cut.resumable);
        let said: Vec<_> = cut.items.iter().filter_map(said).collect();
        assert_eq!(said, ["The moon.", "The moon pulls "]);
        let thinking = continuation_source(&conn, "t-thinking").await.unwrap();
        assert_eq!(thinking.unwrap().items.len(), 1);

        // The tool round is replayed as the version before replayed it.
        let blocks = assembly_trace_blocks(&conn, "t-answer").await.unwrap();
        let (trace, ids) = crate::trace_items(&blocks, &mut Default::default());
        assert_eq!(ids, ["t-call", "t-result"]);
        let call = |id: &str, arguments: &str| {
            serde_json::json!({"id": id, "type": "function",
                "function": {"name": "search", "arguments": arguments}})
        };
        assert_eq!(
            chat_messages(&trace, &Default::default()),
            [
                serde_json::json!({"role": "assistant", "content": "Looking it up — twice.",
                    "tool_calls": [call("c1", "{\"q\": \"tide\" }"), call("c2", "{}")]}),
                serde_json::json!({"role": "tool", "tool_call_id": "c1", "content": "High at noon."}),
                serde_json::json!({"role": "tool", "tool_call_id": "c2", "content": "error: no query"}),
            ]
        );
    }
}

/// **0009 stopped anywhere leaves the profile it found**: after any of its
/// statements, whether the next one fails or the app is gone.
#[tokio::test]
async fn items_half_migrated_are_not_kept() {
    let last = ITEMS;
    let sql = MIGRATIONS[last];
    // Each statement's end: a `;` that ends its line outside a trigger's body.
    let mut ends = Vec::new();
    let (mut at, mut body) = (0, false);
    for line in sql.split_inclusive('\n') {
        at += line.len();
        body = (body || line.starts_with("BEGIN")) && !line.starts_with("END;");
        if line.trim_end().ends_with(';') && !body && !line.starts_with("--") {
            ends.push(at);
        }
    }
    assert_eq!(ends.len(), 7);
    for end in ends {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("eidola.db");
        let (version, schema, before) = {
            let (_db, conn) = open_file(&path).await;
            let version = with_conversations(&conn, last).await;
            (version, schema_of(&conn).await, rows_of(&conn).await)
        };
        {
            let (_db, conn) = open_file(&path).await;
            let broken = format!("{} INSERT INTO no_such_table VALUES (1);", &sql[..end]);
            run_migrations(&conn, version, &[&broken])
                .await
                .expect_err("it stops there");
        }
        {
            let (_db, conn) = open_file(&path).await;
            conn.execute("BEGIN IMMEDIATE", ()).await.unwrap();
            conn.execute_batch(&sql[..end]).await.unwrap();
        }
        let (_db, conn) = open_file(&path).await;
        assert_eq!(get_user_version(&conn).await.unwrap(), version);
        assert_eq!(schema_of(&conn).await, schema);
        assert_eq!(row_changes(&before, &rows_of(&conn).await), [""; 0]);
        migrate(&conn, version).await.unwrap();
    }
}

/// **Token lengths are of the text beside them**: whatever changes a block's
/// text drops them, and writing the same text, or anything else, does not.
#[tokio::test]
async fn changed_text_forgets_its_token_lengths() {
    let (_db, conn) = memory().await;
    with_conversations(&conn, 0).await;
    migrate(&conn, ANCHOR_VERSION).await.unwrap();
    let lengths = async |id: &str| {
        let sql = format!("SELECT token_lengths FROM content_block WHERE id = '{id}'");
        rows(&conn, &sql).await[0][0].clone()
    };
    conn.execute_batch("UPDATE content_block SET token_lengths = 'BC' WHERE id IN ('b09', 'b04');")
        .await
        .unwrap();
    for (id, same, edit) in [
        (
            "b09",
            "text_content = text_content",
            "text_content = 'At one.'",
        ),
        ("b04", "data = data, ordinal = 9", "data = '{}'"),
    ] {
        for (set, kept) in [(same, "BC"), (edit, "NULL")] {
            conn.execute(
                &format!("UPDATE content_block SET {set} WHERE id = '{id}'"),
                (),
            )
            .await
            .unwrap();
            assert_eq!(lengths(id).await, kept, "{id}: {set}");
        }
    }
}

/// **0009 over a large profile**: run by hand for its time and memory, with
/// `EIDOLA_ITEMS_PROFILE_THREADS` threads of 40 turns each.
#[tokio::test]
#[ignore = "generates a profile of hundreds of megabytes"]
async fn items_migration_over_a_large_profile() {
    let threads: usize =
        std::env::var("EIDOLA_ITEMS_PROFILE_THREADS").map_or(500, |n| n.parse().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("eidola.db");
    let last = ITEMS;
    let (version, blocks) = {
        let (_db, conn) = open_file(&path).await;
        let version = with_conversations(&conn, last).await;
        let text = "The tide rises and falls twice a day, drawn by the moon. ".repeat(40);
        for t in 0..threads {
            let mut sql = format!(
                "BEGIN; INSERT INTO space (id, title, linkability, created_at) \
                 VALUES ('s{t}', 'S', 'unlinked', 60);"
            );
            for turn in 0..40 {
                sql += &format!(
                    "INSERT INTO action (id, space_id, participant_id, participant_scope, item_id, \
                     action_type, created_at) VALUES \
                     ('u{t}-{turn}', 's{t}', 'user', 'global', 'u{t}-{turn}', 'user_input', 61), \
                     ('c{t}-{turn}', 's{t}', 'helper', 'global', 'c{t}-{turn}', 'tool_call', 62), \
                     ('r{t}-{turn}', 's{t}', 'helper', 'global', 'r{t}-{turn}', 'tool_result', 63), \
                     ('a{t}-{turn}', 's{t}', 'helper', 'global', 'a{t}-{turn}', 'inference', 64); \
                     INSERT INTO content_block (id, action_id, ordinal, block_type, text_content, \
                     tool_name, tool_call_id, data) VALUES \
                     ('x1-{t}-{turn}', 'u{t}-{turn}', 0, 'text', '{text}', NULL, NULL, NULL), \
                     ('x2-{t}-{turn}', 'c{t}-{turn}', 0, 'thinking', '{text}', NULL, NULL, NULL), \
                     ('x3-{t}-{turn}', 'c{t}-{turn}', 1, 'tool_use', NULL, 'n', 'c', '{{}}'), \
                     ('x4-{t}-{turn}', 'r{t}-{turn}', 0, 'tool_result', '{text}', NULL, 'c', NULL), \
                     ('x5-{t}-{turn}', 'a{t}-{turn}', 0, 'thinking', '{text}', NULL, NULL, NULL), \
                     ('x6-{t}-{turn}', 'a{t}-{turn}', 1, 'text', '{text}', NULL, NULL, NULL);"
                );
            }
            conn.execute_batch(&(sql + "COMMIT;")).await.unwrap();
        }
        let count = rows(&conn, "SELECT count(*) FROM content_block").await;
        (version, count[0][0].clone())
    };
    let rss = || {
        // SAFETY: a zeroed `rusage` is a valid one, which the call fills in.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: `usage` is a live, writable `rusage`.
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        usage.ru_maxrss as u64
            / if cfg!(target_os = "macos") {
                1 << 20
            } else {
                1 << 10
            }
    };
    let size = std::fs::metadata(&path).unwrap().len() >> 20;
    let (_db, conn) = open_file(&path).await;
    let (before, at) = (rss(), std::time::Instant::now());
    migrate(&conn, version).await.unwrap();
    println!(
        "{blocks} blocks, {size} MB: {:?}, peak {} MB, {} MB before",
        at.elapsed(),
        rss(),
        before
    );
    let after = rows(&conn, "SELECT count(*) FROM content_block").await;
    assert_eq!(after[0][0], blocks);
}
