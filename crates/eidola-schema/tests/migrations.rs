//! The migrations directory against `schema.sql`.
//!
//! Without a database: every file is named, numbered and headed as
//! `README.md` describes, and splits into statements. With one (the
//! `#[ignore]`d tests, given `BILLING_TEST_DATABASE_URL` and
//! `DATABASE_SSL_CERT`): the anchor with every numbered migration applied has
//! the catalog a fresh `schema.sql` has, and every deferred step applies to a
//! fresh `schema.sql`. The database tests create and drop databases of their
//! own, so the role needs `CREATEDB`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustls_pki_types::CertificateDer;
use rustls_pki_types::pem::PemObject;
use tokio_postgres::Client;
use tokio_postgres::config::SslMode;
use tokio_postgres_rustls::MakeRustlsConnect;

/// The anchor: `schema.sql` exactly as v0.1.0 released it, the schema the
/// live database was created from.
const ANCHOR: &str = "0000_v0.1.0.sql";

fn migrations_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("migrations")
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

/// One migration file.
struct Migration {
    name: String,
    sql: String,
}

/// The numbered migrations, in order. Panics on any file the layout does not
/// allow, a gap or a repeated number.
fn numbered() -> Vec<Migration> {
    let dir = migrations_dir();
    let mut found = BTreeMap::new();
    let mut notes = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().into_string().unwrap();
        if entry.file_type().unwrap().is_dir() {
            assert_eq!(name, "deferred", "unexpected directory migrations/{name}");
            continue;
        }
        let (stem, ext) = name.rsplit_once('.').unwrap_or((&name, ""));
        let number = numbered_stem(stem)
            .unwrap_or_else(|| panic!("migrations/{name}: not NNNN_snake_case.sql or .md"));
        match ext {
            "sql" => {
                let sql = std::fs::read_to_string(entry.path()).unwrap();
                let previous = found.insert(number, Migration { name, sql });
                assert!(
                    previous.is_none(),
                    "two migrations numbered {number:04}: rebase and renumber"
                );
            }
            "md" => notes.push(stem.to_string()),
            _ => panic!("migrations/{name}: only .sql files and their .md notes belong here"),
        }
    }
    let migrations: Vec<Migration> = found.into_values().collect();
    for (i, m) in migrations.iter().enumerate() {
        assert!(
            m.name.starts_with(&format!("{i:04}_")),
            "migrations/{}: numbers run 0000, 0001, ... without gaps",
            m.name
        );
    }
    for stem in notes {
        assert!(
            migrations.iter().any(|m| m.name == format!("{stem}.sql")),
            "migrations/{stem}.md notes a migration that does not exist"
        );
    }
    assert_eq!(migrations.first().map(|m| m.name.as_str()), Some(ANCHOR));
    migrations
}

/// The deferred steps, by name.
fn deferred() -> Vec<Migration> {
    let dir = migrations_dir().join("deferred");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut steps = Vec::new();
    let mut notes = Vec::new();
    for entry in entries {
        let name = entry.unwrap().file_name().into_string().unwrap();
        let (stem, ext) = name.rsplit_once('.').unwrap_or((&name, ""));
        assert!(
            is_snake(stem) && !stem.starts_with(|c: char| c.is_ascii_digit()),
            "migrations/deferred/{name}: a deferred step is named snake_case, \
             without a number (it takes one when it is applied)"
        );
        match ext {
            "sql" => steps.push(Migration {
                sql: std::fs::read_to_string(dir.join(&name)).unwrap(),
                name,
            }),
            "md" => notes.push(stem.to_string()),
            _ => panic!("migrations/deferred/{name}: only .sql files and their .md notes"),
        }
    }
    for stem in notes {
        assert!(
            steps.iter().any(|m| m.name == format!("{stem}.sql")),
            "migrations/deferred/{stem}.md notes a step that does not exist"
        );
    }
    steps.sort_by(|a, b| a.name.cmp(&b.name));
    steps
}

fn numbered_stem(stem: &str) -> Option<u32> {
    let (digits, rest) = stem.split_at_checked(4)?;
    let rest = rest.strip_prefix('_')?;
    if digits.bytes().all(|b| b.is_ascii_digit()) && is_snake(rest) {
        digits.parse().ok()
    } else {
        None
    }
}

fn is_snake(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'.')
}

/// The header fields of a migration: the `-- Key: value` lines of the comment
/// block it opens with.
fn header(sql: &str) -> BTreeMap<String, String> {
    let mut fields = BTreeMap::new();
    for line in sql.lines() {
        let Some(comment) = line.strip_prefix("--") else {
            break;
        };
        if let Some((key, value)) = comment.trim().split_once(':')
            && !key.is_empty()
            && key.bytes().all(|b| b.is_ascii_alphabetic())
        {
            fields.insert(key.to_string(), value.trim().to_string());
        }
    }
    fields
}

/// Checks the header a migration other than the anchor must carry, and that
/// its statements run in one transaction unless it says otherwise.
fn check_header(path: &str, m: &Migration, deferred: bool) {
    let fields = header(&m.sql);
    for key in ["Phase", "Requires", "Apply"] {
        assert!(
            fields.get(key).is_some_and(|v| !v.is_empty()),
            "{path}: the header needs a `-- {key}:` line"
        );
    }
    let phase = fields["Phase"].as_str();
    assert!(
        phase == "expand" || phase == "contract",
        "{path}: Phase is `expand` or `contract`, not `{phase}`"
    );
    assert!(
        !deferred || phase == "contract",
        "{path}: a deferred step is a contract step"
    );
    let statements = split_statements(&m.sql).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert!(!statements.is_empty(), "{path}: no statements");
    match fields.get("Transaction").map(String::as_str) {
        Some("none") => assert!(
            !statements
                .iter()
                .any(|s| s.eq_ignore_ascii_case("BEGIN") || s.eq_ignore_ascii_case("COMMIT")),
            "{path}: `Transaction: none` runs statement by statement, without BEGIN or COMMIT"
        ),
        None => assert!(
            statements[0].eq_ignore_ascii_case("BEGIN")
                && statements[statements.len() - 1].eq_ignore_ascii_case("COMMIT"),
            "{path}: wrap the statements in BEGIN; ... COMMIT; or say `-- Transaction: none`"
        ),
        Some(other) => panic!("{path}: Transaction is `none` or absent, not `{other}`"),
    }
}

#[test]
fn migration_files_follow_the_layout() {
    let numbered = numbered();
    for m in &numbered[1..] {
        check_header(&format!("migrations/{}", m.name), m, false);
    }
    for m in &deferred() {
        check_header(&format!("migrations/deferred/{}", m.name), m, true);
    }
    for m in &numbered {
        split_statements(&m.sql).unwrap();
    }
    split_statements(eidola_schema::SCHEMA).unwrap();
}

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

/// Splits a file into its statements as `psql -f` would send them: at each
/// semicolon outside a comment, a quoted string or identifier, or a
/// dollar-quoted body. Each is sent on its own, so a `Transaction: none`
/// migration's `CREATE INDEX CONCURRENTLY` runs outside a transaction block,
/// as it does under psql. Refuses psql meta-commands and `BEGIN ATOMIC`
/// bodies, which this does not parse.
fn split_statements(sql: &str) -> Result<Vec<String>, String> {
    let bytes = sql.as_bytes();
    let mut statements = Vec::new();
    let mut start = 0;
    let mut i = 0;
    let mut at_line_start = true;
    while i < bytes.len() {
        let b = bytes[i];
        if at_line_start && b == b'\\' {
            return Err("psql meta-commands are not allowed".into());
        }
        at_line_start = b == b'\n' || (at_line_start && (b == b' ' || b == b'\t'));
        match b {
            b'-' if bytes.get(i + 1) == Some(&b'-') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                let mut depth = 0;
                while i < bytes.len() {
                    if bytes[i..].starts_with(b"/*") {
                        depth += 1;
                        i += 2;
                    } else if bytes[i..].starts_with(b"*/") {
                        depth -= 1;
                        i += 2;
                        if depth == 0 {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
                if depth != 0 {
                    return Err("unterminated block comment".into());
                }
                continue;
            }
            b'\'' => {
                let escapes = i > 0
                    && (bytes[i - 1] == b'E' || bytes[i - 1] == b'e')
                    && (i == 1 || !bytes[i - 2].is_ascii_alphanumeric() && bytes[i - 2] != b'_');
                i += 1;
                loop {
                    match bytes.get(i) {
                        None => return Err("unterminated string".into()),
                        Some(b'\\') if escapes => i += 2,
                        Some(b'\'') if bytes.get(i + 1) == Some(&b'\'') => i += 2,
                        Some(b'\'') => break,
                        Some(_) => i += 1,
                    }
                }
            }
            b'"' => {
                i += 1;
                loop {
                    match bytes.get(i) {
                        None => return Err("unterminated quoted identifier".into()),
                        Some(b'"') if bytes.get(i + 1) == Some(&b'"') => i += 2,
                        Some(b'"') => break,
                        Some(_) => i += 1,
                    }
                }
            }
            b'$' if i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') => {
                let tag_end = bytes[i + 1..]
                    .iter()
                    .position(|&c| !(c.is_ascii_alphanumeric() || c == b'_'))
                    .map(|p| i + 1 + p);
                if let Some(end) = tag_end
                    && bytes[end] == b'$'
                    && !bytes[i + 1..end].first().is_some_and(u8::is_ascii_digit)
                {
                    let tag = &sql[i..=end];
                    let body = end + 1;
                    let close = sql[body..]
                        .find(tag)
                        .ok_or_else(|| format!("unterminated {tag} body"))?;
                    i = body + close + tag.len();
                    continue;
                }
            }
            b';' => {
                push_statement(&mut statements, &sql[start..i])?;
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    push_statement(&mut statements, &sql[start..])?;
    Ok(statements)
}

fn push_statement(statements: &mut Vec<String>, raw: &str) -> Result<(), String> {
    let code: String = raw
        .lines()
        .filter(|l| !l.trim_start().starts_with("--"))
        .collect::<Vec<_>>()
        .join("\n");
    let code = code.trim();
    if code.is_empty() {
        return Ok(());
    }
    let words: Vec<String> = code
        .split_whitespace()
        .map(|w| w.to_ascii_uppercase())
        .collect();
    if words
        .windows(2)
        .any(|w| w[0] == "BEGIN" && w[1] == "ATOMIC")
    {
        return Err("BEGIN ATOMIC bodies are not supported; use a dollar-quoted body".into());
    }
    statements.push(code.to_string());
    Ok(())
}

#[test]
fn statements_split_where_psql_splits_them() {
    let sql = "-- a; comment\nBEGIN;\nCREATE TABLE \"a;b\" (x TEXT DEFAULT 'it''s; fine');\n\
        /* block; /* nested; */ */\nCREATE FUNCTION f() RETURNS INT LANGUAGE plpgsql AS $body$\n\
        BEGIN RETURN 1; END; $body$;\nSELECT E'\\';', $$;$$;\nCOMMIT;\n";
    let statements = split_statements(sql).unwrap();
    assert_eq!(statements.len(), 5, "{statements:#?}");
    assert_eq!(statements[0], "BEGIN");
    assert!(statements[1].starts_with("CREATE TABLE \"a;b\""));
    assert!(statements[2].contains("RETURN 1; END; $body$"));
    assert_eq!(statements[3], "SELECT E'\\';', $$;$$");
    assert_eq!(statements[4], "COMMIT");
    assert!(split_statements("\\i other.sql\n").is_err());
    assert!(split_statements("SELECT 'open").is_err());
    assert!(
        split_statements("CREATE FUNCTION f() RETURNS INT BEGIN ATOMIC SELECT 1; END;").is_err()
    );
}

// ---------------------------------------------------------------------------
// Database
// ---------------------------------------------------------------------------

/// A database of the test's own, dropped when the test finishes with it.
struct Scratch {
    admin: Client,
    name: String,
    config: tokio_postgres::Config,
    tls: MakeRustlsConnect,
}

impl Scratch {
    async fn new(label: &str) -> Self {
        let url = std::env::var("BILLING_TEST_DATABASE_URL")
            .expect("BILLING_TEST_DATABASE_URL must name a disposable PostgreSQL database");
        let config = parse_url(&url);
        let tls = tls();
        let (admin, connection) = config.connect(tls.clone()).await.unwrap();
        tokio::spawn(async move { connection.await.unwrap() });
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let name = format!("eidola_schema_{}_{nanos}_{label}", std::process::id());
        admin
            .batch_execute(&format!("CREATE DATABASE {name}"))
            .await
            .unwrap();
        Scratch {
            admin,
            name,
            config,
            tls,
        }
    }

    async fn connect(&self) -> Client {
        let mut config = self.config.clone();
        config.dbname(&self.name);
        let (client, connection) = config.connect(self.tls.clone()).await.unwrap();
        tokio::spawn(async move {
            let _ = connection.await;
        });
        client
    }

    async fn remove(self) {
        self.admin
            .batch_execute(&format!("DROP DATABASE {} WITH (FORCE)", self.name))
            .await
            .unwrap();
    }
}

fn parse_url(url: &str) -> tokio_postgres::Config {
    let url = url
        .replace("sslmode=verify-full", "sslmode=require")
        .replace("sslmode=verify-ca", "sslmode=require");
    let mut config: tokio_postgres::Config = url.parse().unwrap();
    assert_ne!(
        config.get_ssl_mode(),
        SslMode::Disable,
        "the test database speaks TLS"
    );
    config.ssl_mode(SslMode::Require);
    config
}

fn tls() -> MakeRustlsConnect {
    let pem = std::env::var("DATABASE_SSL_CERT")
        .expect("DATABASE_SSL_CERT must hold the test database's root (PEM)");
    let mut roots = rustls::RootCertStore::empty();
    for cert in CertificateDer::pem_slice_iter(pem.as_bytes()) {
        roots.add(cert.unwrap()).unwrap();
    }
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(eidola_tls::provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    MakeRustlsConnect::new(config)
}

/// Applies a file statement by statement, as `psql -v ON_ERROR_STOP=1 -f`.
async fn apply(client: &Client, file: &str, sql: &str) {
    for (n, statement) in split_statements(sql).unwrap().iter().enumerate() {
        if let Err(e) = client.batch_execute(statement).await {
            let first = statement.lines().next().unwrap_or_default();
            panic!("{file}, statement {}: `{first}`: {e:?}", n + 1);
        }
    }
}

/// What a schema is, as the catalog of `public` states it: every relation,
/// column, constraint, index, function, view, trigger, type, sequence, policy
/// and comment, and the rows of every table. Objects an extension owns are
/// left out. Grants and owners are not the schema's (they are set per
/// deployment), so they are left out too.
async fn catalog(client: &Client) -> BTreeMap<&'static str, Vec<String>> {
    const NOT_EXTENSION: &str = "NOT EXISTS (SELECT 1 FROM pg_depend d \
        WHERE d.classid = $1::regclass AND d.objid = $2 AND d.deptype = 'e')";
    let in_public = |class: &str, oid: &str| {
        NOT_EXTENSION
            .replace("$1", &format!("'{class}'"))
            .replace("$2", oid)
    };
    let queries: Vec<(&'static str, String)> = vec![
        (
            "relations",
            format!(
                "SELECT c.relname || ' ' || c.relkind::TEXT || ' ' || c.relpersistence::TEXT || ' rls=' \
                 || c.relrowsecurity || ' ' || coalesce(array_to_string(c.reloptions, ','), '') \
                 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace \
                 WHERE n.nspname = 'public' AND {}",
                in_public("pg_class", "c.oid")
            ),
        ),
        (
            "columns",
            format!(
                "SELECT c.relname || '.' || a.attname || ' #' \
                 || row_number() OVER (PARTITION BY c.oid ORDER BY a.attnum) || ' ' \
                 || format_type(a.atttypid, a.atttypmod) || ' notnull=' || a.attnotnull \
                 || ' default=' || coalesce(pg_get_expr(d.adbin, d.adrelid), '') \
                 || ' identity=' || a.attidentity::TEXT || ' generated=' || a.attgenerated::TEXT \
                 || ' collation=' || coalesce(co.collname, '') \
                 FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid \
                 JOIN pg_namespace n ON n.oid = c.relnamespace \
                 LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum \
                 LEFT JOIN pg_collation co ON co.oid = a.attcollation AND a.attcollation <> 100 \
                 WHERE n.nspname = 'public' AND a.attnum > 0 AND NOT a.attisdropped \
                 AND c.relkind IN ('r', 'p', 'v', 'm', 'f', 'c') AND {}",
                in_public("pg_class", "c.oid")
            ),
        ),
        (
            "constraints",
            "SELECT coalesce(c.relname, t.typname) || ' ' || k.conname || ' ' || k.contype::TEXT \
             || ' ' || pg_get_constraintdef(k.oid) || ' deferrable=' || k.condeferrable \
             || ' deferred=' || k.condeferred \
             FROM pg_constraint k JOIN pg_namespace n ON n.oid = k.connamespace \
             LEFT JOIN pg_class c ON c.oid = k.conrelid LEFT JOIN pg_type t ON t.oid = k.contypid \
             WHERE n.nspname = 'public'"
                .to_string(),
        ),
        (
            "indexes",
            "SELECT pg_get_indexdef(i.indexrelid) FROM pg_index i \
             JOIN pg_class c ON c.oid = i.indexrelid JOIN pg_namespace n ON n.oid = c.relnamespace \
             WHERE n.nspname = 'public'"
                .to_string(),
        ),
        (
            "functions",
            format!(
                "SELECT pg_get_functiondef(p.oid) FROM pg_proc p \
                 JOIN pg_namespace n ON n.oid = p.pronamespace \
                 WHERE n.nspname = 'public' AND p.prokind IN ('f', 'p') AND {}",
                in_public("pg_proc", "p.oid")
            ),
        ),
        (
            "views",
            "SELECT c.relname || ' ' || pg_get_viewdef(c.oid) FROM pg_class c \
             JOIN pg_namespace n ON n.oid = c.relnamespace \
             WHERE n.nspname = 'public' AND c.relkind IN ('v', 'm')"
                .to_string(),
        ),
        (
            "triggers",
            "SELECT pg_get_triggerdef(t.oid) FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid \
             JOIN pg_namespace n ON n.oid = c.relnamespace \
             WHERE n.nspname = 'public' AND NOT t.tgisinternal"
                .to_string(),
        ),
        (
            "types",
            format!(
                "SELECT t.typname || ' ' || t.typtype::TEXT || ' ' || coalesce(format_type(t.typbasetype, \
                 t.typtypmod), '') || ' ' || coalesce((SELECT string_agg(e.enumlabel, ',' ORDER BY \
                 e.enumsortorder) FROM pg_enum e WHERE e.enumtypid = t.oid), '') \
                 FROM pg_type t JOIN pg_namespace n ON n.oid = t.typnamespace \
                 WHERE n.nspname = 'public' AND t.typtype IN ('e', 'd', 'r', 'm') AND {}",
                in_public("pg_type", "t.oid")
            ),
        ),
        (
            "sequences",
            "SELECT sequencename || ' ' || data_type || ' ' || start_value || ' ' || increment_by \
             || ' ' || min_value || ' ' || max_value || ' ' || cycle FROM pg_sequences \
             WHERE schemaname = 'public'"
                .to_string(),
        ),
        (
            "policies",
            "SELECT tablename || ' ' || policyname || ' ' || permissive || ' ' || cmd || ' ' \
             || coalesce(qual, '') || ' ' || coalesce(with_check, '') FROM pg_policies \
             WHERE schemaname = 'public'"
                .to_string(),
        ),
        (
            "comments",
            "SELECT o.type || ' ' || o.identity || ': ' || d.description \
             FROM pg_description d, LATERAL pg_identify_object(d.classoid, d.objoid, d.objsubid) o \
             WHERE o.schema = 'public' AND NOT EXISTS (SELECT 1 FROM pg_depend e \
             WHERE e.classid = d.classoid AND e.objid = d.objoid AND e.deptype = 'e')"
                .to_string(),
        ),
    ];
    let mut out = BTreeMap::new();
    for (section, query) in queries {
        let mut lines: Vec<String> = client
            .query(&query, &[])
            .await
            .unwrap_or_else(|e| panic!("catalog query `{section}`: {e:?}"))
            .iter()
            .map(|row| row.get::<_, String>(0))
            .collect();
        lines.sort();
        out.insert(section, lines);
    }
    let tables: Vec<String> = client
        .query(
            "SELECT quote_ident(c.relname) FROM pg_class c \
             JOIN pg_namespace n ON n.oid = c.relnamespace \
             WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p') ORDER BY 1",
            &[],
        )
        .await
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect();
    let mut rows = Vec::new();
    for table in tables {
        for row in client
            .query(
                &format!("SELECT t::TEXT FROM public.{table} t ORDER BY 1"),
                &[],
            )
            .await
            .unwrap()
        {
            rows.push(format!("{table} {}", row.get::<_, String>(0)));
        }
    }
    out.insert("rows", rows);
    out
}

/// The differences between two catalogs, section by section, or `None`.
fn difference(
    fresh: &BTreeMap<&str, Vec<String>>,
    migrated: &BTreeMap<&str, Vec<String>>,
) -> Option<String> {
    let mut report = String::new();
    for (section, lines) in fresh {
        let other = &migrated[section];
        for line in lines.iter().filter(|l| !other.contains(l)) {
            report.push_str(&format!("[{section}] only in schema.sql:\n  {line}\n"));
        }
        for line in other.iter().filter(|l| !lines.contains(l)) {
            report.push_str(&format!(
                "[{section}] only after the migrations:\n  {line}\n"
            ));
        }
    }
    (!report.is_empty()).then_some(report)
}

/// `schema.sql` is the anchor with every numbered migration applied: the two
/// leave the same catalog and the same rows.
#[tokio::test]
#[ignore]
async fn the_migrations_reproduce_the_schema() {
    let migrations = numbered();
    let fresh = Scratch::new("fresh").await;
    let migrated = Scratch::new("migrated").await;
    let (fresh_client, migrated_client) = (fresh.connect().await, migrated.connect().await);

    apply(&fresh_client, "schema.sql", eidola_schema::SCHEMA).await;
    for m in &migrations {
        apply(&migrated_client, &format!("migrations/{}", m.name), &m.sql).await;
    }
    let (want, got) = (
        catalog(&fresh_client).await,
        catalog(&migrated_client).await,
    );
    assert!(
        want["functions"].len() > 1 && want["comments"].len() > 10 && !want["rows"].is_empty(),
        "the catalog query sees the schema"
    );
    if let Some(report) = difference(&want, &got) {
        panic!(
            "schema.sql differs from {ANCHOR} with migrations 0001..{:04} applied:\n{report}",
            migrations.len() - 1
        );
    }

    drop((fresh_client, migrated_client));
    fresh.remove().await;
    migrated.remove().await;
}

/// Every deferred step still applies to the current schema, so one cannot
/// rot while other migrations land ahead of it.
#[tokio::test]
#[ignore]
async fn deferred_steps_apply_to_the_current_schema() {
    for (n, step) in deferred().iter().enumerate() {
        let db = Scratch::new(&format!("deferred{n}")).await;
        let client = db.connect().await;
        apply(&client, "schema.sql", eidola_schema::SCHEMA).await;
        apply(
            &client,
            &format!("migrations/deferred/{}", step.name),
            &step.sql,
        )
        .await;
        drop(client);
        db.remove().await;
    }
}
