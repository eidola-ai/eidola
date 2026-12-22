//! The migrations directory against `schema.sql`.
//!
//! Without a database: every file is named, numbered and headed as `README.md`
//! describes, the anchor is unchanged, every file splits into statements, and
//! every migration but the anchor passes squawk's linter, with the rules and
//! exceptions `README.md` describes. With one (the `#[ignore]`d tests, given
//! `BILLING_TEST_DATABASE_URL`, and `DATABASE_SSL_CERT` for a root outside the
//! WebPKI): the anchor with every numbered migration applied has the catalog a
//! fresh `schema.sql` has, and every deferred step applies to a fresh
//! `schema.sql`, and a populated database comes through both with its rows.
//! The database tests create and drop databases of their own, so the role
//! needs `CREATEDB`. Each database's objects belong to `pg_database_owner`,
//! as the live database's do.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustls_pki_types::CertificateDer;
use rustls_pki_types::pem::PemObject;
use sha2::{Digest, Sha256};
use squawk_linter::{Linter, Rule};
use squawk_syntax::{SourceFile, SyntaxKind};
use tokio_postgres::Client;
use tokio_postgres::config::SslMode;
use tokio_postgres_rustls::MakeRustlsConnect;

/// The anchor: `schema.sql` exactly as v0.1.0 released it, the schema the
/// live database was created from.
const ANCHOR: &str = "0000_v0.1.0.sql";

/// SHA-256 of the anchor's bytes: those of
/// `crates/eidola-server-gateway/schema/schema.sql` at the v0.1.0 tag. A
/// change to the schema is a migration, never an edit to the anchor, which
/// would make `schema.sql` and the replay agree while the live database never
/// changes.
const ANCHOR_SHA256: &str = "4c8ba6db1f15538c4aecc78c0a6535e78e21fc946cc03939940e5ddadc3278db";

/// A database at the anchor's schema, with rows in every table.
const FIXTURE: &str = include_str!("fixtures/0000_v0.1.0.sql");

/// The migration that makes `schema_migration`. It and every later one set
/// the owning role and record themselves.
const FIRST_RECORDED: usize = 3;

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

impl Migration {
    /// How many times the database tests apply it: a `Transaction: none`
    /// migration twice, since one that stopped partway is finished by running
    /// it again.
    fn runs(&self) -> usize {
        match header(&self.sql).get("Transaction").map(String::as_str) {
            Some("none") => 2,
            _ => 1,
        }
    }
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
        let kind = entry.file_type().unwrap();
        if kind.is_dir() {
            assert_eq!(name, "deferred", "unexpected directory migrations/{name}");
            continue;
        }
        assert!(
            kind.is_file(),
            "migrations/{name}: a regular file, not a link"
        );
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
    let digest: String = Sha256::digest(migrations[0].sql.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(digest, ANCHOR_SHA256, "migrations/{ANCHOR} is frozen");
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
    let control: Vec<Option<Control>> = statements.iter().map(Statement::control).collect();
    match fields.get("Transaction").map(String::as_str) {
        Some("none") => assert!(
            control.iter().all(Option::is_none),
            "{path}: `Transaction: none` runs statement by statement, with no transaction control"
        ),
        None => {
            let last = control.len() - 1;
            assert!(
                control[0] == Some(Control::Begin)
                    && control[last] == Some(Control::Commit)
                    && control[1..last].iter().all(Option::is_none),
                "{path}: one transaction, BEGIN; first and COMMIT; last with no other \
                 transaction control between, or say `-- Transaction: none`"
            );
        }
        Some(other) => panic!("{path}: Transaction is `none` or absent, not `{other}`"),
    }
}

/// The statement by which the migration of this number and name records
/// itself. One that runs in a transaction fails when run again, or before the
/// migration it follows; one that does not is finished by running it again.
fn record_statement(number: usize, name: &str, transaction: bool) -> String {
    let name = name.strip_suffix(".sql").unwrap();
    let (column, previous) = if number == FIRST_RECORDED {
        ("", String::new())
    } else {
        (", previous", format!(", {}", number - 1))
    };
    let again = if transaction {
        ""
    } else {
        " ON CONFLICT (number) DO NOTHING"
    };
    format!(
        "INSERT INTO schema_migration (number, name{column}) VALUES ({number}, '{name}'{previous}){again}"
    )
}

/// Checks that a migration runs as the role that owns the schema, whoever
/// applies it, and that it records itself: last, so that a
/// `Transaction: none` one is recorded only once all of it ran. A deferred
/// step (`number` is `None`) has no number to record yet.
fn check_role_and_record(path: &str, m: &Migration, number: Option<usize>) {
    let transaction = m.runs() == 1;
    let statements: Vec<String> = split_statements(&m.sql)
        .unwrap()
        .iter()
        .map(|s| s.sql.split_whitespace().collect::<Vec<_>>().join(" "))
        .map(|s| s.trim_end_matches(';').to_string())
        .collect();
    let (role, role_at, last) = if transaction {
        ("SET LOCAL ROLE pg_database_owner", 1, statements.len() - 2)
    } else {
        ("SET ROLE pg_database_owner", 0, statements.len() - 1)
    };
    assert!(
        statements[role_at].ends_with(role),
        "{path}: start with `{role};`, so the schema's owner owns what it makes"
    );
    let records = statements
        .iter()
        .filter(|s| s.contains("INTO schema_migration"))
        .count();
    let Some(number) = number else {
        assert_eq!(
            records, 0,
            "{path}: a deferred step is recorded once it has a number"
        );
        return;
    };
    let record = record_statement(number, &m.name, transaction);
    assert!(
        records == 1 && statements[last].ends_with(&record),
        "{path}: end with `{record};`"
    );
}

#[test]
fn migration_files_follow_the_layout() {
    let numbered = numbered();
    for (number, m) in numbered.iter().enumerate().skip(1) {
        let path = format!("migrations/{}", m.name);
        check_header(&path, m, false);
        if number >= FIRST_RECORDED {
            check_role_and_record(&path, m, Some(number));
        }
    }
    for m in &deferred() {
        let path = format!("migrations/deferred/{}", m.name);
        check_header(&path, m, true);
        check_role_and_record(&path, m, None);
    }
    // A fresh database is recorded at the newest migration, and only there.
    let newest = numbered.last().unwrap().name.strip_suffix(".sql").unwrap();
    let fresh = format!(
        "INSERT INTO schema_migration (number, name) VALUES ({}, '{newest}');",
        numbered.len() - 1
    );
    assert_eq!(
        eidola_schema::SCHEMA
            .matches("INTO schema_migration")
            .count(),
        1
    );
    assert!(
        eidola_schema::SCHEMA.contains(&fresh),
        "schema.sql: record the newest migration with `{fresh}`"
    );
    for m in &numbered {
        split_statements(&m.sql).unwrap();
    }
    split_statements(eidola_schema::SCHEMA).unwrap();
}

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

/// Splits a file into its statements as `psql -f` would send them: at each
/// semicolon outside parentheses, a comment, a quoted string or identifier, or
/// a dollar-quoted body. Each is sent on its own, so a `Transaction: none`
/// migration's `CREATE INDEX CONCURRENTLY` runs outside a transaction block,
/// as it does under psql. Refuses what it cannot split as psql would, rather
/// than guess: psql meta-commands and variables, `BEGIN ATOMIC` bodies, and
/// unbalanced parentheses.
fn split_statements(sql: &str) -> Result<Vec<Statement>, String> {
    let bytes = sql.as_bytes();
    // The text with every comment, string and dollar-quoted body blanked
    // out, for telling what a statement is; the statement itself is sent as
    // written.
    let mut code = bytes.to_vec();
    let mut statements = Vec::new();
    let mut depth = 0usize;
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            // Outside a string, a backslash starts a psql meta-command
            // wherever it is on the line.
            b'\\' => return Err("psql meta-commands are not allowed".into()),
            // psql replaces `:name`, `:'name'` and `:"name"` with a variable
            // it knows, its built-in ones included; `::` is a cast.
            b':' if bytes.get(i + 1).is_some_and(|&c| {
                c == b'\'' || c == b'"' || c == b'_' || c.is_ascii_alphabetic()
            }) && (i == 0 || bytes[i - 1] != b':') =>
            {
                return Err("psql variables are not allowed".into());
            }
            b'-' if bytes.get(i + 1) == Some(&b'-') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    code[i] = b' ';
                    i += 1;
                }
                continue;
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                let mut depth = 0;
                let from = i;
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
                code[from..i].fill(b' ');
                if depth != 0 {
                    return Err("unterminated block comment".into());
                }
                continue;
            }
            b'\'' => {
                let escapes = i > 0
                    && (bytes[i - 1] == b'E' || bytes[i - 1] == b'e')
                    && (i == 1 || !bytes[i - 2].is_ascii_alphanumeric() && bytes[i - 2] != b'_');
                let from = i;
                i += 1;
                loop {
                    match bytes.get(i) {
                        None => return Err("unterminated string".into()),
                        Some(b'\\') if escapes => i += 2,
                        Some(b'\'') if bytes.get(i + 1) == Some(&b'\'') => i += 2,
                        Some(b'\'') => match continuation(bytes, i + 1) {
                            // The string goes on in a segment of its own,
                            // read as the first one is: `E'a'\n'\';'` is one
                            // string.
                            Some(next) => i = next + 1,
                            None => break,
                        },
                        Some(_) => i += 1,
                    }
                }
                code[from..=i].fill(b' ');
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
                    let from = i;
                    i = body + close + tag.len();
                    code[from..i].fill(b' ');
                    continue;
                }
            }
            b'(' => depth += 1,
            b')' => {
                depth = depth.checked_sub(1).ok_or("a `)` closes no parenthesis")?;
            }
            b';' if depth == 0 => {
                push_statement(&mut statements, &sql[start..i], &code[start..i])?;
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if depth != 0 {
        return Err("a `(` is never closed".into());
    }
    push_statement(&mut statements, &sql[start..], &code[start..])?;
    Ok(statements)
}

/// Where a string literal that ended just before `at` continues, if it does:
/// the opening quote of a next segment separated from it by whitespace that
/// holds at least one newline, and by `--` comments, as PostgreSQL's lexer
/// joins `'a'\n'b'` into `'ab'`.
fn continuation(bytes: &[u8], mut at: usize) -> Option<usize> {
    let mut newline = false;
    loop {
        match bytes.get(at)? {
            b'\n' | b'\r' => newline = true,
            b' ' | b'\t' | b'\x0b' | b'\x0c' => {}
            b'-' if bytes.get(at + 1) == Some(&b'-') => {
                while bytes.get(at).is_some_and(|&c| c != b'\n') {
                    at += 1;
                }
                continue;
            }
            b'\'' if newline => return Some(at),
            _ => return None,
        }
        at += 1;
    }
}

/// One statement: its text as written, and its words outside comments,
/// strings and dollar-quoted bodies.
struct Statement {
    sql: String,
    words: Vec<String>,
}

/// A statement that starts or ends a transaction.
#[derive(Debug, PartialEq, Eq)]
enum Control {
    Begin,
    Commit,
    Other,
}

impl Statement {
    fn control(&self) -> Option<Control> {
        let first = self.words.first().map(String::as_str);
        let second = self.words.get(1).map(String::as_str);
        match (first, second) {
            (Some("BEGIN"), _) | (Some("START"), Some("TRANSACTION")) => Some(Control::Begin),
            (Some("COMMIT" | "END"), _) => Some(Control::Commit),
            (Some("ROLLBACK" | "ABORT" | "SAVEPOINT" | "RELEASE"), _)
            | (Some("PREPARE"), Some("TRANSACTION")) => Some(Control::Other),
            _ => None,
        }
    }
}

fn push_statement(statements: &mut Vec<Statement>, raw: &str, code: &[u8]) -> Result<(), String> {
    // Spans are blanked whole, delimiters included, so a multi-byte character
    // inside one becomes spaces entirely and the rest stays valid UTF-8.
    let code = String::from_utf8_lossy(code);
    let words: Vec<String> = code
        .split(|c: char| c.is_whitespace() || c == '(')
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_uppercase())
        .collect();
    if words.is_empty() {
        return Ok(());
    }
    if words
        .windows(2)
        .any(|w| w[0] == "BEGIN" && w[1] == "ATOMIC")
    {
        return Err("BEGIN ATOMIC bodies are not supported; use a dollar-quoted body".into());
    }
    statements.push(Statement {
        sql: raw.trim().to_string(),
        words,
    });
    Ok(())
}

#[test]
fn statements_split_where_psql_splits_them() {
    let sql = "-- a; comment\nBEGIN;\nCREATE TABLE \"a;b\" (x TEXT DEFAULT 'it''s; fine');\n\
        /* block; /* nested; */ */\nCREATE FUNCTION f() RETURNS INT LANGUAGE plpgsql AS $body$\n\
        BEGIN RETURN 1; END; $body$;\nSELECT E'\\';', $$;$$;\nCOMMIT;\n";
    let statements = split_statements(sql).unwrap();
    let texts: Vec<&str> = statements.iter().map(|s| s.sql.as_str()).collect();
    assert_eq!(texts.len(), 5, "{texts:#?}");
    assert_eq!(texts[0], "-- a; comment\nBEGIN");
    assert_eq!(statements[0].control(), Some(Control::Begin));
    assert!(texts[1].starts_with("CREATE TABLE \"a;b\""));
    assert!(texts[2].contains("RETURN 1; END; $body$"));
    assert_eq!(texts[3], "SELECT E'\\';', $$;$$");
    assert_eq!(statements[4].control(), Some(Control::Commit));
    // A line that looks like a comment inside a string or a body is text.
    let quoted =
        split_statements("INSERT INTO t VALUES ('a\n-- kept\n');\nSELECT $$\n-- kept$$;").unwrap();
    assert!(quoted[0].sql.contains("-- kept") && quoted[1].sql.contains("-- kept"));
    assert_eq!(quoted[0].control(), None);
    assert!(split_statements("COMMENT ON TABLE t IS 'not BEGIN ATOMIC';").is_ok());
    let rule = "CREATE RULE r AS ON INSERT TO t DO ALSO (SELECT 1; SELECT 2);\nSELECT 3;";
    assert_eq!(split_statements(rule).unwrap().len(), 2);
    // A string continued on a later line is read as its first segment is: in
    // an escape string, `\'` in a later segment is a quote, not its end.
    let continued = split_statements("SELECT E'a' -- c\n\n  '\\';';\nSELECT 2;").unwrap();
    assert_eq!(continued.len(), 2);
    assert_eq!(continued[0].sql, "SELECT E'a' -- c\n\n  '\\';'");
    let standard = split_statements("SELECT 'a'\n'\\';\nSELECT 2;").unwrap();
    assert_eq!(standard[0].sql, "SELECT 'a'\n'\\'");
    assert!(split_statements("\\i other.sql\n").is_err());
    assert!(split_statements("SELECT 1 \\gset\n").is_err());
    assert!(split_statements("SELECT :'v';").is_err());
    assert!(split_statements("SELECT :v;").is_err());
    assert_eq!(split_statements("SELECT 1::TEXT;").unwrap().len(), 1);
    assert!(split_statements("SELECT (1;\nSELECT 2;").is_err());
    assert!(split_statements("SELECT 1);").is_err());
    assert!(split_statements("SELECT 'open").is_err());
    assert!(
        split_statements("CREATE FUNCTION f() RETURNS INT BEGIN ATOMIC SELECT 1; END;").is_err()
    );
}

// ---------------------------------------------------------------------------
// Lint
// ---------------------------------------------------------------------------

/// The PostgreSQL major the live database runs. Some rules depend on it: from
/// 11, adding a column with a constant default no longer rewrites the table.
const PG_VERSION: &str = "17";

/// The squawk rules left off, each with why. Every other rule is on, opt-in
/// ones included, so a rule a newer squawk adds is on when the pin moves.
const RULES_OFF: [(Rule, &str); 2] = [
    (
        Rule::RequireTableSchema,
        "the schema is `public`, and every statement names its objects unqualified",
    ),
    (
        Rule::BanAddColumn,
        "adding a nullable column is how an expand step starts; binaries name the columns they read",
    ),
];

/// The rules this test must never run without, whatever `RULES_OFF` says.
const RULES_REQUIRED: [Rule; 7] = [
    Rule::RequireConcurrentIndexCreation,
    Rule::RequireLockTimeout,
    Rule::RequireStatementTimeout,
    Rule::AddingNotNullableField,
    Rule::BanDropColumn,
    Rule::ConstraintMissingNotValid,
    Rule::AddingForeignKeyConstraint,
];

fn linter() -> Linter {
    let mut linter = Linter::from(
        enum_iterator::all::<Rule>().filter(|rule| RULES_OFF.iter().all(|(off, _)| off != rule)),
    );
    linter.settings.pg_version = PG_VERSION.parse().unwrap();
    // Every migration says how it runs: in the `BEGIN`/`COMMIT` it opens and
    // closes, which squawk reads, or statement by statement.
    linter.settings.assume_in_transaction = false;
    linter
}

/// What squawk finds in one migration, after the exceptions it carries, and
/// every exception that does not follow the rules for one, as messages.
///
/// An exception is squawk's own comment, `-- squawk-ignore <rules>` for the
/// statement after it or `-- squawk-ignore-file <rules>` for the whole file,
/// naming its rules and ending in `-- <why>`. One that names no rule, gives no
/// reason, or excuses nothing is itself a finding.
fn lint(sql: &str) -> Vec<String> {
    let parse = SourceFile::parse(sql);
    let mut found: Vec<String> = parse
        .errors()
        .iter()
        .map(|e| format!("squawk cannot parse this: {e}"))
        .collect();
    let line = |at: usize| sql[..at].matches('\n').count() + 1;
    let violations = linter().lint(&parse, sql);
    for v in &violations {
        found.push(format!(
            "line {}: {}: {}",
            line(v.text_range.start().into()),
            v.code,
            v.message
        ));
    }
    for token in parse
        .syntax_node()
        .descendants_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| t.kind() == SyntaxKind::COMMENT)
    {
        let at = line(token.text_range().start().into());
        let text = token.text();
        if text.contains("squawk-disable-assume-in-transaction") {
            found.push(format!(
                "line {at}: squawk reads whether a file runs in a transaction from its own \
                 `BEGIN`, not from this comment"
            ));
        }
        let Some((rules, _, _)) = squawk_linter::ignore::ignore_rule_info(&token) else {
            continue;
        };
        if rules.trim().is_empty() {
            found.push(format!(
                "line {at}: an exception names the rules it excuses"
            ));
        }
        let reason = text
            .strip_prefix("--")
            .and_then(|body| body.split_once("--"))
            .map(|(_, why)| why.trim());
        if reason.is_none_or(str::is_empty) {
            found.push(format!(
                "line {at}: an exception ends in `-- <why>`, one line saying why it is safe"
            ));
        }
        // Linted without this one comment, the file has more findings.
        let range = token.text_range();
        let mut without = sql.to_string();
        without.replace_range(
            usize::from(range.start())..usize::from(range.end()),
            &" ".repeat(text.len()),
        );
        let reparsed = SourceFile::parse(&without);
        if linter().lint(&reparsed, &without).len() <= violations.len() {
            found.push(format!("line {at}: this exception excuses nothing"));
        }
    }
    found
}

#[test]
fn migrations_pass_the_linter() {
    let lint_rules = linter().rules;
    for rule in RULES_REQUIRED {
        assert!(lint_rules.contains(&rule), "{rule} must stay on");
    }
    let mut findings = Vec::new();
    // The anchor is not linted: its bytes are frozen, so it can carry no
    // exception and fix no finding, and it is a fresh start, run into an
    // empty database with nothing reading or writing it. Every change after
    // it is a migration, linted here.
    let (numbered, deferred) = (numbered(), deferred());
    let files = (numbered[1..].iter().map(|m| ("migrations", m)))
        .chain(deferred.iter().map(|m| ("migrations/deferred", m)));
    for (dir, m) in files {
        findings.extend(
            lint(&m.sql)
                .into_iter()
                .map(|f| format!("{dir}/{}: {f}", m.name)),
        );
    }
    assert!(findings.is_empty(), "{}", findings.join("\n"));
}

#[test]
fn the_linter_refuses_an_unsafe_migration() {
    let unsafe_migration = "\
-- squawk-ignore ban-drop-table
BEGIN;
CREATE INDEX spend_at ON nullifier (value);
ALTER TABLE issuer_key ADD COLUMN note TEXT NOT NULL;
ALTER TABLE issuer_key ADD CONSTRAINT note_short CHECK (length(note) < 10);
ALTER TABLE nullifier ADD CONSTRAINT nullifier_key FOREIGN KEY (issuer_key_id) REFERENCES issuer_key (id);
ALTER TABLE issuer_key ALTER COLUMN accept_until SET NOT NULL;
ALTER TABLE issuer_key DROP COLUMN old;
-- squawk-ignore ban-drop-view --
COMMIT;
";
    let found = lint(unsafe_migration).join("\n");
    for expected in [
        "require-concurrent-index-creation",
        "require-lock-timeout",
        "require-statement-timeout",
        "adding-required-field",
        "adding-not-nullable-field",
        "constraint-missing-not-valid",
        "adding-foreign-key-constraint",
        "ban-drop-column",
        "line 1: an exception ends in `-- <why>`",
        "line 1: this exception excuses nothing",
        "line 9: an exception ends in `-- <why>`",
        "line 9: this exception excuses nothing",
    ] {
        assert!(found.contains(expected), "missing {expected} in:\n{found}");
    }

    let safe_migration = "\
BEGIN;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '30s';
ALTER TABLE issuer_key ADD COLUMN note TEXT;
-- squawk-ignore ban-new-write-restriction -- every running binary writes short notes
ALTER TABLE issuer_key ADD CONSTRAINT note_short CHECK (length(note) < 10) NOT VALID;
-- squawk-ignore ban-drop-column -- no binary reads it since the expand step
ALTER TABLE issuer_key DROP COLUMN old;
COMMIT;
";
    assert_eq!(lint(safe_migration), Vec::<String>::new());
}

// ---------------------------------------------------------------------------
// Database
// ---------------------------------------------------------------------------

/// A database of the test's own, dropped when it goes out of scope, a failed
/// test included.
struct Scratch {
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
            .batch_execute(&format!("CREATE DATABASE {name} TEMPLATE template0"))
            .await
            .unwrap();
        let scratch = Scratch { name, config, tls };
        // Making an extension takes a privilege on the database, which its
        // owner has and `pg_database_owner` has not.
        scratch
            .connect()
            .await
            .batch_execute("CREATE EXTENSION pgcrypto")
            .await
            .unwrap();
        scratch
    }

    /// A session as the schema's owner.
    async fn connect_as_owner(&self) -> Client {
        let client = self.connect().await;
        client
            .batch_execute("SET ROLE pg_database_owner")
            .await
            .unwrap();
        client
    }

    /// Applies numbered migration `number` in a session of its own, as each
    /// `psql -f` runs: as the schema's owner for a file that does not set the
    /// role itself.
    async fn migrate(&self, number: usize, m: &Migration) {
        let session = if number < FIRST_RECORDED {
            self.connect_as_owner().await
        } else {
            self.connect().await
        };
        apply(&session, &format!("migrations/{}", m.name), &m.sql).await;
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
}

impl Drop for Scratch {
    /// Drops the database on a thread and runtime of its own, over a
    /// connection of its own: the test's runtime cannot be relied on here,
    /// since this may run while a failed test unwinds.
    fn drop(&mut self) {
        let (config, tls) = (self.config.clone(), self.tls.clone());
        let statement = format!("DROP DATABASE IF EXISTS {} WITH (FORCE)", self.name);
        let dropped = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let (admin, connection) = config.connect(tls).await?;
                tokio::spawn(connection);
                admin.batch_execute(&statement).await
            })
        })
        .join();
        if !std::thread::panicking() {
            dropped.unwrap().unwrap();
        }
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

/// Verified TLS, as the services connect: the WebPKI roots, plus the root in
/// `DATABASE_SSL_CERT` (PEM) when given.
fn tls() -> MakeRustlsConnect {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    if let Ok(pem) = std::env::var("DATABASE_SSL_CERT")
        && !pem.is_empty()
    {
        for cert in CertificateDer::pem_slice_iter(pem.as_bytes()) {
            roots.add(cert.unwrap()).unwrap();
        }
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
        if let Err(e) = client.batch_execute(&statement.sql).await {
            let start = statement.words[..statement.words.len().min(6)].join(" ");
            panic!("{file}, statement {} (`{start} ...`): {e:?}", n + 1);
        }
    }
}

/// The newest migration recorded.
async fn recorded(client: &Client) -> i64 {
    client
        .query_one("SELECT max(number) FROM schema_migration", &[])
        .await
        .unwrap()
        .get(0)
}

/// What a schema is, as the catalog of `public` states it: every relation,
/// column, constraint, index, function, view, rule, trigger, type, sequence,
/// policy and comment, and the rows of every table and populated materialized
/// view; and which schemas and extensions the database has. Objects an
/// extension owns are left out, and so are `schema_migration`'s rows, which
/// say how a database came to its schema ([`recorded`]). Grants and owners are not the schema's (they
/// are set per deployment), so they are left out too.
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
            "schemas",
            "SELECT nspname::TEXT FROM pg_namespace \
             WHERE nspname NOT LIKE 'pg\\_%' AND nspname <> 'information_schema'"
                .into(),
        ),
        (
            "extensions",
            "SELECT e.extname || ' ' || e.extversion || ' in ' || n.nspname FROM pg_extension e \
             JOIN pg_namespace n ON n.oid = e.extnamespace"
                .into(),
        ),
        (
            "relations",
            format!(
                "SELECT c.relname || ' ' || c.relkind::TEXT || ' ' || c.relpersistence::TEXT || ' rls=' \
                 || c.relrowsecurity || ' forced=' || c.relforcerowsecurity || ' ' || coalesce(array_to_string(c.reloptions, ','), '') \
                 || coalesce(' partition by ' || pg_get_partkeydef(c.oid), '') \
                 || coalesce(' of ' || (SELECT string_agg(i.inhparent::regclass::TEXT, ',' \
                     ORDER BY i.inhseqno) FROM pg_inherits i WHERE i.inhrelid = c.oid), '') \
                 || coalesce(' ' || pg_get_expr(c.relpartbound, c.oid), '') \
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
            "rules",
            "SELECT c.relname || ' ' || pg_get_ruledef(r.oid) || ' enabled=' || r.ev_enabled::TEXT \
             FROM pg_rewrite r \
             JOIN pg_class c ON c.oid = r.ev_class JOIN pg_namespace n ON n.oid = c.relnamespace \
             WHERE n.nspname = 'public' AND r.rulename <> '_RETURN'"
                .to_string(),
        ),
        (
            "views",
            "SELECT c.relname || ' populated=' || c.relispopulated || ' ' || pg_get_viewdef(c.oid) \
             FROM pg_class c \
             JOIN pg_namespace n ON n.oid = c.relnamespace \
             WHERE n.nspname = 'public' AND c.relkind IN ('v', 'm')"
                .to_string(),
        ),
        (
            "triggers",
            // A constraint's own triggers are named by the constraint, since
            // their names are generated; every trigger with its firing mode.
            "SELECT CASE WHEN t.tgisinternal \
                 THEN c.relname || ' ' || coalesce(con.conname, '?') || ' ' || t.tgfoid::regproc::TEXT \
                 ELSE pg_get_triggerdef(t.oid) END || ' enabled=' || t.tgenabled::TEXT \
             FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid \
             JOIN pg_namespace n ON n.oid = c.relnamespace \
             LEFT JOIN pg_constraint con ON con.oid = t.tgconstraint \
             WHERE n.nspname = 'public'"
                .to_string(),
        ),
        (
            "types",
            format!(
                "SELECT t.typname || ' ' || t.typtype::TEXT || ' ' || coalesce(format_type(t.typbasetype, \
                 t.typtypmod), '') || ' ' || coalesce((SELECT string_agg(e.enumlabel, ',' ORDER BY \
                 e.enumsortorder) FROM pg_enum e WHERE e.enumtypid = t.oid), '') || ' ' \
                 || t.typnotnull || ' ' || coalesce(pg_get_expr(t.typdefaultbin, 0), '') \
                 FROM pg_type t JOIN pg_namespace n ON n.oid = t.typnamespace \
                 WHERE n.nspname = 'public' AND t.typtype IN ('e', 'd', 'r', 'm') AND {}",
                in_public("pg_type", "t.oid")
            ),
        ),
        (
            "sequences",
            "SELECT sequencename || ' ' || data_type || ' ' || start_value || ' ' || increment_by \
             || ' ' || min_value || ' ' || max_value || ' ' || cycle \
             || ' last=' || coalesce(last_value::TEXT, 'none') FROM pg_sequences \
             WHERE schemaname = 'public'"
                .to_string(),
        ),
        (
            "policies",
            "SELECT tablename || ' ' || policyname || ' ' || permissive || ' ' || cmd || ' ' \
             || coalesce(qual, '') || ' ' || coalesce(with_check, '') || ' to ' \
             || (SELECT string_agg(r, ',' ORDER BY r) FROM unnest(roles) r) FROM pg_policies \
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
             WHERE n.nspname = 'public' AND c.relname <> 'schema_migration' \
             AND (c.relkind IN ('r', 'p') OR c.relkind = 'm' AND c.relispopulated) ORDER BY 1",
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
                &format!("SELECT (t.*)::TEXT FROM public.{table} t ORDER BY 1"),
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

/// The differences between two catalogs, section by section, or `None`. A
/// line is compared with how many times it occurs, so a duplicated row is a
/// difference.
fn difference(
    (left, fresh): (&str, &BTreeMap<&str, Vec<String>>),
    (right, migrated): (&str, &BTreeMap<&str, Vec<String>>),
) -> Option<String> {
    let mut report = String::new();
    for (section, lines) in fresh {
        let mut counts: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for line in lines {
            counts.entry(line).or_default().0 += 1;
        }
        for line in &migrated[section] {
            counts.entry(line).or_default().1 += 1;
        }
        for (line, (want, got)) in counts.into_iter().filter(|(_, (w, g))| w != g) {
            report.push_str(&format!(
                "[{section}] {want} {left}, {got} {right}:\n  {line}\n"
            ));
        }
    }
    (!report.is_empty()).then_some(report)
}

#[test]
fn a_repeated_line_is_a_difference() {
    let once = BTreeMap::from([("rows", vec!["t (1)".to_string()])]);
    let twice = BTreeMap::from([("rows", vec!["t (1)".to_string(), "t (1)".to_string()])]);
    assert_eq!(difference(("here", &once), ("there", &once)), None);
    assert!(
        difference(("here", &once), ("there", &twice))
            .is_some_and(|r| r.contains("1 here, 2 there"))
    );
}

/// `schema.sql` is the anchor with every numbered migration applied: the two
/// leave the same catalog and the same rows.
#[tokio::test]
#[ignore]
async fn the_migrations_reproduce_the_schema() {
    let migrations = numbered();
    let fresh = Scratch::new("fresh").await;
    let migrated = Scratch::new("migrated").await;
    let session = fresh.connect_as_owner().await;
    apply(&session, "schema.sql", eidola_schema::SCHEMA).await;
    // Each side is read from a fresh session, so no file's session settings
    // shape what the comparison sees. A second run of a `Transaction: none`
    // migration must change nothing.
    for (number, m) in migrations.iter().enumerate() {
        migrated.migrate(number, m).await;
        if m.runs() == 2 {
            let once = catalog(&migrated.connect().await).await;
            migrated.migrate(number, m).await;
            let twice = catalog(&migrated.connect().await).await;
            if let Some(report) = difference(("after one run", &once), ("after two", &twice)) {
                panic!("{} changes the database when run again:\n{report}", m.name);
            }
        }
    }
    let migrated_client = migrated.connect().await;
    let newest = (migrations.len() - 1) as i64;
    assert_eq!(recorded(&migrated_client).await, newest);
    assert_eq!(recorded(&fresh.connect().await).await, newest);
    let strays: Vec<String> = migrated_client
        .query(
            "SELECT c.relname::TEXT FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace \
             WHERE n.nspname = 'public' AND c.relowner <> 'pg_database_owner'::regrole \
             UNION ALL \
             SELECT p.proname::TEXT FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace \
             WHERE n.nspname = 'public' AND p.proowner <> 'pg_database_owner'::regrole \
             AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_proc'::regclass \
             AND d.objid = p.oid AND d.deptype = 'e')",
            &[],
        )
        .await
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect();
    assert_eq!(strays, [""; 0], "not owned by pg_database_owner");
    let (want, got) = (
        catalog(&fresh.connect().await).await,
        catalog(&migrated_client).await,
    );
    assert!(
        !want["relations"].is_empty()
            && !want["columns"].is_empty()
            && !want["constraints"].is_empty(),
        "the catalog query sees the schema"
    );
    assert_eq!(
        want["schemas"],
        ["public"],
        "the comparison covers `public`; extend it before adding another schema"
    );
    if let Some(report) = difference(("in schema.sql", &want), ("after the migrations", &got)) {
        panic!(
            "schema.sql differs from {ANCHOR} with migrations 0001..{:04} applied:\n{report}",
            migrations.len() - 1
        );
    }
}

/// Every deferred step still applies to the current schema, so one cannot
/// rot while other migrations land ahead of it.
#[tokio::test]
#[ignore]
async fn deferred_steps_apply_to_the_current_schema() {
    for (n, step) in deferred().iter().enumerate() {
        let db = Scratch::new(&format!("deferred{n}")).await;
        let session = db.connect_as_owner().await;
        apply(&session, "schema.sql", eidola_schema::SCHEMA).await;
        for _ in 0..step.runs() {
            let session = db.connect().await;
            apply(
                &session,
                &format!("migrations/deferred/{}", step.name),
                &step.sql,
            )
            .await;
        }
    }
}

/// Each table's name and columns.
async fn columns(client: &Client) -> BTreeMap<String, Vec<String>> {
    let mut tables: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in client
        .query(
            "SELECT table_name::TEXT, column_name::TEXT FROM information_schema.columns \
             JOIN information_schema.tables USING (table_schema, table_name) \
             WHERE table_schema = 'public' AND table_type = 'BASE TABLE' \
             ORDER BY table_name, ordinal_position",
            &[],
        )
        .await
        .unwrap()
    {
        tables.entry(row.get(0)).or_default().push(row.get(1));
    }
    tables
}

/// A table's rows, sorted, with the named columns as text.
async fn rows(client: &Client, table: &str, columns: &[String]) -> Vec<Vec<Option<String>>> {
    let list: Vec<String> = columns.iter().map(|c| format!("\"{c}\"::TEXT")).collect();
    let mut rows: Vec<Vec<Option<String>>> = client
        .query(&format!("SELECT {} FROM {table}", list.join(", ")), &[])
        .await
        .unwrap()
        .iter()
        .map(|row| (0..columns.len()).map(|i| row.get(i)).collect())
        .collect();
    rows.sort();
    rows
}

/// **A populated database comes through the migrations.** The fixture has a
/// row in every table of the anchor. After every numbered migration, and then
/// after every deferred step, each table still has the same rows, with the
/// same values in every column that is still there.
#[tokio::test]
#[ignore]
async fn a_populated_database_is_carried_through() {
    let db = Scratch::new("populated").await;
    let migrations = numbered();
    db.migrate(0, &migrations[0]).await;
    apply(&db.connect_as_owner().await, "the fixture", FIXTURE).await;
    let reader = db.connect().await;
    let tables = columns(&reader).await;
    let mut before = BTreeMap::new();
    for (table, columns) in &tables {
        let found = rows(&reader, table, columns).await;
        assert!(!found.is_empty(), "the fixture has no row in {table}");
        before.insert(table, found);
    }

    for (number, m) in migrations.iter().enumerate().skip(1) {
        db.migrate(number, m).await;
    }
    let steps = deferred();
    for step in std::iter::once(None).chain(steps.iter().map(Some)) {
        let when = step.map_or("the numbered migrations", |s| s.name.as_str());
        if let Some(step) = step {
            apply(&db.connect().await, when, &step.sql).await;
        }
        let reader = db.connect().await;
        let now = columns(&reader).await;
        for (table, was) in &tables {
            let Some(now) = now.get(table) else {
                continue;
            };
            let kept: Vec<usize> = (0..was.len()).filter(|&i| now.contains(&was[i])).collect();
            let mut want: Vec<Vec<Option<String>>> = before[table]
                .iter()
                .map(|row| kept.iter().map(|&i| row[i].clone()).collect())
                .collect();
            want.sort();
            let kept: Vec<String> = kept.iter().map(|&i| was[i].clone()).collect();
            assert_eq!(
                rows(&reader, table, &kept).await,
                want,
                "{table}, after {when}"
            );
        }
    }
}

/// Accounts in use at the anchor's schema, loaded after [`FIXTURE`].
const ACCOUNTS_IN_USE: &str = include_str!("fixtures/accounts_in_use.sql");

/// The accounts of [`FIXTURE`] and [`ACCOUNTS_IN_USE`].
const ACCOUNTS: [u128; 5] = [0x0a, 0x0b, 0xa1, 0xb1, 0xc1];

impl Scratch {
    /// A pool of connections to this database, made as the services make
    /// theirs.
    fn pool(&self) -> deadpool_postgres::Pool {
        let mut config = self.config.clone();
        config.dbname(&self.name);
        let tls = eidola_billing::connection::tls_connector(
            std::env::var("DATABASE_SSL_CERT").ok().as_deref(),
        )
        .unwrap();
        deadpool_postgres::Pool::builder(deadpool_postgres::Manager::new(config, tls))
            .max_size(4)
            .build()
            .unwrap()
    }
}

/// What the account service and billing answer about every account: the
/// account, balance, lots, ledger pages, terms not accepted, purchases, refunds,
/// debts, closure, repairs, stored issuances, and where an issuance under each
/// key stands. Only reads, and the issuance check's lock.
async fn answers(pool: &deadpool_postgres::Pool) -> Vec<String> {
    use eidola_server_accounts::db;
    let store = eidola_billing::store::Store::new(pool.clone());
    let client = db::checkout(pool).await.unwrap();
    let mut out = Vec::new();
    let keys: Vec<String> = client
        .query("SELECT id FROM issuer_key ORDER BY id", &[])
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    for key in &keys {
        let separator = db::issuer_key_domain_separator(&client, key).await.unwrap();
        out.push(format!("key {key}: {separator:?}"));
    }
    let documents = db::get_required_documents(&client).await.unwrap();
    let documents: Vec<_> = documents
        .iter()
        .map(|d| (&d.document, d.version, &d.sha256, &d.url))
        .collect();
    out.push(format!("documents: {documents:?}"));
    for account in ACCOUNTS.map(uuid::Uuid::from_u128) {
        let a = db::get_account_by_id(pool, account).await.unwrap();
        out.push(format!(
            "{account}: {} {:?} {} {:?}",
            a.secret_hash, a.stripe_customer_id, a.billing_state, a.created_at
        ));
        let balance = db::get_available_balance(pool, account).await.unwrap();
        out.push(format!("{account} balance: {balance}"));
        let (total, lots) = db::get_balance_pools(pool, account).await.unwrap();
        let lots: Vec<_> = lots
            .iter()
            .map(|l| (l.expires_at, l.pool_amount, &l.source_reason))
            .collect();
        out.push(format!("{account} lots: {total} {lots:?}"));
        let mut after = None;
        loop {
            let page = db::get_ledger_page(pool, account, after, 3)
                .await
                .unwrap()
                .unwrap();
            let Some(last) = page.last() else { break };
            after = Some(last.id);
            let page: Vec<_> = page
                .iter()
                .map(|e| {
                    let key = &e.credential_key_id;
                    (
                        e.id,
                        e.delta,
                        &e.reason,
                        e.expires_at,
                        e.created_at,
                        key,
                        e.credential_credits,
                    )
                })
                .collect();
            out.push(format!("{account} ledger: {page:?}"));
        }
        let history = db::has_stripe_ledger_history(pool, account).await.unwrap();
        out.push(format!("{account} paid: {history}"));
        let terms = db::get_unaccepted_documents(&client, account)
            .await
            .unwrap();
        out.push(format!("{account} terms not accepted: {terms:?}"));
        out.push(format!(
            "{account} purchases: {:?}",
            store.list_purchases(account).await
        ));
        out.push(format!(
            "{account} refunds: {:?}",
            store.list_refunds(account).await
        ));
        out.push(format!(
            "{account} refundable: {:?}",
            store.list_refundable_purchases(account).await
        ));
        out.push(format!("{account} debts: {:?}", store.debts(account).await));
        out.push(format!(
            "{account} state: {:?}",
            store.account_state(account).await
        ));
        out.push(format!(
            "{account} review: {:?}",
            store.review_issues(account).await
        ));
        out.push(format!(
            "{account} repair: {:?}",
            store.reconciliation_status(account).await
        ));
        let stored: Vec<Vec<u8>> = client
            .query(
                "SELECT idempotency_key FROM credential_issuance WHERE account_id = $1 ORDER BY 1",
                &[&account],
            )
            .await
            .unwrap()
            .iter()
            .map(|r| r.get(0))
            .collect();
        for idem in stored.iter().chain([&vec![0x5a; 32]]) {
            let found = db::find_credential_issuance(&client, account, idem)
                .await
                .unwrap();
            out.push(format!("{account} issuance {idem:02x?}: {found:?}"));
            for key in &keys {
                let state = db::resolve_issuance_key(&client, account, idem, key)
                    .await
                    .unwrap();
                out.push(format!(
                    "{account} issuance {idem:02x?} under {key}: {state:?}"
                ));
            }
        }
    }
    out
}

/// **The binaries answer the same through the migrations.** A database made
/// at the anchor and filled with accounts in use answers the account
/// service's and billing's queries the same after every numbered migration,
/// and then after every deferred step; and once every step has been applied,
/// the binaries still issue, check keys, prune and settle a dispute on it.
#[tokio::test]
#[ignore]
async fn the_binaries_answer_the_same_through_the_migrations() {
    use eidola_server_accounts::db;
    let db = Scratch::new("upgrade").await;
    let migrations = numbered();
    db.migrate(0, &migrations[0]).await;
    let owner = db.connect_as_owner().await;
    apply(&owner, "the fixture", FIXTURE).await;
    apply(&owner, "fixtures/accounts_in_use.sql", ACCOUNTS_IN_USE).await;
    let pool = db.pool();
    let before = answers(&pool).await;
    for answer in &before {
        assert!(!answer.contains("Err("), "{answer}");
    }
    assert!(before.iter().any(|a| a.contains("Stored(")));

    for (number, m) in migrations.iter().enumerate().skip(1) {
        db.migrate(number, m).await;
    }
    assert_eq!(
        answers(&pool).await,
        before,
        "after the numbered migrations"
    );
    for step in deferred() {
        let file = format!("migrations/deferred/{}", step.name);
        apply(&db.connect().await, &file, &step.sql).await;
        assert_eq!(answers(&pool).await, before, "after {file}");
    }

    // With every function the schema had dropped, the binaries still write.
    let (a, b) = (uuid::Uuid::from_u128(0xa1), uuid::Uuid::from_u128(0xb1));
    let client = db::checkout(&pool).await.unwrap();
    let key = |seed: u8| {
        let digest = Sha256::digest([seed]);
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    let (retired, issuing, next) = (key(0x1a), key(0x1b), key(0x1c));
    let fresh = [0x42; 32];
    assert_eq!(
        db::resolve_issuance_key(&client, a, &fresh, &retired)
            .await
            .unwrap(),
        db::IssuanceKeyState::Retired
    );
    assert_eq!(
        db::resolve_issuance_key(&client, a, &fresh, &next)
            .await
            .unwrap(),
        db::IssuanceKeyState::Pending
    );
    let issued = db::record_credential_issuance(&client, a, &fresh, &[0x43; 32], &issuing, 100)
        .await
        .unwrap();
    assert!(matches!(issued, db::IssuanceRecord::Issued { .. }));
    assert_eq!(db::get_available_balance(&pool, a).await.unwrap(), 1_950);

    let prunable: i64 = client
        .query_one(
            "SELECT count(*) FROM credential_issuance ci JOIN issuer_key k ON k.id = ci.issuer_key_id \
             WHERE k.accept_until < now() - interval '1 hour'",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert!(prunable >= 1);
    let pruned = db::prune_expired_issuances(
        &pool,
        std::time::Duration::from_secs(3_600),
        std::num::NonZeroU32::MIN,
        std::time::Duration::ZERO,
    )
    .await
    .unwrap();
    assert_eq!(pruned, prunable);
    let left: Vec<(i64, i64)> = client
        .query(
            "SELECT (SELECT count(*) FROM credential_issuance WHERE issuer_key_id = $1), \
                    (SELECT count(*) FROM credential_issuance_allocation WHERE issuer_key_id = $1)",
            &[&retired],
        )
        .await
        .unwrap()
        .iter()
        .map(|r| (r.get(0), r.get(1)))
        .collect();
    assert_eq!(left, [(0, 0)]);

    let store = eidola_billing::store::Store::new(pool.clone());
    assert_eq!(db::get_available_balance(&pool, b).await.unwrap(), -900);
    store
        .reconcile_dispute(&eidola_billing::store::DisputeObservation {
            id: "dp_b1".into(),
            charge_id: "ch_b1".into(),
            amount_minor: 999,
            currency: "usd".into(),
            status: "won".into(),
        })
        .await
        .unwrap();
    assert!(store.debts(b).await.unwrap().is_empty());
    assert_eq!(db::get_available_balance(&pool, b).await.unwrap(), 100);
    drop(client);
    pool.close();
}

/// A migration that records itself refuses to run again, or before the one it
/// follows, and 0003 refuses a database that has not had 0001 and 0002, or
/// whose objects are not the migrating role's to change.
#[tokio::test]
#[ignore]
async fn a_migration_out_of_turn_is_refused() {
    let migrations = numbered();
    let first = &migrations[FIRST_RECORDED];
    let db = Scratch::new("order").await;
    let refusal = async |sql: &str| {
        let session = db.connect().await;
        let mut refused = None;
        for statement in split_statements(sql).unwrap() {
            if let Err(e) = session.batch_execute(&statement.sql).await {
                refused = Some(e.as_db_error().unwrap().message().to_string());
                break;
            }
        }
        refused.expect("refused")
    };
    for (number, m) in migrations.iter().enumerate().take(FIRST_RECORDED) {
        if number > 0 {
            let why = refusal(&first.sql).await;
            assert!(why.contains(&format!("migration {number:04}")), "{why}");
        }
        db.migrate(number, m).await;
    }
    // Nor can it, or any later one, change what another role owns.
    let admin = db.connect().await;
    admin
        .batch_execute("ALTER TABLE nullifier OWNER TO CURRENT_USER")
        .await
        .unwrap();
    let why = refusal(&first.sql).await;
    assert_eq!(why, "not owned by pg_database_owner: nullifier");
    admin
        .batch_execute("ALTER TABLE nullifier OWNER TO pg_database_owner")
        .await
        .unwrap();
    db.migrate(FIRST_RECORDED, first).await;
    let later = |number: usize| {
        format!(
            "BEGIN; {}; COMMIT;",
            record_statement(number, &format!("{number:04}_later.sql"), true)
        )
    };
    let why = refusal(&first.sql).await;
    assert!(why.contains("already exists"), "{why}");
    let why = refusal(&later(5)).await;
    assert!(why.contains("foreign key"), "{why}");
    let session = db.connect().await;
    session.batch_execute(&later(4)).await.unwrap();
    let why = refusal(&later(4)).await;
    assert!(why.contains("duplicate key"), "{why}");
    assert_eq!(recorded(&session).await, 4);
}

/// The layout test refuses a file that forgets its role or its record.
#[test]
fn a_migration_must_set_its_role_and_record_itself() {
    let check = |sql: &str, number: Option<usize>| {
        let m = Migration {
            name: "0007_example.sql".into(),
            sql: sql.into(),
        };
        std::panic::catch_unwind(|| check_role_and_record("example", &m, number)).is_ok()
    };
    let record =
        "INSERT INTO schema_migration (number, name, previous)\n    VALUES (7, '0007_example', 6)";
    let role = "SET LOCAL ROLE pg_database_owner;";
    assert!(check(
        &format!("BEGIN; {role} SELECT 1; {record}; COMMIT;"),
        Some(7)
    ));
    assert!(!check(
        &format!("BEGIN; SELECT 1; {record}; COMMIT;"),
        Some(7)
    ));
    assert!(!check(&format!("BEGIN; {role} SELECT 1; COMMIT;"), Some(7)));
    assert!(!check(&format!("BEGIN; {role} {record}; COMMIT;"), Some(8)));
    assert!(!check(&format!("BEGIN; {role} {record}; COMMIT;"), None));
    let none = "-- Transaction: none\nSET ROLE pg_database_owner; SELECT 1;";
    assert!(check(
        &format!("{none} {record} ON CONFLICT (number) DO NOTHING;"),
        Some(7)
    ));
    assert!(!check(&format!("{none} {record};"), Some(7)));
    assert!(check(none, None));
}
