//! The migrations directory against `schema.sql`.
//!
//! Without a database: every file is named, numbered and headed as `README.md`
//! describes, the anchor is unchanged, every file splits into statements, and
//! every migration but the anchor passes squawk's linter, with the rules and
//! exceptions `README.md` describes. With one (the `#[ignore]`d tests, given
//! `BILLING_TEST_DATABASE_URL`, and `DATABASE_SSL_CERT` for a root outside the
//! WebPKI): the anchor with every numbered migration applied has the catalog a
//! fresh `schema.sql` has, and every deferred step applies to a fresh
//! `schema.sql`. The database tests create and drop databases of their own, so
//! the role needs `CREATEDB`.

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
        Scratch { name, config, tls }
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

/// What a schema is, as the catalog of `public` states it: every relation,
/// column, constraint, index, function, view, rule, trigger, type, sequence,
/// policy and comment, and the rows of every table and populated materialized
/// view; and which schemas and extensions the database has. Objects an
/// extension owns are left out. Grants and owners are not the schema's (they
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
             WHERE n.nspname = 'public' \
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
    apply(&fresh.connect().await, "schema.sql", eidola_schema::SCHEMA).await;
    // Each file in a session of its own, as each `psql -f` runs, and each
    // side read from a fresh session, so no file's session settings shape
    // what the comparison sees. A second
    // run of a `Transaction: none` migration must change nothing.
    for m in &migrations {
        let file = format!("migrations/{}", m.name);
        apply(&migrated.connect().await, &file, &m.sql).await;
        if m.runs() == 2 {
            let once = catalog(&migrated.connect().await).await;
            apply(&migrated.connect().await, &file, &m.sql).await;
            let twice = catalog(&migrated.connect().await).await;
            if let Some(report) = difference(("after one run", &once), ("after two", &twice)) {
                panic!("{file} changes the database when run again:\n{report}");
            }
        }
    }
    let migrated_client = migrated.connect().await;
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
        apply(&db.connect().await, "schema.sql", eidola_schema::SCHEMA).await;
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
