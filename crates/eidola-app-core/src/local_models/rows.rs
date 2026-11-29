//! The `local_model` and `local_model_folder` tables: the models a reader
//! added to the local backend, and the folders detection also looks in.
//! Every build carries them (the schema is one), and only a desktop build has
//! anything to add.

use turso::{Connection, Value};

use super::{LocalModelSource, LocalModelSpec};
use crate::error::AppError;

/// A file's identity as a check reads it without hashing: where the locator
/// resolved, and the size and modification time of every part together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FileStat {
    pub(crate) path: String,
    pub(crate) size_bytes: u64,
    pub(crate) mtime_ms: i64,
}

/// A hashed observation of a file: its stat and the SHA-256 of its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Observation {
    pub(crate) stat: FileStat,
    pub(crate) sha256: String,
}

/// One row of `local_model`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalModelRow {
    pub(crate) slug: String,
    pub(crate) display_name: String,
    pub(crate) spec: LocalModelSpec,
    /// The accepted file and its hash.
    pub(crate) accepted: Observation,
    /// A file of another hash the locator named at the last check: the row
    /// is changed while this is set.
    pub(crate) seen: Option<Observation>,
    pub(crate) source_url: Option<String>,
    pub(crate) added_at: i64,
    pub(crate) updated_at: i64,
}

const COLUMNS: &str = "slug, display_name, source, root, locator, path, sha256, size_bytes, \
     mtime_ms, seen_path, seen_sha256, seen_size_bytes, seen_mtime_ms, source_url, added_at, \
     updated_at";

fn row_from(row: &turso::Row) -> Result<LocalModelRow, AppError> {
    let source: String = row.get(2).map_err(AppError::db)?;
    let source = LocalModelSource::parse(&source).ok_or_else(|| AppError::Database {
        message: format!("unknown local model source `{source}`"),
    })?;
    let seen = match (
        row.get::<Option<String>>(9).map_err(AppError::db)?,
        row.get::<Option<String>>(10).map_err(AppError::db)?,
        row.get::<Option<i64>>(11).map_err(AppError::db)?,
        row.get::<Option<i64>>(12).map_err(AppError::db)?,
    ) {
        (Some(path), Some(sha256), Some(size), Some(mtime_ms)) => Some(Observation {
            stat: FileStat {
                path,
                size_bytes: size.max(0) as u64,
                mtime_ms,
            },
            sha256,
        }),
        _ => None,
    };
    Ok(LocalModelRow {
        slug: row.get(0).map_err(AppError::db)?,
        display_name: row.get(1).map_err(AppError::db)?,
        spec: LocalModelSpec {
            source,
            root: row.get(3).map_err(AppError::db)?,
            locator: row.get(4).map_err(AppError::db)?,
        },
        accepted: Observation {
            stat: FileStat {
                path: row.get(5).map_err(AppError::db)?,
                size_bytes: row.get::<i64>(7).map_err(AppError::db)?.max(0) as u64,
                mtime_ms: row.get(8).map_err(AppError::db)?,
            },
            sha256: row.get(6).map_err(AppError::db)?,
        },
        seen,
        source_url: row.get(13).map_err(AppError::db)?,
        added_at: row.get(14).map_err(AppError::db)?,
        updated_at: row.get(15).map_err(AppError::db)?,
    })
}

#[cfg(any(feature = "desktop", feature = "test-support"))]
fn text(v: Option<&str>) -> Value {
    match v {
        Some(s) => Value::Text(s.to_string()),
        None => Value::Null,
    }
}

#[cfg(feature = "desktop")]
/// Every added model, by slug.
pub(crate) async fn list_local_models(conn: &Connection) -> Result<Vec<LocalModelRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!("SELECT {COLUMNS} FROM local_model ORDER BY slug"))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(row_from(&row)?);
    }
    Ok(out)
}

/// One added model.
pub(crate) async fn get_local_model(
    conn: &Connection,
    slug: &str,
) -> Result<Option<LocalModelRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {COLUMNS} FROM local_model WHERE slug = ?1"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(slug.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(Some(row_from(&row)?)),
        None => Ok(None),
    }
}

#[cfg(any(feature = "desktop", feature = "test-support"))]
/// Add a model. Fails on a slug already taken.
pub(crate) async fn insert_local_model(
    conn: &Connection,
    row: &LocalModelRow,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO local_model (slug, display_name, origin, source, root, locator, path, \
         sha256, size_bytes, mtime_ms, source_url, added_at, updated_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
        vec![
            Value::Text(row.slug.clone()),
            Value::Text(row.display_name.clone()),
            Value::Text(row.spec.source.origin().as_str().to_string()),
            Value::Text(row.spec.source.as_str().to_string()),
            text(row.spec.root.as_deref()),
            Value::Text(row.spec.locator.clone()),
            Value::Text(row.accepted.stat.path.clone()),
            Value::Text(row.accepted.sha256.clone()),
            Value::Integer(row.accepted.stat.size_bytes as i64),
            Value::Integer(row.accepted.stat.mtime_ms),
            text(row.source_url.as_deref()),
            Value::Integer(row.added_at),
            Value::Integer(row.updated_at),
        ],
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to add local model `{}`: {e}", row.slug),
    })?;
    Ok(())
}

#[cfg(feature = "desktop")]
/// Forget a model's row. Returns whether one was removed.
pub(crate) async fn delete_local_model_row(
    conn: &Connection,
    slug: &str,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "DELETE FROM local_model WHERE slug = ?1",
            (Value::Text(slug.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

#[cfg(feature = "desktop")]
/// Record what a check found, **conditioned on the row still holding the
/// accepted hash and the seen state it was read with**, so a check that
/// raced an accept or another check writes nothing. `accepted` replaces the
/// accepted file's stat (same hash, new path, size or mtime); `seen`
/// replaces the changed state (`None` clears it). Returns whether the row
/// was written.
pub(crate) async fn record_check(
    conn: &Connection,
    slug: &str,
    read: &LocalModelRow,
    accepted: &FileStat,
    seen: Option<&Observation>,
    now: i64,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "UPDATE local_model SET path = ?3, size_bytes = ?4, mtime_ms = ?5, \
             seen_path = ?6, seen_sha256 = ?7, seen_size_bytes = ?8, seen_mtime_ms = ?9, \
             updated_at = ?10 \
             WHERE slug = ?1 AND sha256 = ?2 AND seen_sha256 IS ?11 AND seen_path IS ?12",
            vec![
                Value::Text(slug.to_string()),
                Value::Text(read.accepted.sha256.clone()),
                Value::Text(accepted.path.clone()),
                Value::Integer(accepted.size_bytes as i64),
                Value::Integer(accepted.mtime_ms),
                text(seen.map(|s| s.stat.path.as_str())),
                text(seen.map(|s| s.sha256.as_str())),
                seen.map_or(Value::Null, |s| Value::Integer(s.stat.size_bytes as i64)),
                seen.map_or(Value::Null, |s| Value::Integer(s.stat.mtime_ms)),
                Value::Integer(now),
                text(read.seen.as_ref().map(|s| s.sha256.as_str())),
                text(read.seen.as_ref().map(|s| s.stat.path.as_str())),
            ],
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

#[cfg(feature = "desktop")]
/// Accept a changed model's new file: `seen` becomes the accepted state.
/// Conditioned on the row still being changed to exactly `seen`, so an
/// accept never promotes bytes the reader was not shown. Returns whether it
/// did.
pub(crate) async fn accept_seen(
    conn: &Connection,
    slug: &str,
    seen: &Observation,
    now: i64,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "UPDATE local_model SET path = seen_path, sha256 = seen_sha256, \
             size_bytes = seen_size_bytes, mtime_ms = seen_mtime_ms, seen_path = NULL, \
             seen_sha256 = NULL, seen_size_bytes = NULL, seen_mtime_ms = NULL, updated_at = ?2 \
             WHERE slug = ?1 AND seen_sha256 = ?3 AND seen_path = ?4 AND seen_size_bytes = ?5 \
             AND seen_mtime_ms = ?6",
            vec![
                Value::Text(slug.to_string()),
                Value::Integer(now),
                Value::Text(seen.sha256.clone()),
                Value::Text(seen.stat.path.clone()),
                Value::Integer(seen.stat.size_bytes as i64),
                Value::Integer(seen.stat.mtime_ms),
            ],
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

#[cfg(feature = "desktop")]
/// The folders detection looks in beside the well-known places, in the order
/// they were added.
pub(crate) async fn list_local_model_folders(conn: &Connection) -> Result<Vec<String>, AppError> {
    let mut stmt = conn
        .prepare("SELECT path FROM local_model_folder ORDER BY added_at, path")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(row.get(0).map_err(AppError::db)?);
    }
    Ok(out)
}

#[cfg(feature = "desktop")]
/// Add a folder. Returns whether it was new.
pub(crate) async fn insert_local_model_folder(
    conn: &Connection,
    path: &str,
    now: i64,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "INSERT OR IGNORE INTO local_model_folder (path, added_at) VALUES (?1, ?2)",
            (Value::Text(path.to_string()), Value::Integer(now)),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

#[cfg(feature = "desktop")]
/// Remove a folder. Returns whether it was there.
pub(crate) async fn delete_local_model_folder(
    conn: &Connection,
    path: &str,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "DELETE FROM local_model_folder WHERE path = ?1",
            (Value::Text(path.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

#[cfg(all(test, feature = "desktop"))]
mod tests {
    use super::*;

    fn row(
        slug: &str,
        source: LocalModelSource,
        root: Option<&str>,
        locator: &str,
    ) -> LocalModelRow {
        LocalModelRow {
            slug: slug.into(),
            display_name: slug.into(),
            spec: LocalModelSpec {
                source,
                root: root.map(str::to_string),
                locator: locator.into(),
            },
            accepted: Observation {
                stat: FileStat {
                    path: "/models/m.gguf".into(),
                    size_bytes: 1,
                    mtime_ms: 0,
                },
                sha256: "0".repeat(64),
            },
            seen: None,
            source_url: None,
            added_at: 0,
            updated_at: 0,
        }
    }

    /// A spec is added once, a single file's (which has no root) included:
    /// the schema refuses a second row for it under any slug.
    #[tokio::test]
    async fn a_spec_has_one_row() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::db::open(dir.path()).await.unwrap();
        let conn = crate::db::connect(&db).await.unwrap();
        let folder = |slug| row(slug, LocalModelSource::Folder, Some("/models"), "m.gguf");
        let file = |slug| row(slug, LocalModelSource::File, None, "/models/m.gguf");

        insert_local_model(&conn, &folder("a")).await.unwrap();
        assert!(insert_local_model(&conn, &folder("b")).await.is_err());
        insert_local_model(&conn, &file("c")).await.unwrap();
        assert!(insert_local_model(&conn, &file("d")).await.is_err());
        // Another spec of the same root or locator is another row.
        insert_local_model(
            &conn,
            &row("e", LocalModelSource::Folder, Some("/other"), "m.gguf"),
        )
        .await
        .unwrap();
        insert_local_model(
            &conn,
            &row("f", LocalModelSource::File, None, "/other/m.gguf"),
        )
        .await
        .unwrap();
    }
}
