//! Unsent replies, and unsaved edits of posts, saved with their space.
//!
//! A draft is outside the conversation until it is posted: it is no `action`,
//! so no tree, model context or search reads one, and it does not count as a
//! use of its space (see the `draft` table in `schema.sql`).
//!
//! **Saves may arrive in any order.** A client saves while the person types
//! and does not hold its post, or its window's close, for a save still on its
//! way. Each save carries a revision the client only ever raises, so a late one
//! never overwrites a newer one. Saves, reads and posts of drafts take turns: a
//! save that meets a post waits to hear how it went, and then either applies or
//! finds the draft gone. An edit needs no such care: one that names a
//! superseded generation is over, so a save of it stores nothing.

use std::collections::HashMap;

use turso::{Connection, Value};
use uuid::Uuid;

use crate::changes::Change;
use crate::error::AppError;
use crate::{AppCore, Inner, PostResult, ReferenceSpec, db, join_err, now_ms, quote_snippet};

/// Mint the id a new draft is saved under (UUIDv7, like a space's).
pub fn new_draft_id() -> String {
    Uuid::now_v7().to_string()
}

/// What an unsaved edit changes: which generation of which post, and which of
/// its quotes it takes off. The new text is the draft's body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostEdit {
    pub action_id: String,
    /// By their ordinals on the post.
    pub removed_references: Vec<i64>,
}

/// A draft as a client saves it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftWrite {
    pub id: String,
    pub space_id: String,
    /// The post this draft replies to; `None` in a space with no posts.
    pub parent_action_id: Option<String>,
    pub body: String,
    /// Quoted passages by the ordinal the body's `{{ embed N }}` names.
    pub references: Vec<(i64, ReferenceSpec)>,
    /// Set when this is an edit of a post rather than a reply to one.
    pub edits: Option<PostEdit>,
    /// Larger than that of every earlier save of this draft.
    pub revision: u64,
}

impl DraftWrite {
    /// Nothing written and nothing quoted: saving it removes the stored draft.
    /// An edit that empties its post is still an edit.
    fn is_blank(&self) -> bool {
        self.edits.is_none() && self.body.trim().is_empty() && self.references.is_empty()
    }
}

/// A stored draft.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceDraft {
    pub id: String,
    /// The post this draft replies to, as its item's **current** generation.
    pub parent_action_id: Option<String>,
    pub body: String,
    pub references: Vec<DraftReference>,
    /// Set when this is an edit of a post rather than a reply to one.
    pub edits: Option<PostEdit>,
}

/// One passage a stored draft quotes, with what its footnote row shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftReference {
    pub ordinal: i64,
    pub spec: ReferenceSpec,
    /// The quoted markdown; `None` when there is no range, or it does not map
    /// onto the block (see [`crate::PostReference::snippet`]).
    pub snippet: Option<String>,
    /// The quoted post's author, as its own space names it.
    pub author_label: String,
    pub author_kind: String,
}

/// What this process last decided about one draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftMark {
    /// The newest revision saved.
    Saved(u64),
    /// It became a post: no save applies.
    Posted,
}

/// The order of this process's draft writes, by draft id. Held across each
/// save, post and read of drafts, so none sees another half done.
#[derive(Default)]
pub(crate) struct DraftMarks(tokio::sync::Mutex<HashMap<String, DraftMark>>);

/// Delete a draft and its quotes. Runs in the caller's transaction.
pub(crate) async fn delete(conn: &Connection, id: &str) -> Result<(), AppError> {
    for stmt in [
        "DELETE FROM draft_reference WHERE draft_id = ?1",
        "DELETE FROM draft_removal WHERE draft_id = ?1",
        "DELETE FROM draft WHERE id = ?1",
    ] {
        conn.execute(stmt, (Value::Text(id.to_string()),))
            .await
            .map_err(AppError::db)?;
    }
    Ok(())
}

/// Delete every unsaved edit of a post. Runs in the caller's transaction.
/// Returns whether there was one.
pub(crate) async fn delete_edits_of(
    conn: &Connection,
    space_id: &str,
    item_id: &str,
) -> Result<bool, AppError> {
    let mut rows = conn
        .query(
            "SELECT d.id FROM draft d \
             JOIN action a ON a.id = d.edits_action_id \
             WHERE a.space_id = ?1 AND a.item_id = ?2",
            (
                Value::Text(space_id.to_string()),
                Value::Text(item_id.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    let mut ids = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        ids.push(row.get::<String>(0).map_err(AppError::db)?);
    }
    drop(rows);
    for id in &ids {
        delete(conn, id).await?;
    }
    Ok(!ids.is_empty())
}

/// Whether `action_id` is its item's current generation.
async fn is_current(conn: &Connection, action_id: &str) -> Result<bool, AppError> {
    let mut rows = conn
        .query(
            "SELECT 1 FROM item_current WHERE current_action_id = ?1",
            (Value::Text(action_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    Ok(rows.next().await.map_err(AppError::db)?.is_some())
}

fn text(v: Option<&str>) -> Value {
    v.map_or(Value::Null, |s| Value::Text(s.to_string()))
}

fn integer(v: Option<i64>) -> Value {
    v.map_or(Value::Null, Value::Integer)
}

/// Replace the stored draft with `draft`, whole. `false` when its space does
/// not exist, and nothing is written.
async fn save_body(conn: &Connection, draft: &DraftWrite, now: i64) -> Result<bool, AppError> {
    if db::get_space(conn, &draft.space_id).await?.is_none() {
        return Ok(false);
    }
    let over = match &draft.edits {
        Some(edit) => !is_current(conn, &edit.action_id).await?,
        None => draft.is_blank(),
    };
    if over {
        delete(conn, &draft.id).await?;
        return Ok(true);
    }
    conn.execute(
        "INSERT INTO draft \
         (id, space_id, parent_action_id, body, created_at, updated_at, edits_action_id) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?5, ?6) \
         ON CONFLICT (id) DO UPDATE SET \
             parent_action_id = excluded.parent_action_id, \
             body = excluded.body, \
             updated_at = excluded.updated_at, \
             edits_action_id = excluded.edits_action_id",
        (
            Value::Text(draft.id.clone()),
            Value::Text(draft.space_id.clone()),
            text(draft.parent_action_id.as_deref()),
            Value::Text(draft.body.clone()),
            Value::Integer(now),
            text(draft.edits.as_ref().map(|e| e.action_id.as_str())),
        ),
    )
    .await
    .map_err(AppError::db)?;
    for stmt in [
        "DELETE FROM draft_reference WHERE draft_id = ?1",
        "DELETE FROM draft_removal WHERE draft_id = ?1",
    ] {
        conn.execute(stmt, (Value::Text(draft.id.clone()),))
            .await
            .map_err(AppError::db)?;
    }
    for ordinal in draft.edits.iter().flat_map(|e| &e.removed_references) {
        conn.execute(
            "INSERT INTO draft_removal (draft_id, ordinal) VALUES (?1, ?2)",
            (Value::Text(draft.id.clone()), Value::Integer(*ordinal)),
        )
        .await
        .map_err(AppError::db)?;
    }
    for (ordinal, spec) in &draft.references {
        conn.execute(
            "INSERT INTO draft_reference \
             (draft_id, ordinal, antecedent_action_id, content_block_id, \
              range_start, range_end, annotation) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            (
                Value::Text(draft.id.clone()),
                Value::Integer(*ordinal),
                Value::Text(spec.antecedent_action_id.clone()),
                text(spec.content_block_id.as_deref()),
                integer(spec.range_start),
                integer(spec.range_end),
                text(spec.annotation.as_deref()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    }
    Ok(true)
}

async fn references(conn: &Connection, draft_id: &str) -> Result<Vec<DraftReference>, AppError> {
    let sql = format!(
        "SELECT r.ordinal, r.antecedent_action_id, r.content_block_id, \
                r.range_start, r.range_end, r.annotation, cb.text_content, \
                ant.action_type, cb.block_type, {}, p.kind \
         FROM draft_reference r \
         JOIN action ant ON ant.id = r.antecedent_action_id \
         {} \
         LEFT JOIN content_block cb ON cb.id = r.content_block_id \
         WHERE r.draft_id = ?1 \
         ORDER BY r.ordinal ASC",
        db::POST_AUTHOR_LABEL_SQL,
        db::POST_AUTHOR_JOIN_SQL,
    );
    let mut rows = conn
        .query(&sql, (Value::Text(draft_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        let range_start = row.get::<Option<i64>>(3).map_err(AppError::db)?;
        let range_end = row.get::<Option<i64>>(4).map_err(AppError::db)?;
        let block_text = row.get::<Option<String>>(6).map_err(AppError::db)?;
        let action_type = row.get::<String>(7).map_err(AppError::db)?;
        let block_type = row.get::<Option<String>>(8).map_err(AppError::db)?;
        let quotable = db::is_post_action_type(&action_type)
            && block_type.as_deref() == Some(db::QUOTABLE_BLOCK_TYPE);
        let snippet = match (block_text, range_start, range_end) {
            (Some(text), Some(start), Some(end)) if quotable => {
                quote_snippet(&text, start, end).map(str::to_string)
            }
            _ => None,
        };
        out.push(DraftReference {
            ordinal: row.get::<i64>(0).map_err(AppError::db)?,
            spec: ReferenceSpec {
                antecedent_action_id: row.get::<String>(1).map_err(AppError::db)?,
                content_block_id: row.get::<Option<String>>(2).map_err(AppError::db)?,
                range_start,
                range_end,
                annotation: row.get::<Option<String>>(5).map_err(AppError::db)?,
            },
            snippet,
            author_label: row.get::<String>(9).map_err(AppError::db)?,
            author_kind: row.get::<String>(10).map_err(AppError::db)?,
        });
    }
    Ok(out)
}

async fn removals(conn: &Connection, draft_id: &str) -> Result<Vec<i64>, AppError> {
    let mut rows = conn
        .query(
            "SELECT ordinal FROM draft_removal WHERE draft_id = ?1 ORDER BY ordinal ASC",
            (Value::Text(draft_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(row.get::<i64>(0).map_err(AppError::db)?);
    }
    Ok(out)
}

async fn list(conn: &Connection, space_id: &str) -> Result<Vec<SpaceDraft>, AppError> {
    let mut rows = conn
        .query(
            "SELECT d.id, COALESCE(tip.current_action_id, d.parent_action_id), d.body, \
                    d.edits_action_id \
             FROM draft d \
             LEFT JOIN action parent ON parent.id = d.parent_action_id \
             LEFT JOIN item_current tip \
               ON tip.space_id = parent.space_id AND tip.item_id = parent.item_id \
             WHERE d.space_id = ?1 \
             ORDER BY d.created_at ASC, d.id ASC",
            (Value::Text(space_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(SpaceDraft {
            id: row.get::<String>(0).map_err(AppError::db)?,
            parent_action_id: row.get::<Option<String>>(1).map_err(AppError::db)?,
            body: row.get::<String>(2).map_err(AppError::db)?,
            references: Vec::new(),
            edits: row
                .get::<Option<String>>(3)
                .map_err(AppError::db)?
                .map(|action_id| PostEdit {
                    action_id,
                    removed_references: Vec::new(),
                }),
        });
    }
    for draft in &mut out {
        draft.references = references(conn, &draft.id).await?;
        if let Some(edit) = &mut draft.edits {
            edit.removed_references = removals(conn, &draft.id).await?;
        }
    }
    Ok(out)
}

impl Inner {
    async fn save_draft(&self, draft: &DraftWrite) -> Result<bool, AppError> {
        let mut marks = self.draft_marks.0.lock().await;
        match marks.get(&draft.id) {
            Some(DraftMark::Posted) => return Ok(true),
            Some(DraftMark::Saved(newest)) if *newest >= draft.revision => return Ok(true),
            _ => {}
        }
        let conn = self.db_conn().await?;
        db::begin_write(&conn).await?;
        let saved = match save_body(&conn, draft, now_ms()).await {
            Ok(saved) => {
                conn.execute("COMMIT", ()).await.map_err(AppError::db)?;
                saved
            }
            Err(e) => {
                let _ = conn.execute("ROLLBACK", ()).await;
                return Err(e);
            }
        };
        if saved {
            marks.insert(draft.id.clone(), DraftMark::Saved(draft.revision));
            drop(marks);
            self.bus.emit(Change::Drafts(draft.space_id.clone()));
        }
        Ok(saved)
    }

    /// [`Inner::post`], consuming `draft` in the transaction that writes the
    /// post. A refused post leaves the stored draft, and its saves, as they
    /// were.
    async fn post_draft(
        &self,
        draft: &str,
        space_id: &str,
        prompt: &str,
        reply_to: Option<&str>,
        references: &[ReferenceSpec],
    ) -> Result<PostResult, AppError> {
        let mut marks = self.draft_marks.0.lock().await;
        let posted = self
            .post_from(Some(space_id), prompt, reply_to, references, Some(draft))
            .await?;
        marks.insert(draft.to_string(), DraftMark::Posted);
        drop(marks);
        self.bus.emit(Change::Drafts(space_id.to_string()));
        Ok(posted)
    }

    async fn space_drafts(&self, space_id: &str) -> Result<Vec<SpaceDraft>, AppError> {
        let _turn = self.draft_marks.0.lock().await;
        list(&self.db_conn().await?, space_id).await
    }
}

impl AppCore {
    /// The drafts saved in a space, oldest first. Pure read.
    pub async fn space_drafts(&self, space_id: String) -> Result<Vec<SpaceDraft>, AppError> {
        let inner = self.inner.clone();
        self.runtime
            .spawn(async move { inner.space_drafts(&space_id).await })
            .await
            .map_err(join_err)?
    }

    /// Save a draft, replacing what was stored under its id. One with no text
    /// and no quotes is removed. Returns `false`, writing nothing, when the
    /// space does not exist. A save older than one already applied, or of a
    /// draft since posted, changes nothing.
    ///
    /// Emits [`Change::Drafts`].
    pub async fn save_draft(&self, draft: DraftWrite) -> Result<bool, AppError> {
        let inner = self.inner.clone();
        self.runtime
            .spawn(async move { inner.save_draft(&draft).await })
            .await
            .map_err(join_err)?
    }

    /// [`Self::post_with_references`] for a post written from a saved draft:
    /// the draft is deleted in the same transaction, so there is never a
    /// moment with both or with neither.
    pub async fn post_draft(
        &self,
        draft_id: String,
        prompt: String,
        space_id: String,
        reply_to: Option<String>,
        references: Vec<ReferenceSpec>,
    ) -> Result<PostResult, AppError> {
        let inner = self.inner.clone();
        self.runtime
            .spawn(async move {
                inner
                    .post_draft(
                        &draft_id,
                        &space_id,
                        &prompt,
                        reply_to.as_deref(),
                        &references,
                    )
                    .await
            })
            .await
            .map_err(join_err)?
    }
}
