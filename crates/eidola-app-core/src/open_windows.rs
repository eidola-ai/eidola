//! The windows open on this profile, kept so the next launch can reopen them.
//!
//! The desktop app writes the whole list whenever it changes, not as it quits:
//! a quit has no time for it, and a crash gives no notice. A window leaves the
//! list when the person closes it, and stays on it when the app goes away
//! underneath it.
//!
//! **A listed space is not swept at launch.** An untouched space is normally
//! discarded with its last window, and the launch sweep collects what a crash
//! left behind (see [`crate::db`]'s pristine-space notes); one that is about to
//! be reopened is neither.

use turso::{Connection, Value};
use uuid::Uuid;

use crate::error::AppError;
use crate::{AppCore, Inner, db, join_err};

/// What a window shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowContent {
    Space(String),
    Library,
    Settings,
    Record,
}

impl WindowContent {
    fn columns(&self) -> (&'static str, Option<&str>) {
        match self {
            Self::Space(id) => ("space", Some(id)),
            Self::Library => ("library", None),
            Self::Settings => ("settings", None),
            Self::Record => ("record", None),
        }
    }

    fn from_columns(kind: &str, space_id: Option<String>) -> Option<Self> {
        match (kind, space_id) {
            ("space", Some(id)) => Some(Self::Space(id)),
            ("library", None) => Some(Self::Library),
            ("settings", None) => Some(Self::Settings),
            ("record", None) => Some(Self::Record),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindowState {
    #[default]
    Windowed,
    Maximized,
    Fullscreen,
}

impl WindowState {
    fn as_str(self) -> &'static str {
        match self {
            Self::Windowed => "windowed",
            Self::Maximized => "maximized",
            Self::Fullscreen => "fullscreen",
        }
    }

    fn parse(s: &str) -> Self {
        match s {
            "maximized" => Self::Maximized,
            "fullscreen" => Self::Fullscreen,
            _ => Self::Windowed,
        }
    }
}

/// Where a window sits, in logical pixels from its display's top left. For a
/// maximized or fullscreen window, the frame it returns to.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindowFrame {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpenWindow {
    pub kind: WindowContent,
    /// The display it is on, by the platform's lasting identifier.
    pub display: Option<String>,
    pub frame: WindowFrame,
    pub state: WindowState,
    /// The saved draft being written in it, if one is.
    pub active_draft_id: Option<String>,
    pub inspector_open: bool,
}

/// The newest list saved. Held across a save, so a save that was overtaken
/// changes nothing.
#[derive(Default)]
pub(crate) struct SavedRevision(tokio::sync::Mutex<u64>);

async fn list(conn: &Connection) -> Result<Vec<OpenWindow>, AppError> {
    let mut rows = conn
        .query(
            "SELECT w.kind, w.space_id, w.display, w.x, w.y, w.width, w.height, \
                    w.state, w.active_draft_id, w.inspector_open \
             FROM open_window w \
             LEFT JOIN space s ON s.id = w.space_id \
             WHERE s.archived_at IS NULL \
             ORDER BY w.position ASC",
            (),
        )
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        let Some(kind) = WindowContent::from_columns(
            &row.get::<String>(0).map_err(AppError::db)?,
            row.get::<Option<String>>(1).map_err(AppError::db)?,
        ) else {
            continue;
        };
        out.push(OpenWindow {
            kind,
            display: row.get::<Option<String>>(2).map_err(AppError::db)?,
            frame: WindowFrame {
                x: row.get::<f64>(3).map_err(AppError::db)?,
                y: row.get::<f64>(4).map_err(AppError::db)?,
                width: row.get::<f64>(5).map_err(AppError::db)?,
                height: row.get::<f64>(6).map_err(AppError::db)?,
            },
            state: WindowState::parse(&row.get::<String>(7).map_err(AppError::db)?),
            active_draft_id: row.get::<Option<String>>(8).map_err(AppError::db)?,
            inspector_open: row.get::<i64>(9).map_err(AppError::db)? != 0,
        });
    }
    Ok(out)
}

/// Those of `space_ids` that are archived.
async fn archived(conn: &Connection, space_ids: Vec<String>) -> Result<Vec<String>, AppError> {
    let mut out = Vec::new();
    for id in space_ids {
        let mut rows = conn
            .query(
                "SELECT 1 FROM space WHERE id = ?1 AND archived_at IS NOT NULL",
                (Value::Text(id.clone()),),
            )
            .await
            .map_err(AppError::db)?;
        if rows.next().await.map_err(AppError::db)?.is_some() {
            out.push(id);
        }
    }
    Ok(out)
}

/// Replace the list. `false` when a window's space has no row (yet): that
/// window is left out, and the rest are saved.
async fn save_body(conn: &Connection, windows: &[OpenWindow]) -> Result<bool, AppError> {
    conn.execute("DELETE FROM open_window", ())
        .await
        .map_err(AppError::db)?;
    let mut complete = true;
    for (position, window) in windows.iter().enumerate() {
        let (kind, space_id) = window.kind.columns();
        if let Some(id) = space_id
            && db::get_space(conn, id).await?.is_none()
        {
            complete = false;
            continue;
        }
        let text = |v: Option<&str>| v.map_or(Value::Null, |s| Value::Text(s.to_string()));
        conn.execute(
            "INSERT INTO open_window \
             (id, position, kind, space_id, display, x, y, width, height, state, \
              active_draft_id, inspector_open) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            (
                Value::Text(Uuid::now_v7().to_string()),
                Value::Integer(position as i64),
                Value::Text(kind.to_string()),
                text(space_id),
                text(window.display.as_deref()),
                Value::Real(window.frame.x),
                Value::Real(window.frame.y),
                Value::Real(window.frame.width),
                Value::Real(window.frame.height),
                Value::Text(window.state.as_str().to_string()),
                text(window.active_draft_id.as_deref()),
                Value::Integer(i64::from(window.inspector_open)),
            ),
        )
        .await
        .map_err(AppError::db)?;
    }
    Ok(complete)
}

impl Inner {
    async fn save_open_windows(
        &self,
        windows: &[OpenWindow],
        revision: u64,
    ) -> Result<bool, AppError> {
        let mut newest = self.open_windows_saved.0.lock().await;
        if *newest >= revision {
            return Ok(true);
        }
        let conn = self.db_conn().await?;
        db::begin_write(&conn).await?;
        match save_body(&conn, windows).await {
            Ok(complete) => {
                conn.execute("COMMIT", ()).await.map_err(AppError::db)?;
                // One left out is worth sending again as it stands.
                *newest = if complete { revision } else { revision - 1 };
                Ok(complete)
            }
            Err(e) => {
                let _ = conn.execute("ROLLBACK", ()).await;
                Err(e)
            }
        }
    }
}

impl AppCore {
    /// The windows to reopen, frontmost first, leaving out those on archived
    /// spaces. Pure read.
    pub async fn open_windows(&self) -> Result<Vec<OpenWindow>, AppError> {
        let inner = self.inner.clone();
        self.runtime
            .spawn(async move { list(&inner.db_conn().await?).await })
            .await
            .map_err(join_err)?
    }

    /// Those of `space_ids` that are archived. Pure read.
    pub async fn archived_among(&self, space_ids: Vec<String>) -> Result<Vec<String>, AppError> {
        let inner = self.inner.clone();
        self.runtime
            .spawn(async move { archived(&inner.db_conn().await?, space_ids).await })
            .await
            .map_err(join_err)?
    }

    /// Replace the list of windows to reopen, frontmost first. `revision`
    /// starts at 1 and rises with every change to the list; one already saved,
    /// or older, changes nothing.
    /// Returns `false` when a window's space does not exist, or not yet: that
    /// window was left out.
    ///
    /// Emits nothing: the one process that shows windows is the one writing.
    pub async fn save_open_windows(
        &self,
        windows: Vec<OpenWindow>,
        revision: u64,
    ) -> Result<bool, AppError> {
        let inner = self.inner.clone();
        self.runtime
            .spawn(async move { inner.save_open_windows(&windows, revision).await })
            .await
            .map_err(join_err)?
    }
}
