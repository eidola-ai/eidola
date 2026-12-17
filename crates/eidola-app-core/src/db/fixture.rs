//! A profile as v0.1.0 wrote it, for the migration tests here and in
//! `eidola-mobile`.

use std::path::Path;

use turso::{Builder, Connection};

/// `schema/migrations/0000_v0.1.0.sql`: `schema.sql` exactly as v0.1.0
/// released it.
pub(super) const ANCHOR: &str = include_str!("../../schema/migrations/0000_v0.1.0.sql");

/// A profile at the anchor's schema, with rows in every table.
const ROWS: &str = include_str!("../../schema/fixtures/0000_v0.1.0.sql");

/// Make the anchor's schema, stamped as v0.1.0 stamped it.
pub(super) async fn make_anchor(conn: &Connection) {
    conn.execute_batch(ANCHOR).await.unwrap();
    super::set_user_version(conn, super::ANCHOR_VERSION)
        .await
        .unwrap();
}

/// The anchor with a row in every table, its foreign keys enforced.
pub(super) async fn make_v0_1_0_profile(conn: &Connection) {
    make_anchor(conn).await;
    conn.execute("PRAGMA foreign_keys = ON", ()).await.unwrap();
    conn.execute_batch(ROWS).await.unwrap();
}

/// Write a v0.1.0 profile's database to `data_dir`.
pub async fn write_v0_1_0_profile(data_dir: &Path) {
    let path = data_dir.join("eidola.db");
    let db = Builder::new_local(path.to_str().unwrap())
        .build()
        .await
        .unwrap();
    make_v0_1_0_profile(&db.connect().unwrap()).await;
}
