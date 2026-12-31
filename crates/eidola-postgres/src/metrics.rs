//! The connection pool's instruments, recorded through the global meter
//! provider. Labels come from fixed sets.

use std::sync::LazyLock;
use std::time::Duration;

use opentelemetry::KeyValue;
use opentelemetry::metrics::Histogram;

fn meter() -> opentelemetry::metrics::Meter {
    opentelemetry::global::meter("eidola-postgres")
}

/// Buckets for a database pool checkout, in seconds: a pooled connection's
/// recycling check is a round trip, a new one a TCP and TLS handshake; the
/// upper end is time spent waiting for a free slot.
const CHECKOUT_BUCKETS: &[f64] = &[
    0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
];

/// How long checking a connection out of the database pool took, by
/// `outcome` (`ok`, `error`, or `canceled` when the caller stopped waiting):
/// the wait for a free slot plus the connection's recycling check or
/// handshake ([`crate::checkout`]).
static DB_POOL_CHECKOUT_DURATION: LazyLock<Histogram<f64>> = LazyLock::new(|| {
    meter()
        .f64_histogram("db.pool.checkout.duration")
        .with_description("Time to check a connection out of the database pool")
        .with_unit("s")
        .with_boundaries(CHECKOUT_BUCKETS.to_vec())
        .build()
});

pub(crate) fn pool_checkout(elapsed: Duration, outcome: &'static str) {
    DB_POOL_CHECKOUT_DURATION.record(elapsed.as_secs_f64(), &[KeyValue::new("outcome", outcome)]);
}

/// Register the observable gauges read from `pool` at each export:
/// `db.pool.connections{state=in_use|idle}`,
/// `db.pool.waiting` (checkouts waiting for a connection) and
/// `db.pool.max_size`. Connections detached from the pool to hold a session
/// lock are not counted.
pub fn register_pool(pool: deadpool_postgres::Pool) {
    let max_size = pool.clone();
    meter()
        .u64_observable_gauge("db.pool.max_size")
        .with_description("Most connections the database pool may hold")
        .with_callback(move |gauge| gauge.observe(max_size.status().max_size as u64, &[]))
        .build();
    let connections = pool.clone();
    meter()
        .u64_observable_gauge("db.pool.connections")
        .with_description("Database pool connections, by state")
        .with_callback(move |gauge| {
            let status = connections.status();
            let idle = status.available as u64;
            let in_use = status.size.saturating_sub(status.available) as u64;
            gauge.observe(in_use, &[KeyValue::new("state", "in_use")]);
            gauge.observe(idle, &[KeyValue::new("state", "idle")]);
        })
        .build();
    meter()
        .u64_observable_gauge("db.pool.waiting")
        .with_description("Checkouts waiting for a database pool connection")
        .with_callback(move |gauge| gauge.observe(pool.status().waiting as u64, &[]))
        .build();
}
