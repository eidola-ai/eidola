//! Errors contain classifications and fixed descriptions, never provider bodies.

#[derive(Debug)]
pub enum BillingError {
    Invalid(String),
    Conflict(String),
    NotFound(String),
    RequiresReview(String),
    Database(String),
    Network(String),
    Parse(String),
    ServiceUnavailable(String),
    ProviderRejected(String),
}

impl std::fmt::Display for BillingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, detail) = match self {
            Self::Invalid(s) => ("invalid billing request", s),
            Self::Conflict(s) => ("billing conflict", s),
            Self::NotFound(s) => ("billing record not found", s),
            Self::RequiresReview(s) => ("billing review required", s),
            Self::Database(s) => ("billing database", s),
            Self::Network(s) => ("billing network", s),
            Self::Parse(s) => ("billing response", s),
            Self::ServiceUnavailable(s) => ("billing unavailable", s),
            Self::ProviderRejected(s) => ("billing provider refused", s),
        };
        write!(f, "{kind}: {detail}")
    }
}

impl std::error::Error for BillingError {}

/// The database names no billing protocol (`billing_protocol` is empty).
pub(crate) const PROTOCOL_UNCONFIGURED: &str = "billing protocol is not configured";
/// The database's billing protocol is not the one this build speaks.
pub(crate) const PROTOCOL_INCOMPATIBLE: &str = "billing protocol is incompatible";

/// The database has not had a migration this build needs, or this role cannot
/// read which it has had.
pub(crate) const SCHEMA_BEHIND: &str = "the database lacks a schema migration this build needs";

impl BillingError {
    /// Whether this error is the database's schema being older than this build
    /// needs ([`crate::store::Store::check_schema`]).
    pub fn schema_behind(&self) -> bool {
        matches!(self, Self::ServiceUnavailable(message) if message == SCHEMA_BEHIND)
    }

    /// Why the database's billing protocol refused this process, when that is
    /// what this error is: `not_configured` or `incompatible`.
    pub fn protocol_refusal(&self) -> Option<&'static str> {
        match self {
            Self::ServiceUnavailable(message) if message == PROTOCOL_UNCONFIGURED => {
                Some("not_configured")
            }
            Self::ServiceUnavailable(message) if message == PROTOCOL_INCOMPATIBLE => {
                Some("incompatible")
            }
            _ => None,
        }
    }

    /// A fixed name for this error's kind, for a label or a log line.
    pub fn class(&self) -> &'static str {
        match self {
            Self::Invalid(_) => "invalid",
            Self::Conflict(_) => "conflict",
            Self::NotFound(_) => "not_found",
            Self::RequiresReview(_) => "requires_review",
            Self::Database(_) => "database_unavailable",
            Self::Network(_) => "provider_unavailable",
            Self::Parse(_) => "parse",
            Self::ServiceUnavailable(_) => "provider_unavailable",
            Self::ProviderRejected(_) => "provider_rejected",
        }
    }
}

impl From<tokio_postgres::Error> for BillingError {
    fn from(error: tokio_postgres::Error) -> Self {
        // PostgreSQL's diagnostic detail can contain account IDs and row values.
        Self::Database(
            error
                .code()
                .map_or("connection failure", |c| c.code())
                .into(),
        )
    }
}

impl From<deadpool_postgres::PoolError> for BillingError {
    fn from(_: deadpool_postgres::PoolError) -> Self {
        Self::Database("connection unavailable".into())
    }
}

pub fn parse_error_summary(error: &serde_json::Error) -> String {
    format!(
        "{:?} at line {} column {}",
        error.classify(),
        error.line(),
        error.column()
    )
}
