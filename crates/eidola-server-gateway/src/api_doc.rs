//! OpenAPI documentation for the Eidola API.

use utoipa::OpenApi;

use crate::response::EidolaStreamMetadata;
use crate::types::{ChatCompletionChunk, ChunkChoice, ChunkDelta};

/// OpenAPI documentation for the Eidola API.
///
/// Paths and schemas are collected automatically by `OpenApiRouter` from
/// `#[utoipa::path]` annotations and their referenced `ToSchema` types.
/// Only streaming SSE types (not referenced from path annotations) and
/// metadata are declared here.
#[derive(OpenApi)]
#[openapi(
    info(
        title = "Eidola API",
        description = "Privacy-transparent AI proxy API with inline verification metadata",
        // The API is not versioned with releases: 0.0.0 is a placeholder. A
        // release version here would change this server's image with every
        // client release (scripts/check-server-crate-versions.py).
        version = "0.0.0",
        license(identifier = "UNLICENSED"),
    ),
    servers(
        (url = "http://localhost:8080", description = "Local"),
    ),
    tags(
        (name = "Public", description = "Unauthenticated endpoints available to anyone."),
        (name = "Linked", description = "Endpoints that carry an account's authorization: credential issuance, relayed from the account service (see GET /v1/accounts). Nothing in them identifies the account."),
        (name = "Unlinked", description = "Endpoints authenticated with anonymous credentials — usage cannot be linked back to an account."),
    ),
    components(schemas(
        // SSE streaming types — not referenced from #[utoipa::path] response
        // bodies so they must be registered explicitly.
        ChatCompletionChunk,
        ChunkChoice,
        ChunkDelta,
        EidolaStreamMetadata,
    )),
)]
pub struct ApiDoc;
