//! OpenAPI documentation for the account API.

use utoipa::openapi::security::{HttpAuthScheme, HttpBuilder, SecurityScheme};
use utoipa::{Modify, OpenApi};

/// Paths and schemas are collected by `OpenApiRouter` from each handler's
/// `#[utoipa::path]`; only metadata and the security scheme are declared here.
#[derive(OpenApi)]
#[openapi(
    info(
        title = "Eidola Account API",
        description = "Accounts, purchases, balances and issuance authorizations",
        // The API is not versioned with releases: 0.0.0 is a placeholder. A
        // release version here would change this server's image with every
        // client release (scripts/check-server-crate-versions.py).
        version = "0.0.0",
        license(identifier = "UNLICENSED"),
    ),
    servers(
        (url = "http://localhost:8081", description = "Local"),
    ),
    tags(
        (name = "Public", description = "Unauthenticated endpoints available to anyone."),
        (name = "Linked", description = "Authenticated endpoints tied to a known account (HTTP Basic auth)."),
    ),
    modifiers(&BasicAuthAddon)
)]
pub struct ApiDoc;

/// Adds the HTTP Basic auth security scheme to the OpenAPI spec.
struct BasicAuthAddon;

impl Modify for BasicAuthAddon {
    fn modify(&self, openapi: &mut utoipa::openapi::OpenApi) {
        let components = openapi.components.get_or_insert_default();
        components.add_security_scheme(
            "basic",
            SecurityScheme::Http(
                HttpBuilder::new()
                    .scheme(HttpAuthScheme::Basic)
                    .description(Some(
                        "Account credentials. Username is the account UUID, \
                         password is the secret returned at account creation.",
                    ))
                    .build(),
            ),
        );
    }
}
