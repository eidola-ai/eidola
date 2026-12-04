//! Generate the OpenAPI specifications Eidola's servers publish.
//!
//! With no argument, prints the gateway's (`crates/eidola-server-gateway/openapi.json`);
//! with `billing`, the billing server's (`crates/eidola-server-billing/openapi.json`).
//! Used by the build system to check and regenerate the committed files.

fn main() {
    let _ = rustls::crypto::CryptoProvider::install_default(rustls_rustcrypto::provider());

    // Build each full router so OpenApiRouter collects paths from handler annotations.
    let spec = match std::env::args().nth(1).as_deref() {
        None | Some("gateway") => eidola_server_gateway::build_router().split_for_parts().1,
        Some("billing") => eidola_server_billing::build_router().split_for_parts().1,
        Some(other) => {
            eprintln!("usage: generate-openapi [gateway|billing] (got {other:?})");
            std::process::exit(2);
        }
    };
    let json = spec
        .to_pretty_json()
        .expect("Failed to serialize OpenAPI spec");
    println!("{}", json);
}
