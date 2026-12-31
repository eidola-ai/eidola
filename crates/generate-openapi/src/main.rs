//! Write the OpenAPI specification of every server that publishes one to
//! `<dir>/<server crate>/openapi.json`. Given `crates`, that regenerates the
//! committed files (`just update-openapi`).

use std::path::PathBuf;

fn main() {
    let Some(dir) = std::env::args_os().nth(1).map(PathBuf::from) else {
        eprintln!("usage: generate-openapi <dir>");
        std::process::exit(2);
    };
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());

    // Build each full router so OpenApiRouter collects paths from handler annotations.
    let gateway = eidola_server_gateway::build_router().split_for_parts().1;
    let accounts = eidola_server_accounts::build_router().split_for_parts().1;
    for (server, spec) in [
        ("eidola-server-gateway", gateway),
        ("eidola-server-accounts", accounts),
    ] {
        let json = spec
            .to_pretty_json()
            .expect("Failed to serialize OpenAPI spec");
        let dir = dir.join(server);
        let path = dir.join("openapi.json");
        std::fs::create_dir_all(&dir)
            .and_then(|()| std::fs::write(&path, json + "\n"))
            .unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    }
}
