//! Local development only. Shares the production gateway's entire startup.
#[path = "../src/serve.rs"]
mod serve;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use eidola_server_gateway::engine_router::local;
    let env = eidola_common::env::Env::from_process()?;
    let cert_dir = env
        .var("DEV_ENGINE_CERT_DIR")
        .ok_or("DEV_ENGINE_CERT_DIR is required; run just services first")?;
    if env.var("ENGINE_TOKEN").is_none_or(|s| s.is_empty()) {
        return Err("ENGINE_TOKEN is required for the local gateway".into());
    }
    eprintln!("LOCAL DEVELOPMENT GATEWAY: mock attestation and writable CPU weights");
    serve::run(Some(serve::EngineSetup {
        models: local::models()?,
        clients: local::clients(std::path::Path::new(&cert_dir))?,
    }))
    .await
}
