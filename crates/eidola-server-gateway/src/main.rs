//! Production gateway. Development wiring lives in the local_gateway example.
mod serve;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    serve::run(None).await
}
