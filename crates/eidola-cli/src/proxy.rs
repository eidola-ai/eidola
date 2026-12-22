//! Manage a resident profile's inference listener. Inference keys never
//! authorize these calls: they travel over the local control socket.
use crate::{Failure, Session};
use clap::Subcommand;
use eidola_app_core::proxy::{Control, MintedProxyKey, ProxyKeyInfo, ProxySettingsUpdate, Status};
use std::net::IpAddr;

#[derive(Subcommand)]
pub enum Command {
    Status,
    Start,
    Stop,
    /// Change the saved binding. Non-loopback addresses expose plaintext HTTP.
    Configure {
        #[arg(long, required_unless_present_any = ["port", "local_models"])]
        bind: Option<IpAddr>,
        #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
        port: Option<u16>,
        /// Whether requests can load downloaded models or only use loaded ones.
        #[arg(long, value_enum)]
        local_models: Option<LocalModels>,
    },
    /// Expose a backend's models.
    Expose {
        backend: String,
    },
    /// Withdraw a backend's models.
    Withdraw {
        backend: String,
    },
    Key {
        #[command(subcommand)]
        command: Key,
    },
}

#[derive(Clone, clap::ValueEnum)]
pub enum LocalModels {
    Loaded,
    Downloaded,
}

#[derive(Subcommand)]
pub enum Key {
    List,
    /// Print the new bearer key once on stdout. Store it privately.
    Create {
        label: String,
    },
    Revoke {
        id: String,
    },
    /// What a key's requests do with a member Eidola's request type does not
    /// name: `flexible` drops it, `strict` refuses the request, naming it.
    Fields {
        id: String,
        #[arg(value_enum)]
        mode: Fields,
    },
}

#[derive(Clone, clap::ValueEnum)]
pub enum Fields {
    Flexible,
    Strict,
}

pub async fn run(session: &Session, command: Command) -> Result<(), Failure> {
    let action = match command {
        Command::Key { command } => {
            match command {
                Key::List => {
                    let keys: Vec<ProxyKeyInfo> = session.proxy(Control::Keys).await?;
                    for key in keys {
                        println!(
                            "{}\t{}\t{}\t{}",
                            key.id,
                            if key.is_live() { "active" } else { "revoked" },
                            if key.strict_fields {
                                "strict"
                            } else {
                                "flexible"
                            },
                            key.label
                        );
                    }
                }
                Key::Create { label } => {
                    let minted: MintedProxyKey =
                        session.proxy(Control::CreateKey { label }).await?;
                    println!("{}", minted.key);
                }
                Key::Fields { id, mode } => {
                    let strict = matches!(mode, Fields::Strict);
                    let wrote: bool = session.proxy(Control::KeyFields { id, strict }).await?;
                    println!(
                        "{}",
                        if wrote {
                            if strict { "strict" } else { "flexible" }
                        } else {
                            "no active key matched"
                        }
                    );
                }
                Key::Revoke { id } => {
                    let revoked: bool = session.proxy(Control::RevokeKey { id }).await?;
                    println!(
                        "{}",
                        if revoked {
                            "revoked"
                        } else {
                            "no active key matched"
                        }
                    );
                }
            }
            return Ok(());
        }
        Command::Status => Control::Status,
        Command::Start | Command::Stop => Control::Configure {
            update: ProxySettingsUpdate {
                enabled: Some(matches!(command, Command::Start)),
                ..Default::default()
            },
        },
        Command::Configure {
            bind,
            port,
            local_models,
        } => Control::Configure {
            update: ProxySettingsUpdate {
                bind_address: bind.map(|ip| ip.to_string()),
                bind_port: port,
                local_exposure: local_models.map(|m| match m {
                    LocalModels::Loaded => eidola_app_core::proxy::LocalExposure::Loaded,
                    LocalModels::Downloaded => eidola_app_core::proxy::LocalExposure::Downloaded,
                }),
                enabled: None,
            },
        },
        Command::Expose { backend } => Control::Backend {
            id: backend,
            exposed: true,
        },
        Command::Withdraw { backend } => Control::Backend {
            id: backend,
            exposed: false,
        },
    };
    let state: Status = session.proxy(action).await?;
    let settings = state.settings;
    println!(
        "listening: {}",
        state
            .listening
            .map_or_else(|| "no".to_owned(), |a| a.to_string())
    );
    println!(
        "configured: {} {} port {}",
        if settings.enabled {
            "enabled"
        } else {
            "disabled"
        },
        settings.bind_address,
        settings.bind_port
    );
    println!("local models: {}", settings.local_exposure.as_str());
    println!("exposed backends: {}", settings.backends.join(", "));
    println!("active keys: {}", settings.live_key_count);
    if !settings.is_loopback() {
        eprintln!(
            "warning: the configured non-loopback address exposes plaintext HTTP, including bearer keys and prompts"
        );
    }
    if let Some(failure) = state.failure {
        eprintln!("listener error: {failure}");
    }
    for backend in &state.terms_required {
        println!(
            "terms: acceptance required at {backend} — callers get \
             `terms_acceptance_required` once its credits run out; run \
             `eidola account --backend {backend} accept-terms`"
        );
    }
    Ok(())
}
