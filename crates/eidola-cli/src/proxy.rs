//! Manage a resident profile's inference listener. Inference keys never
//! authorize these calls: they travel over the local control socket.
use crate::{Failure, Session};
use clap::Subcommand;
use eidola_app_core::ipc::verb;
use eidola_app_core::proxy::ProxySettingsUpdate;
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
    /// What a key's requests do with what the proxy cannot carry, such as an
    /// unknown field or a hosted tool: `flexible` leaves it out, `strict`
    /// refuses the request, naming it.
    Fields {
        id: String,
        #[arg(value_enum)]
        mode: Fields,
    },
    /// Which of a key's requests reuse the work done on their earlier turns:
    /// `auto` every one, `named` only those that name a cache, with a
    /// `prompt_cache_key` or the session header Claude Code sends.
    Cache {
        id: String,
        #[arg(value_enum)]
        mode: Cache,
    },
}

#[derive(Clone, clap::ValueEnum)]
pub enum Fields {
    Flexible,
    Strict,
}

#[derive(Clone, clap::ValueEnum)]
pub enum Cache {
    Auto,
    Named,
}

fn cache_mode(auto: bool) -> &'static str {
    if auto { "auto" } else { "named" }
}

pub async fn run(session: &Session, command: Command) -> Result<(), Failure> {
    let state = match command {
        Command::Key { command } => {
            match command {
                Key::List => {
                    for key in session.call(verb::ProxyKeys {}).await? {
                        println!(
                            "{}\t{}\t{}\t{}\t{}",
                            key.id,
                            if key.is_live() { "active" } else { "revoked" },
                            if key.strict_fields {
                                "strict"
                            } else {
                                "flexible"
                            },
                            cache_mode(key.auto_prompt_cache),
                            key.label
                        );
                    }
                }
                Key::Create { label } => {
                    let minted = session.call(verb::ProxyCreateKey { label }).await?;
                    println!("{}", minted.key);
                }
                Key::Fields { id, mode } => {
                    let strict = matches!(mode, Fields::Strict);
                    let wrote = session.call(verb::ProxySetKeyFields { id, strict }).await?;
                    println!(
                        "{}",
                        if wrote {
                            if strict { "strict" } else { "flexible" }
                        } else {
                            "no active key matched"
                        }
                    );
                }
                Key::Cache { id, mode } => {
                    let auto = matches!(mode, Cache::Auto);
                    let wrote = session.call(verb::ProxySetKeyCache { id, auto }).await?;
                    println!(
                        "{}",
                        if wrote {
                            cache_mode(auto)
                        } else {
                            "no active key matched"
                        }
                    );
                }
                Key::Revoke { id } => {
                    let revoked = session.call(verb::ProxyRevokeKey { id }).await?;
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
        Command::Status => session.call(verb::ProxyStatus {}).await?,
        Command::Start | Command::Stop => {
            let update = ProxySettingsUpdate {
                enabled: Some(matches!(command, Command::Start)),
                ..Default::default()
            };
            session.call(verb::ProxyConfigure { update }).await?
        }
        Command::Configure {
            bind,
            port,
            local_models,
        } => {
            let update = ProxySettingsUpdate {
                bind_address: bind.map(|ip| ip.to_string()),
                bind_port: port,
                local_exposure: local_models.map(|m| match m {
                    LocalModels::Loaded => eidola_app_core::proxy::LocalExposure::Loaded,
                    LocalModels::Downloaded => eidola_app_core::proxy::LocalExposure::Downloaded,
                }),
                enabled: None,
            };
            session.call(verb::ProxyConfigure { update }).await?
        }
        Command::Expose { backend: id } => {
            let exposed = true;
            session
                .call(verb::ProxyExposeBackend { id, exposed })
                .await?
        }
        Command::Withdraw { backend: id } => {
            let exposed = false;
            session
                .call(verb::ProxyExposeBackend { id, exposed })
                .await?
        }
    };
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
