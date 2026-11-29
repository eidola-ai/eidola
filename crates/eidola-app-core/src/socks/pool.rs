//! Writing the SOCKS pool: proxies entered by hand, a provider's list, and
//! what every write does to the keys and clients made through the pool.

use super::{
    SocksCredentials, SocksEndpoint, SocksPoolInfo, SocksPreset, SocksProvider, SocksProxyInfo,
    provider,
};
use crate::backends::{self, BackendTransport, EIDOLA_BACKEND_ID};
use crate::changes::Change;
use crate::db;
use crate::error::AppError;
use crate::now_ms;

/// One write to the pool.
pub(crate) enum PoolWrite {
    /// Add a proxy entered by hand, or replace the one at its address.
    Put {
        endpoint: SocksEndpoint,
        credentials: Option<SocksCredentials>,
    },
    /// Remove the proxy at this address.
    Remove(SocksEndpoint),
    /// Fill the pool from a provider's list (these proxies, just fetched),
    /// in place of what the previous preset's list put there.
    Preset {
        preset: SocksPreset,
        proxies: Vec<SocksEndpoint>,
    },
    /// Fill the pool from the list fetched again for `preset`, the preset
    /// that stood when the fetch began — **only while it still stands**: a
    /// preset set or cleared during the fetch is the newer word, and the
    /// refresh is discarded rather than write the old one back.
    Refresh {
        preset: SocksPreset,
        proxies: Vec<SocksEndpoint>,
    },
    /// Remove the preset and every proxy its list put in the pool.
    ClearPreset,
}

impl crate::Inner {
    /// The pool as surfaced: every proxy (no password), and the preset.
    pub(crate) async fn socks_pool_info(&self) -> Result<SocksPoolInfo, AppError> {
        let conn = self.db_conn().await?;
        let pool = backends::socks_pool(&conn).await?;
        let proxies = db::list_socks_proxies(&conn)
            .await?
            .into_iter()
            .map(|row| SocksProxyInfo {
                endpoint: SocksEndpoint {
                    host: row.host,
                    port: u16::try_from(row.port).unwrap_or_default(),
                },
                username: row.username,
                provider: row.provider.as_deref().and_then(SocksProvider::parse),
            })
            .collect();
        Ok(SocksPoolInfo {
            proxies,
            preset: pool.preset,
            refreshed_at: pool.refreshed_at,
        })
    }

    /// Fetch `preset`'s list and fill the pool from it.
    pub(crate) async fn set_socks_preset(&self, preset: SocksPreset) -> Result<(), AppError> {
        self.check_transport_supported(&BackendTransport::Socks5h)?;
        let preset = preset.normalized()?;
        let proxies = self.fetch_provider_list(&preset).await?;
        self.write_socks_pool(PoolWrite::Preset { preset, proxies })
            .await
    }

    /// Fetch the preset's list again and replace its proxies with it,
    /// unless the preset changed while the list was fetched
    /// ([`PoolWrite::Refresh`]).
    pub(crate) async fn refresh_socks_preset(&self) -> Result<(), AppError> {
        self.check_transport_supported(&BackendTransport::Socks5h)?;
        let conn = self.db_conn().await?;
        let preset =
            backends::socks_pool(&conn)
                .await?
                .preset
                .ok_or_else(|| AppError::NotConfigured {
                    message: "no provider's list fills the SOCKS pool".into(),
                })?;
        drop(conn);
        let proxies = self.fetch_provider_list(&preset).await?;
        self.write_socks_pool(PoolWrite::Refresh { preset, proxies })
            .await
    }

    /// Fetch the preset's list in the background when it is due
    /// ([`super::SocksPool::preset_is_stale`]), at most one fetch at a time
    /// and none within [`provider::REFRESH_RETRY`] of the last.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn refresh_socks_preset_if_stale(&self, pool: &super::SocksPool) {
        if !pool.preset_is_stale(now_ms()) || !crate::rt::in_runtime() {
            return;
        }
        let Some(inner) = self.self_ref.upgrade() else {
            return;
        };
        if !self.socks.begin_refresh() {
            return;
        }
        crate::rt::spawn(crate::changes::with_origin(
            crate::changes::ChangeOrigin::Unattended,
            async move {
                if let Err(e) = inner.refresh_socks_preset().await {
                    eprintln!("warning: could not refresh the SOCKS pool's server list: {e}");
                }
                inner.socks.end_refresh();
            },
        ));
    }

    /// The proxies `preset`'s list names, fetched by the plain client over
    /// the web's PKI.
    async fn fetch_provider_list(
        &self,
        preset: &SocksPreset,
    ) -> Result<Vec<SocksEndpoint>, AppError> {
        #[cfg(feature = "test-support")]
        let url = self
            .socks_list_url
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| provider::list_url(preset.provider).to_string());
        #[cfg(not(feature = "test-support"))]
        let url = provider::list_url(preset.provider).to_string();
        let client = crate::local_models::plain_http_client(&self.transport)?;
        let response = client
            .get(url)
            .timeout(std::time::Duration::from_secs(30))
            .send()
            .await
            .map_err(AppError::from_request)?;
        let status = response.status();
        if !status.is_success() {
            return Err(AppError::Server {
                status: status.as_u16(),
                message: format!("{}'s server list could not be fetched", preset.provider),
            });
        }
        let body = crate::peer_read::read_bounded(response, provider::MAX_LIST_BYTES).await?;
        if body.over_ceiling {
            return Err(AppError::Network {
                message: format!("{}'s server list was implausibly large", preset.provider),
            });
        }
        provider::parse(preset.provider, &body.bytes, &preset.countries)
    }

    /// **Every write to the pool**, as a change of the transport is: in one
    /// transaction with the write, every prefix-cache key outside the trust
    /// domain its Eidola backend resolves to after it is forgotten (the
    /// pool's digest is part of a `socks5h` domain); after commit, if the
    /// pool's membership or credentials moved, every pooled client of an
    /// Eidola backend reached through the pool is retired and every external
    /// backend's dialer through the pool dropped,
    /// and [`Change::Backends`] is emitted. A write that changes nothing
    /// (a list fetched again with the same servers) keeps every key and
    /// client, and only notes the fetch. A refresh whose preset no longer
    /// stands writes nothing and emits nothing.
    pub(crate) async fn write_socks_pool(&self, write: PoolWrite) -> Result<(), AppError> {
        self.check_transport_supported(&BackendTransport::Socks5h)?;
        if let PoolWrite::Put {
            endpoint,
            credentials,
        } = &write
        {
            endpoint.check()?;
            provider::check_not_connected_server(endpoint)?;
            if let Some(credentials) = credentials {
                credentials.check()?;
            }
        }
        // The Eidola row's gate: its trust domain is a function of the pool
        // as much as of the row.
        let _config = self.lock_backend_config(EIDOLA_BACKEND_ID).await;
        let conn = self.db_conn().await?;
        db::begin_write(&conn).await?;
        let written = async {
            let before = backends::socks_pool(&conn).await?;
            let domains_before = backends::eidola_domains(&conn).await?;
            // Read in the write's own transaction, so no preset can land
            // between the check and the write.
            if let PoolWrite::Refresh { preset, .. } = &write
                && before.preset.as_ref() != Some(preset)
            {
                return Ok(None);
            }
            let now = now_ms();
            match write {
                PoolWrite::Put {
                    endpoint,
                    credentials,
                } => {
                    let (username, password) = match credentials {
                        Some(c) => (Some(c.username), Some(c.password)),
                        None => (None, None),
                    };
                    db::put_socks_proxy(
                        &conn,
                        &db::SocksProxyRow {
                            host: endpoint.host,
                            port: i64::from(endpoint.port),
                            username,
                            password,
                            provider: None,
                        },
                        now,
                    )
                    .await?;
                }
                PoolWrite::Remove(endpoint) => {
                    if !db::remove_socks_proxy(&conn, &endpoint.host, i64::from(endpoint.port))
                        .await?
                    {
                        return Err(AppError::NotConfigured {
                            message: format!("{endpoint} is not in the SOCKS pool"),
                        });
                    }
                }
                PoolWrite::Preset { preset, proxies } | PoolWrite::Refresh { preset, proxies } => {
                    if let Some(old) = &before.preset {
                        db::remove_provider_socks_proxies(&conn, old.provider.as_str()).await?;
                    }
                    db::remove_provider_socks_proxies(&conn, preset.provider.as_str()).await?;
                    // A proxy entered by hand stays one, credentials and all.
                    let by_hand: std::collections::HashSet<(String, i64)> =
                        db::list_socks_proxies(&conn)
                            .await?
                            .into_iter()
                            .map(|row| (row.host, row.port))
                            .collect();
                    for endpoint in proxies {
                        let port = i64::from(endpoint.port);
                        if by_hand.contains(&(endpoint.host.clone(), port)) {
                            continue;
                        }
                        db::put_socks_proxy(
                            &conn,
                            &db::SocksProxyRow {
                                host: endpoint.host,
                                port,
                                username: None,
                                password: None,
                                provider: Some(preset.provider.as_str().to_string()),
                            },
                            now,
                        )
                        .await?;
                    }
                    let countries = serde_json::to_string(&preset.countries).map_err(|e| {
                        AppError::Internal {
                            message: format!("serializing countries: {e}"),
                        }
                    })?;
                    db::set_socks_preset(
                        &conn,
                        &db::SocksPresetRow {
                            provider: Some(preset.provider.as_str().to_string()),
                            countries: Some(countries),
                            refreshed_at: Some(now),
                        },
                        now,
                    )
                    .await?;
                }
                PoolWrite::ClearPreset => {
                    if let Some(old) = &before.preset {
                        db::remove_provider_socks_proxies(&conn, old.provider.as_str()).await?;
                    }
                    db::set_socks_preset(&conn, &db::SocksPresetRow::default(), now).await?;
                }
            }
            let after = backends::network(&conn).await?;
            let moved = after.socks.digest() != before.digest();
            let (forgotten, retired) = if moved {
                backends::forget_keys_outside_current_domains(&conn, &domains_before).await?
            } else {
                (0, Vec::new())
            };
            Ok(Some((moved, forgotten, retired)))
        }
        .await;
        let (moved, forgotten, retired) = match written {
            Ok(Some(done)) => {
                conn.execute("COMMIT", ()).await.map_err(AppError::db)?;
                done
            }
            Ok(None) => {
                conn.execute("ROLLBACK", ()).await.map_err(AppError::db)?;
                return Ok(());
            }
            Err(e) => {
                let _ = conn.execute("ROLLBACK", ()).await;
                return Err(e);
            }
        };
        for backend in &retired {
            self.client_pool.retire_backend(backend);
        }
        if moved {
            self.forget_socks_external_dialers();
        }
        if forgotten > 0 {
            db::truncate_log_after_forgetting_keys(&conn).await;
        }
        self.bus.emit(Change::Backends);
        Ok(())
    }
}
