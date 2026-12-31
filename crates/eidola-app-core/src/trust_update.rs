//! One change to what a client believes about an Eidola backend: its URL, the
//! enclaves and certificates it accepts there, and the domain separator its
//! issuer keys are checked under.

use serde::{Deserialize, Serialize};

use crate::backends::{BackendUpdate, EidolaRole};
use crate::error::AppError;
use crate::{AppCore, HardwareCa, Inner, config, join_err};

/// What to do with a value that overrides a built-in one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Override {
    Set(String),
    /// Back to the built-in value.
    Clear,
}

/// The change [`AppCore::configure_trust`] makes. `None` (or `false`) leaves a
/// value as it is. **Serialized by the local control protocol**
/// (`crate::ipc`): a field rename here is a wire change.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrustUpdate {
    #[serde(default)]
    pub base_url: Option<Override>,
    /// The ARK (root CA) certificate, as PEM.
    #[serde(default)]
    pub hardware_root_ca: Option<Override>,
    /// The ASK (intermediate CA) certificate, as PEM.
    #[serde(default)]
    pub hardware_intermediate_ca: Option<Override>,
    /// Add the launch identity a trust spec names
    /// ([`config::parse_trust_measurement`]).
    #[serde(default)]
    pub trust_measurement: Option<String>,
    /// Drop every trusted-measurement override, before any pin is added.
    #[serde(default)]
    pub clear_trusted_measurements: bool,
    /// Add a whole pin, as JSON ([`config::parse_engine_pin`]). A direct
    /// engine's only.
    #[serde(default)]
    pub trust_pin: Option<String>,
    /// Remove a launch identity by its key ([`config::parse_untrust_key`]).
    #[serde(default)]
    pub untrust_measurement: Option<String>,
    /// A gateway's only.
    #[serde(default)]
    pub domain_separator: Option<Override>,
}

/// What a [`TrustUpdate`] found: `None` where it asked for no such change.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustUpdated {
    /// Whether the measurement was new.
    pub measurement_added: Option<bool>,
    /// Whether the pin was new.
    pub pin_added: Option<bool>,
    /// Whether there was such a measurement to remove.
    pub measurement_removed: Option<bool>,
}

impl AppCore {
    /// Apply `update` to Eidola backend `backend`. **Every input is checked
    /// before the first write**, so a refused one leaves the backend as it
    /// was rather than half redirected; and the writes run to the end even if
    /// the caller goes away. Emits [`crate::changes::Change::Backends`], and
    /// [`crate::changes::Change::Config`] for a domain separator.
    pub async fn configure_trust(
        &self,
        backend: &str,
        update: TrustUpdate,
    ) -> Result<TrustUpdated, AppError> {
        let inner = self.inner.clone();
        let backend = backend.to_string();
        self.runtime
            .spawn(async move { inner.configure_trust(&backend, update).await })
            .await
            .map_err(join_err)?
    }
}

/// A certificate to set must be one: a blank value would clear the override.
fn check_certificate(value: &Option<Override>, which: HardwareCa) -> Result<(), AppError> {
    let Some(Override::Set(pem)) = value else {
        return Ok(());
    };
    if pem.trim().is_empty() {
        return Err(AppError::Config {
            message: format!("{} is empty", which.field_name()),
        });
    }
    config::validate_cert_pem(pem, which.field_name())
}

fn column(value: Override) -> Option<String> {
    match value {
        Override::Set(value) => Some(value),
        Override::Clear => None,
    }
}

impl Inner {
    async fn configure_trust(
        &self,
        backend: &str,
        update: TrustUpdate,
    ) -> Result<TrustUpdated, AppError> {
        check_certificate(&update.hardware_root_ca, HardwareCa::Root)?;
        check_certificate(&update.hardware_intermediate_ca, HardwareCa::Intermediate)?;
        let measurement = update
            .trust_measurement
            .as_deref()
            .map(config::parse_trust_measurement)
            .transpose()?;
        let pin = update
            .trust_pin
            .as_deref()
            .map(config::parse_engine_pin)
            .transpose()?;
        let untrusted = update
            .untrust_measurement
            .as_deref()
            .map(config::parse_untrust_key)
            .transpose()?;
        if let Some(Override::Set(separator)) = &update.domain_separator {
            config::parse_domain_separator(separator)?;
        }

        // The backend must be a live Eidola one: another kind would take some
        // of these writes and refuse the rest.
        let engine = self.eidola_backend_resolved(backend).await?.role == EidolaRole::Engine;
        let refused = |what: &str| {
            Err(AppError::Config {
                message: format!("{what} (backend `{backend}`)"),
            })
        };
        if engine && update.domain_separator.is_some() {
            return refused("a direct engine has no account, so no domain separator");
        }
        if engine && update.base_url == Some(Override::Clear) {
            return refused(
                "a direct engine's base URL is its own; there is no pin to clear it to",
            );
        }
        if !engine && pin.is_some() {
            return refused("a whole pin is for a direct engine; a gateway trusts trust specs");
        }

        let mut updated = TrustUpdated::default();
        // First: the URL is checked by the write itself.
        if let Some(url) = update.base_url {
            let update = BackendUpdate {
                base_url: Some(column(url)),
                ..Default::default()
            };
            self.update_backend(backend, update).await?;
        }
        for (value, which) in [
            (update.hardware_root_ca, HardwareCa::Root),
            (update.hardware_intermediate_ca, HardwareCa::Intermediate),
        ] {
            if let Some(value) = value {
                self.set_hardware_ca(backend, which, column(value)).await?;
            }
        }
        if update.clear_trusted_measurements {
            let update = BackendUpdate {
                trusted_measurements: Some(None),
                ..Default::default()
            };
            self.update_backend(backend, update).await?;
        }
        if let Some(measurement) = measurement {
            updated.measurement_added = Some(self.trust_measurement(backend, measurement).await?);
        }
        if let Some(pin) = pin {
            updated.pin_added = Some(self.trust_measurement(backend, pin).await?);
        }
        if let Some(key) = untrusted {
            updated.measurement_removed = Some(self.untrust_measurement(backend, key).await?);
        }
        if let Some(separator) = update.domain_separator {
            self.set_domain_separator(backend, column(separator))
                .await?;
        }
        Ok(updated)
    }
}
