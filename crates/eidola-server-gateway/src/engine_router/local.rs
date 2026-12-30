//! Wiring for the local_gateway example only. No production runtime switch.
//! The real catalog weights remain mandatory; only this one model's launch
//! identity, roots and storage policy describe the development machine.
use super::{
    AttestationRoots, ClientFactory, EngineModel, ModelDeployment, attesting_client_factory,
};
use rustls::pki_types::{CertificateDer, pem::PemObject};
use std::path::Path;
use tinfoil_verifier::measurement::SevSnpPin;

pub const MEASUREMENT: &str = "313131313131313131313131313131313131313131313131313131313131313131313131313131313131313131313131";
pub const DEPLOYMENT: &str = "4242424242424242424242424242424242424242424242424242424242424242";

pub fn models() -> Result<Vec<EngineModel>, String> {
    let mut models = EngineModel::compiled()?;
    models.retain(|m| m.pinned.weights().repo == "Qwen/Qwen3.5-2B");
    if models.len() != 1 {
        return Err("local development requires exactly one compiled Qwen3.5-2B model".into());
    }
    let model = &mut models[0];
    model.development = true;
    model.deployments = vec![ModelDeployment {
        config_sha256: DEPLOYMENT.into(),
        label: "local-cpu".into(),
        pin: tinfoil_verifier::AllowedMeasurement::sev_snp(SevSnpPin {
            measurement: MEASUREMENT.into(),
            host_data: DEPLOYMENT.into(),
            guest_policy: "0x30133".into(),
        })
        .with_expected_gpus(0),
    }];
    Ok(models)
}

pub fn clients(dir: &Path) -> Result<ClientFactory, Box<dyn std::error::Error + Send + Sync>> {
    let cert = |name| CertificateDer::from_pem_file(dir.join(name));
    let mut tls_roots = rustls::RootCertStore::empty();
    tls_roots.add(cert("tls-ca.pem")?)?;
    Ok(attesting_client_factory(AttestationRoots {
        tls_roots,
        trusted_ark_der: Some(cert("ark.pem")?.to_vec()),
        trusted_ask_der: Some(cert("ask.pem")?.to_vec()),
    }))
}
