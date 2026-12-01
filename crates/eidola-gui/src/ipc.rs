//! A desktop without a working listener can still serve its windows.
use std::sync::Arc;

use eidola_app_core::AppCore;
pub use eidola_app_core::ipc::listener::{Admission, ControlSocket, Refusal, admit};

pub fn bind(stores: &crate::stores::Stores) -> Option<ControlSocket> {
    serve(&stores.app_core()?)
}

pub fn serve(core: &Arc<AppCore>) -> Option<ControlSocket> {
    eidola_app_core::ipc::listener::serve(core)
        .inspect_err(|e| eprintln!("eidola-gui: not accepting local connections: {e}"))
        .ok()
}
