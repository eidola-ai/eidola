//! What the Muse executor's tests share: devices over the kernels' bodies compiled for the
//! host, the executor beside the CPU reference one ([`pair`]), what they are driven through
//! ([`scenarios`]), and reproducibility between calls ([`invariance`]).
#![allow(dead_code)]

#[path = "../support/device.rs"]
pub mod device;
#[path = "../support/host_bodies.rs"]
mod host_bodies;
pub mod invariance;
#[path = "../support/memlock.rs"]
mod memlock;
pub mod pair;
pub mod scenarios;

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

pub use memlock::memlock_guard;

use eidola_engine_cuda::muse::abi::{PathParams, PathSeq};
use eidola_engine_cuda::muse::executor::{CudaGraphs, DecodePath};
use eidola_engine_cuda::qwen::host::{HostDevice, HostLaunch};

/// The compiled bodies, or `None` (after saying why) without a C++ compiler.
pub fn library() -> Option<Arc<libloading::Library>> {
    host_bodies::library(&["qwen_launch_host.cc", "muse_launch_host.cc"], &[])
}

/// Launches by family.
pub type Counts = Arc<Mutex<HashMap<&'static str, u64>>>;

fn launch(lib: Arc<libloading::Library>, counts: Counts) -> Box<HostLaunch> {
    type Body = unsafe extern "C" fn(*const c_void, u32, u32);
    Box::new(move |family, params, gx, gy| {
        *counts.lock().expect("counts").entry(family).or_default() += 1;
        let name = match family.strip_prefix("muse_") {
            Some(own) => format!("muse_host_{own}"),
            None => format!("qwen_host_{family}"),
        };
        // SAFETY: every such symbol has this signature, and takes the family's parameter
        // struct, which the device built for it.
        unsafe {
            let f: libloading::Symbol<Body> = lib.get(name.as_bytes()).expect(&name);
            f(params, gx, gy);
        }
        if family == "muse_path" {
            // SAFETY: the launch's parameters, whose drafts it has just written.
            unsafe { after_path(&*params.cast::<PathParams>()) };
        }
    })
}

/// What a drafting step of a test may put in place of the drafter's drafts, a lane at a
/// time.
pub type Replace = Box<dyn Fn(&PathSeq, &mut [u32])>;

thread_local! {
    static REPLACE: RefCell<Option<Replace>> = const { RefCell::new(None) };
}

/// Runs `f` with `replace` changing what every host device on this thread drafts.
pub fn replacing<R>(replace: Replace, f: impl FnOnce() -> R) -> R {
    REPLACE.set(Some(replace));
    let r = f();
    REPLACE.set(None);
    r
}

/// # Safety
///
/// `p` is a launch's parameters over host memory, and nothing else uses its drafts.
unsafe fn after_path(p: &PathParams) {
    let (lanes, k) = (p.sequences as usize, p.block as usize);
    // SAFETY: the caller's.
    let (seqs, drafts) = unsafe {
        (
            std::slice::from_raw_parts(p.seqs as *const PathSeq, lanes),
            std::slice::from_raw_parts_mut(p.drafts as *mut u32, lanes * k),
        )
    };
    REPLACE.with_borrow(|f| {
        if let Some(f) = f {
            (seqs.iter().zip(drafts.chunks_exact_mut(k))).for_each(|(s, d)| f(s, d));
        }
    });
}

/// A device in the exact profile.
pub fn exact(lib: &Arc<libloading::Library>) -> HostDevice {
    counting(lib, Counts::default())
}

/// [`exact`], counting its launches into `counts`.
pub fn counting(lib: &Arc<libloading::Library>, counts: Counts) -> HostDevice {
    HostDevice::new(launch(lib.clone(), counts))
}

/// A device that plans as the fast profile does and computes the exact one's values.
pub fn planning_fast(lib: &Arc<libloading::Library>) -> HostDevice {
    HostDevice::planning_fast(launch(lib.clone(), Counts::default()))
}

/// How the harnesses' executors run decode steps.
#[derive(Clone, Copy, Debug)]
pub struct Path {
    pub graphs: CudaGraphs,
    pub decode: DecodePath,
    /// Keys the sliding layers' windows are split at.
    pub window_split: Option<u32>,
    /// The fewest decoding rows with an attention launch of their own beside a prefill.
    pub decode_launch: Option<u32>,
}

impl Path {
    /// This path with the sliding layers' windows split at every 64 keys.
    pub fn split(self) -> Path {
        Path {
            window_split: Some(64),
            ..self
        }
    }

    /// This path with the decoding rows' attention always apart from a prefill's.
    pub fn apart(self) -> Path {
        Path {
            decode_launch: Some(1),
            ..self
        }
    }
}

pub const EAGER: Path = Path {
    graphs: CudaGraphs::Off,
    decode: DecodePath::Eager,
    window_split: None,
    decode_launch: None,
};
pub const DIRECT: Path = Path {
    graphs: CudaGraphs::Off,
    decode: DecodePath::Direct,
    window_split: None,
    decode_launch: None,
};
pub const REPLAY: Path = Path {
    graphs: CudaGraphs::On,
    decode: DecodePath::Replay,
    window_split: None,
    decode_launch: None,
};
