//! What the Muse kernels' host and GPU tests share: a device seen as buffers and launches
//! ([`Rig`]), the host one over the kernels' own bodies, and the cases
//! ([`cases`]), each against the model crate bit for bit.

// Counts here are small constants.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#![allow(dead_code)]

#[path = "../support/host_bodies.rs"]
mod host_bodies;

pub mod cases;

use std::cell::RefCell;
use std::sync::Arc;

use eidola_engine_cuda::muse::kernels::Launch;
use eidola_engine_cuda::qwen::abi::{GateParams, NormParams};

/// A device: buffers that live as long as it does, and launches that have finished when
/// they return.
pub trait Rig {
    /// A 256-byte-aligned buffer holding `bytes`.
    fn put(&self, bytes: &[u8]) -> u64;
    /// The first `len` bytes of a buffer `put` returned.
    fn get(&self, at: u64, len: usize) -> Vec<u8>;
    fn run(&self, l: &Launch);
    /// Qwen's norm kernel, which Muse's forward shares, and its gate, another form of ours.
    fn norm(&self, p: &NormParams);
    fn gate(&self, p: &GateParams);
}

/// Plain values as the bytes a device holds.
pub trait Plain: Copy {}
impl Plain for u8 {}
impl Plain for u16 {}
impl Plain for u32 {}
impl Plain for f32 {}
impl Plain for eidola_engine_cuda::muse::abi::PathSeq {}

pub fn put<T: Plain>(rig: &dyn Rig, v: &[T]) -> u64 {
    // SAFETY: `T` is plain data without padding.
    rig.put(unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) })
}

pub fn get<T: Plain>(rig: &dyn Rig, at: u64, n: usize) -> Vec<T> {
    let bytes = rig.get(at, n * std::mem::size_of::<T>());
    // SAFETY: `n` values of plain data, read unaligned.
    (0..n)
        .map(|i| unsafe { bytes.as_ptr().cast::<T>().add(i).read_unaligned() })
        .collect()
}

/// The bodies compiled for the host (`oracle/muse_launch_host.cc`, and Qwen's for the
/// kernels that are its), over host memory.
pub struct HostRig {
    lib: Arc<libloading::Library>,
    qwen: Arc<libloading::Library>,
    held: RefCell<Vec<Vec<u8>>>,
}

type Body = unsafe extern "C" fn(*const std::ffi::c_void, u32, u32);

impl HostRig {
    /// `None`, having said why, without a C++ compiler.
    pub fn new() -> Option<HostRig> {
        Some(HostRig {
            lib: host_bodies::library(&["muse_launch_host.cc"], &[])?,
            qwen: host_bodies::library(&["qwen_launch_host.cc"], &[])?,
            held: RefCell::default(),
        })
    }

    fn call(lib: &libloading::Library, name: &str, p: *const std::ffi::c_void, grid: [u32; 3]) {
        // SAFETY: the symbol has this signature; `p` is its parameter struct, whose
        // addresses are buffers of this rig, sized by the case.
        unsafe {
            let f: libloading::Symbol<Body> = lib.get(name.as_bytes()).expect(name);
            f(p, grid[0], grid[1]);
        }
    }
}

impl HostRig {
    /// The reference form of a kernel that has one, over the same operands.
    pub fn run_reference(&self, l: &Launch) {
        let name = format!("muse_host_{}_reference", l.name().trim_end_matches("_few"));
        Self::call(&self.lib, &name, l.params().0, [0, 0, 1]);
    }

    /// One of the scalar functions the kernels share, of a value's bits.
    pub fn scalar(&self, name: &str, x: u32) -> u32 {
        // SAFETY: the symbol has this signature.
        unsafe {
            let f: libloading::Symbol<unsafe extern "C" fn(u32) -> u32> =
                (self.lib.get(format!("muse_host_{name}").as_bytes())).expect("a scalar function");
            f(x)
        }
    }
}

impl Rig for HostRig {
    fn put(&self, bytes: &[u8]) -> u64 {
        let mut buf = vec![0u8; bytes.len() + 256];
        let skip = buf.as_ptr().align_offset(256);
        buf[skip..skip + bytes.len()].copy_from_slice(bytes);
        let at = buf.as_ptr() as u64 + skip as u64;
        self.held.borrow_mut().push(buf);
        at
    }

    fn get(&self, at: u64, len: usize) -> Vec<u8> {
        // SAFETY: a buffer of this rig, at least `len` long, and no launch is running.
        unsafe { std::slice::from_raw_parts(at as *const u8, len) }.to_vec()
    }

    fn run(&self, l: &Launch) {
        let grid = l.grid().unwrap_or_else(|e| panic!("{}: {e}", l.name()));
        Self::call(
            &self.lib,
            &format!("muse_host_{}", l.name()),
            l.params().0,
            grid,
        );
    }

    fn norm(&self, p: &NormParams) {
        let grid = eidola_engine_cuda::qwen::kernels::norm_grid(p).expect("norm");
        Self::call(
            &self.qwen,
            "qwen_host_norm",
            (p as *const NormParams).cast(),
            grid,
        );
    }

    fn gate(&self, p: &GateParams) {
        let grid = eidola_engine_cuda::qwen::kernels::gate_grid(p).expect("gate");
        Self::call(
            &self.qwen,
            "qwen_host_gate",
            (p as *const GateParams).cast(),
            grid,
        );
    }
}
