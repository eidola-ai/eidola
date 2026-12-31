//! Raw device pointers and kernel argument lists.

use std::ffi::c_void;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr};

use crate::module::Kernel;
use crate::{Gpu, Result};

/// The device address of a buffer, for a kernel argument. Event tracking is off
/// (see [`crate::Gpu::open`]), so taking it records nothing.
pub fn dptr<T: DeviceRepr>(slice: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    slice.device_ptr(stream).0
}

/// The device address of element `offset` of a buffer.
pub fn dptr_at<T: DeviceRepr>(slice: &CudaSlice<T>, stream: &CudaStream, offset: usize) -> u64 {
    assert!(
        offset <= slice.len(),
        "offset {offset} past {}",
        slice.len()
    );
    dptr(slice, stream) + (offset * std::mem::size_of::<T>()) as u64
}

/// A device range by address and length, named for diagnostics: what the
/// executor scrubs ([`crate::mimo::CudaExecutor`] → idle scrub) and its tests read.
#[derive(Clone, Copy, Debug)]
pub struct DeviceRange {
    pub name: &'static str,
    pub ptr: u64,
    pub bytes: usize,
}

impl DeviceRange {
    /// The whole of `slice`.
    pub fn of<T: DeviceRepr>(
        name: &'static str,
        slice: &CudaSlice<T>,
        stream: &CudaStream,
    ) -> Self {
        DeviceRange {
            name,
            ptr: dptr(slice, stream),
            bytes: slice.num_bytes(),
        }
    }
}

/// A launch precondition: `what` as the error when `ok` is false.
pub(crate) fn require(ok: bool, what: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(crate::CudaError::new(what))
    }
}

/// Launches `kernel` on `gpu`'s stream over `grid` with `p`, a parameter struct, as its
/// one argument, by value.
///
/// # Safety
///
/// `p` is the kernel's parameter struct and every address in it is valid for what the
/// kernel does with it.
pub unsafe fn by_value<P: Copy>(gpu: &Gpu, kernel: &Kernel, p: &P, grid: [u32; 3]) -> Result<()> {
    let mut v = *p;
    let mut args = [(&mut v as *mut P).cast::<c_void>()];
    // SAFETY: the caller's.
    unsafe { kernel.launch(gpu.stream(), grid, &mut args) }
}

/// Launch `kernel` on `gpu`'s stream over `grid` with the listed arguments, each
/// passed by value exactly as written (give integer literals their parameter's
/// type: `3u32`, `0u64`).
///
/// # Safety
///
/// The same as [`crate::Kernel::launch`]: the argument types must be the
/// kernel's parameter types, in order, and every device address must be valid
/// for what the kernel does with it.
#[macro_export]
macro_rules! launch {
    ($gpu:expr, $kernel:expr, $grid:expr $(, $arg:expr)* $(,)?) => {{
        #[allow(unused_mut)]
        let mut args: Vec<*mut ::std::ffi::c_void> = Vec::new();
        $(
            let mut a = $arg;
            args.push(&mut a as *mut _ as *mut ::std::ffi::c_void);
        )*
        $kernel.launch($gpu.stream(), $grid, &mut args)
    }};
}
