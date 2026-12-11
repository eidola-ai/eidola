//! Whether a file carries an access control list beyond its mode bits: for
//! a writer whose file's privacy rests on its mode, which an ACL (one the
//! file inherited from its folder at creation included) can widen. Each probe
//! answers `Ok(false)` only when the system says there is none, or that the
//! filesystem cannot hold one; any other failure is an error, never a pass.

#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::ffi::CString;
use std::fs;
use std::io;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::os::unix::{ffi::OsStrExt, io::AsRawFd};
use std::path::Path;

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn c_path(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
}

// Linux: a POSIX access ACL is the `system.posix_acl_access` xattr, which
// the kernel stores only when the list says more than the mode bits do. A
// folder's default ACL reaches a new file as exactly that xattr.
#[cfg(target_os = "linux")]
const ACCESS_ACL: &std::ffi::CStr = c"system.posix_acl_access";

#[cfg(target_os = "linux")]
fn xattr_answer(size: libc::ssize_t) -> io::Result<bool> {
    if size >= 0 {
        return Ok(true);
    }
    let e = io::Error::last_os_error();
    // ENODATA: no such xattr. EOPNOTSUPP (the same number as ENOTSUP on
    // Linux): the filesystem holds no xattrs or no ACLs.
    match e.raw_os_error() {
        Some(libc::ENODATA) | Some(libc::EOPNOTSUPP) => Ok(false),
        _ => Err(e),
    }
}

#[cfg(target_os = "linux")]
pub fn on_path(path: &Path) -> io::Result<bool> {
    let path = c_path(path)?;
    // SAFETY: both strings are NUL-terminated and outlive the call; a
    // null buffer of size 0 asks only for the value's size.
    let size =
        unsafe { libc::getxattr(path.as_ptr(), ACCESS_ACL.as_ptr(), std::ptr::null_mut(), 0) };
    xattr_answer(size)
}

#[cfg(target_os = "linux")]
pub fn on_file(file: &fs::File) -> io::Result<bool> {
    // SAFETY: the descriptor is open for the call's duration (borrowed
    // from `file`); the name is NUL-terminated; a null buffer of size 0
    // asks only for the value's size.
    let size = unsafe {
        libc::fgetxattr(
            file.as_raw_fd(),
            ACCESS_ACL.as_ptr(),
            std::ptr::null_mut(),
            0,
        )
    };
    xattr_answer(size)
}

// macOS: extended ACLs, from <sys/acl.h>, which the `libc` crate does
// not bind. A file without one answers NULL with ENOENT.
#[cfg(target_os = "macos")]
mod sys {
    use std::ffi::{c_char, c_int, c_void};

    pub const ACL_TYPE_EXTENDED: c_int = 0x0000_0100;
    pub const ACL_FIRST_ENTRY: c_int = 0;

    unsafe extern "C" {
        pub fn acl_get_fd_np(fd: c_int, kind: c_int) -> *mut c_void;
        pub fn acl_get_file(path: *const c_char, kind: c_int) -> *mut c_void;
        pub fn acl_get_entry(acl: *mut c_void, entry_id: c_int, entry: *mut *mut c_void) -> c_int;
        pub fn acl_free(obj: *mut c_void) -> c_int;
    }
}

/// Whether `acl`, as `acl_get_*` returned it, holds at least one entry.
/// Takes ownership: the list is freed here.
#[cfg(target_os = "macos")]
fn acl_answer(acl: *mut std::ffi::c_void) -> io::Result<bool> {
    if acl.is_null() {
        let e = io::Error::last_os_error();
        return match e.raw_os_error() {
            // ENOENT: no extended ACL. ENOTSUP: the filesystem holds none.
            Some(libc::ENOENT) | Some(libc::ENOTSUP) => Ok(false),
            _ => Err(e),
        };
    }
    let mut entry = std::ptr::null_mut();
    // SAFETY: `acl` is a live list from `acl_get_*` and `entry` a valid
    // out-pointer; the entry is only counted, never used after the free.
    let first = unsafe { sys::acl_get_entry(acl, sys::ACL_FIRST_ENTRY, &mut entry) };
    let answer = if first == 0 {
        Ok(true)
    } else {
        let e = io::Error::last_os_error();
        // EINVAL: there is no first entry, an empty list.
        match e.raw_os_error() {
            Some(libc::EINVAL) => Ok(false),
            _ => Err(e),
        }
    };
    // SAFETY: `acl` came from `acl_get_*`, is freed once, and is not used
    // afterwards.
    unsafe { sys::acl_free(acl) };
    answer
}

#[cfg(target_os = "macos")]
pub fn on_path(path: &Path) -> io::Result<bool> {
    // By path rather than descriptor: a note whose ACL denies its owner
    // reading cannot be opened to ask.
    let path = c_path(path)?;
    // SAFETY: the path is NUL-terminated and outlives the call; the
    // returned list is owned by `acl_answer`.
    acl_answer(unsafe { sys::acl_get_file(path.as_ptr(), sys::ACL_TYPE_EXTENDED) })
}

#[cfg(target_os = "macos")]
pub fn on_file(file: &fs::File) -> io::Result<bool> {
    // SAFETY: the descriptor is open for the call's duration (borrowed
    // from `file`); the returned list is owned by `acl_answer`.
    acl_answer(unsafe { sys::acl_get_fd_np(file.as_raw_fd(), sys::ACL_TYPE_EXTENDED) })
}

// Elsewhere nothing is checked: there is no mode for an ACL to widen.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn on_path(_path: &Path) -> io::Result<bool> {
    Ok(false)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn on_file(_file: &fs::File) -> io::Result<bool> {
    Ok(false)
}
