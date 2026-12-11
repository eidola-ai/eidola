//! The operating system's judgement of a reconstructed app's signature.
//!
//! [`super::check_signature_fields`] reads what a signature says; this asks
//! Security.framework whether it is true. [`check`] validates the bundle on
//! disk against a requirement — strictly, every architecture, every nested
//! piece of code, and without network access, so an update check makes no
//! request to Apple — and then requires the code's designated requirement to
//! be that same requirement, read back through
//! [`eidola_apple::requirement_text`] so the comparison is of meaning rather
//! than of how a compiler laid it out.

use std::ffi::c_void;
use std::path::Path;
use std::ptr;

use core_foundation_sys::base::{CFIndex, CFRelease, CFTypeRef, OSStatus, kCFAllocatorDefault};
use core_foundation_sys::data::{CFDataGetBytePtr, CFDataGetLength, CFDataRef};
use core_foundation_sys::error::{CFErrorCopyDescription, CFErrorRef};
use core_foundation_sys::string::{
    CFStringCreateWithBytes, CFStringGetCString, CFStringGetLength,
    CFStringGetMaximumSizeForEncoding, CFStringRef, kCFStringEncodingUTF8,
};
use core_foundation_sys::url::{CFURLCreateFromFileSystemRepresentation, CFURLRef};

type SecStaticCodeRef = *mut c_void;
type SecRequirementRef = *mut c_void;
type SecCSFlags = u32;

const K_SEC_CS_DEFAULT_FLAGS: SecCSFlags = 0;
const K_SEC_CS_CHECK_ALL_ARCHITECTURES: SecCSFlags = 1 << 0;
const K_SEC_CS_CHECK_NESTED_CODE: SecCSFlags = 1 << 3;
const K_SEC_CS_STRICT_VALIDATE: SecCSFlags = 1 << 4;
const K_SEC_CS_NO_NETWORK_ACCESS: SecCSFlags = 1 << 29;

#[link(name = "Security", kind = "framework")]
unsafe extern "C" {
    fn SecStaticCodeCreateWithPath(
        path: CFURLRef,
        flags: SecCSFlags,
        code: *mut SecStaticCodeRef,
    ) -> OSStatus;
    fn SecStaticCodeCheckValidityWithErrors(
        code: SecStaticCodeRef,
        flags: SecCSFlags,
        requirement: SecRequirementRef,
        errors: *mut CFErrorRef,
    ) -> OSStatus;
    fn SecCodeCopyDesignatedRequirement(
        code: SecStaticCodeRef,
        flags: SecCSFlags,
        requirement: *mut SecRequirementRef,
    ) -> OSStatus;
    fn SecRequirementCreateWithString(
        text: CFStringRef,
        flags: SecCSFlags,
        requirement: *mut SecRequirementRef,
    ) -> OSStatus;
    fn SecRequirementCopyData(
        requirement: SecRequirementRef,
        flags: SecCSFlags,
        data: *mut CFDataRef,
    ) -> OSStatus;
}

/// A Core Foundation object this holds one reference to.
struct Owned(CFTypeRef);

impl Owned {
    /// Takes ownership of an object a Create or Copy call returned.
    fn new(object: *const c_void, what: &str) -> Result<Self, String> {
        if object.is_null() {
            Err(format!("Security.framework returned no {what}"))
        } else {
            Ok(Self(object))
        }
    }

    fn get<T>(&self) -> *mut T {
        self.0 as *mut T
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: `Owned` holds exactly one +1 reference from a Create or
        // Copy call, released once here.
        unsafe { CFRelease(self.0) }
    }
}

/// Validate the bundle at `bundle` against `requirement` (requirement
/// language), and require its designated requirement to be `requirement`.
pub fn check(bundle: &Path, requirement: &str) -> Result<(), String> {
    let code = static_code(bundle)?;
    let compiled = compile(requirement)?;
    validate(&code, &compiled)?;
    let designated = designated_requirement(&code)?;
    let expected = requirement_text(&compiled)?;
    if designated != expected {
        return Err(format!(
            "its designated requirement is `{designated}`, not `{expected}`"
        ));
    }
    Ok(())
}

/// The bundle's designated requirement in canonical text: the one its
/// signature carries, or the one macOS derives when it carries none.
pub fn bundle_designated_requirement(bundle: &Path) -> Result<String, String> {
    designated_requirement(&static_code(bundle)?)
}

/// Whether the bundle validates against `requirement`, alone.
pub fn validates(bundle: &Path, requirement: &str) -> Result<(), String> {
    validate(&static_code(bundle)?, &compile(requirement)?)
}

fn static_code(bundle: &Path) -> Result<Owned, String> {
    let bytes = bundle.as_os_str().as_encoded_bytes();
    let length = CFIndex::try_from(bytes.len()).map_err(|_| "bundle path is too long")?;
    // SAFETY: `bytes` is valid for `length` bytes for the call's duration.
    let url = Owned::new(
        unsafe {
            CFURLCreateFromFileSystemRepresentation(kCFAllocatorDefault, bytes.as_ptr(), length, 1)
        }
        .cast(),
        "bundle URL",
    )?;
    let mut code: SecStaticCodeRef = ptr::null_mut();
    // SAFETY: `url` is a live CFURL; `code` receives a +1 reference.
    let status =
        unsafe { SecStaticCodeCreateWithPath(url.get(), K_SEC_CS_DEFAULT_FLAGS, &mut code) };
    if status != 0 {
        return Err(format!(
            "the bundle is not code macOS can read (OSStatus {status})"
        ));
    }
    Owned::new(code.cast_const(), "static code")
}

fn compile(requirement: &str) -> Result<Owned, String> {
    let length = CFIndex::try_from(requirement.len()).map_err(|_| "requirement is too long")?;
    // SAFETY: `requirement` is valid UTF-8 for `length` bytes.
    let text = Owned::new(
        unsafe {
            CFStringCreateWithBytes(
                kCFAllocatorDefault,
                requirement.as_ptr(),
                length,
                kCFStringEncodingUTF8,
                0,
            )
        }
        .cast(),
        "requirement string",
    )?;
    let mut compiled: SecRequirementRef = ptr::null_mut();
    // SAFETY: `text` is a live CFString; `compiled` receives a +1 reference.
    let status = unsafe {
        SecRequirementCreateWithString(text.get(), K_SEC_CS_DEFAULT_FLAGS, &mut compiled)
    };
    if status != 0 {
        return Err(format!(
            "`{requirement}` does not compile as a code requirement (OSStatus {status})"
        ));
    }
    Owned::new(compiled.cast_const(), "requirement")
}

fn validate(code: &Owned, requirement: &Owned) -> Result<(), String> {
    let mut error: CFErrorRef = ptr::null_mut();
    // SAFETY: both are live objects of the types the call takes; `error`
    // receives a +1 reference on failure.
    let status = unsafe {
        SecStaticCodeCheckValidityWithErrors(
            code.get(),
            K_SEC_CS_STRICT_VALIDATE
                | K_SEC_CS_CHECK_ALL_ARCHITECTURES
                | K_SEC_CS_CHECK_NESTED_CODE
                | K_SEC_CS_NO_NETWORK_ACCESS,
            requirement.get(),
            &mut error,
        )
    };
    if status == 0 {
        return Ok(());
    }
    let description = Owned::new(error.cast_const().cast(), "error")
        .ok()
        .and_then(|error| {
            // SAFETY: `error` is a live CFError; the description is +1.
            let text = unsafe { CFErrorCopyDescription(error.get()) };
            Owned::new(text.cast(), "error description").ok()
        })
        .and_then(|text| cf_string(&text))
        .unwrap_or_default();
    Err(
        format!("validation failed (OSStatus {status}) {description}")
            .trim_end()
            .to_string(),
    )
}

fn designated_requirement(code: &Owned) -> Result<String, String> {
    let mut requirement: SecRequirementRef = ptr::null_mut();
    // SAFETY: `code` is a live static code; `requirement` receives +1.
    let status = unsafe {
        SecCodeCopyDesignatedRequirement(code.get(), K_SEC_CS_DEFAULT_FLAGS, &mut requirement)
    };
    if status != 0 {
        return Err(format!(
            "its designated requirement cannot be read (OSStatus {status})"
        ));
    }
    requirement_text(&Owned::new(
        requirement.cast_const(),
        "designated requirement",
    )?)
}

/// A compiled requirement in `eidola_apple`'s canonical text.
fn requirement_text(requirement: &Owned) -> Result<String, String> {
    let mut data: CFDataRef = ptr::null();
    // SAFETY: `requirement` is a live requirement; `data` receives +1.
    let status =
        unsafe { SecRequirementCopyData(requirement.get(), K_SEC_CS_DEFAULT_FLAGS, &mut data) };
    if status != 0 {
        return Err(format!(
            "a requirement cannot be read back (OSStatus {status})"
        ));
    }
    let data = Owned::new(data.cast(), "requirement data")?;
    // SAFETY: `data` is a live CFData; the slice lives no longer than it.
    let bytes = unsafe {
        let length = usize::try_from(CFDataGetLength(data.get())).unwrap_or(0);
        std::slice::from_raw_parts(CFDataGetBytePtr(data.get()), length)
    };
    eidola_apple::requirement_text(bytes)
}

fn cf_string(text: &Owned) -> Option<String> {
    // SAFETY: `text` is a live CFString; the buffer is sized for its
    // longest UTF-8 encoding plus the terminator.
    unsafe {
        let length = CFStringGetLength(text.get());
        let capacity = usize::try_from(CFStringGetMaximumSizeForEncoding(
            length,
            kCFStringEncodingUTF8,
        ))
        .ok()?
            + 1;
        let mut buffer = vec![0u8; capacity];
        if CFStringGetCString(
            text.get(),
            buffer.as_mut_ptr().cast(),
            CFIndex::try_from(capacity).ok()?,
            kCFStringEncodingUTF8,
        ) == 0
        {
            return None;
        }
        let end = buffer.iter().position(|b| *b == 0)?;
        String::from_utf8(buffer[..end].to_vec()).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ad-hoc-signed fixture app, as the reconstruction crate's tests
    /// commit it.
    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/fixtures/apple-roundtrip/synthetic-universal/signed/Fixture.app")
    }

    #[test]
    fn an_ad_hoc_app_validates_but_is_not_developer_id_signed() {
        // The mechanism works: the fixture's signature is intact and
        // names its identifier.
        validates(&fixture(), "identifier \"ai.eidola.fixture\"").unwrap();
        // Its implicit designated requirement is its code hash, which no
        // pinned requirement names.
        let designated = bundle_designated_requirement(&fixture()).unwrap();
        assert!(designated.starts_with("cdhash H\""), "{designated}");

        let policy = crate::updater::install::ExpectedSignature {
            identifier: "ai.eidola.fixture".into(),
            ..crate::updater::install::ExpectedSignature::embedded()
        };
        let requirement = policy.designated_requirement("ABCDE12345").unwrap();
        let err = check(&fixture(), &requirement).unwrap_err();
        assert!(err.contains("validation failed"), "{err}");
    }

    /// The pinned designated requirement is written in the canonical form
    /// the comparison reads: compiled by Security.framework and read back,
    /// it is the same text.
    #[test]
    fn the_pinned_requirement_is_in_canonical_form() {
        let requirement = crate::updater::install::ExpectedSignature::embedded()
            .designated_requirement("ABCDE12345")
            .unwrap();
        assert_eq!(
            requirement_text(&compile(&requirement).unwrap()).unwrap(),
            requirement
        );
    }

    #[test]
    fn a_requirement_that_does_not_compile_is_an_error() {
        assert!(compile("identifier and and").is_err());
    }
}
