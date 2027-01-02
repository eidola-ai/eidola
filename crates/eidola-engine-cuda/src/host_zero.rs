//! Zeroing the host tier whole: tens to over a hundred gigabytes of page-locked memory,
//! written when an executor is built and again before it is dropped. One thread takes many
//! seconds for that, longer than a node is given to stop, so the work is shared out.

use std::mem::MaybeUninit;

/// The least a thread is given. Below twice this the calling thread does it all.
const LEAST: usize = 64 << 20;

/// More threads than this find no more memory bandwidth to use.
const MOST_THREADS: usize = 32;

/// Zeroes `bytes` bytes at `ptr`, over several threads where that is worth it, and returns
/// once all of them are written. A thread that cannot be started leaves its part to the
/// calling one.
///
/// # Safety
///
/// `ptr .. ptr + bytes` lies inside one live allocation, and nothing else reads or writes it
/// until this returns.
pub unsafe fn zero_host(ptr: *mut u8, bytes: usize) {
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    // SAFETY: the caller's.
    unsafe { zero_shared(ptr, bytes, threads.min(MOST_THREADS), LEAST) }
}

/// [`zero_host`] over at most `threads` threads, each given `least` bytes or more.
///
/// # Safety
///
/// As [`zero_host`].
unsafe fn zero_shared(ptr: *mut u8, bytes: usize, threads: usize, least: usize) {
    if bytes == 0 {
        return;
    }
    // SAFETY: the caller's range, which nothing else touches.
    let all = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), bytes) };
    let zero = |part: &mut [MaybeUninit<u8>]| part.fill(MaybeUninit::new(0));
    let parts = (bytes / least).clamp(1, threads.max(1));
    std::thread::scope(|scope| {
        let mut parts = all.chunks_mut(bytes.div_ceil(parts));
        let own = parts.next();
        for part in parts {
            let (at, len) = (part.as_mut_ptr() as usize, part.len());
            let started = std::thread::Builder::new()
                .name("host-zero".into())
                .spawn_scoped(scope, move || zero(part));
            if started.is_err() {
                // SAFETY: the part just split off. The closure that held it was dropped
                // without running.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
            }
        }
        if let Some(part) = own {
            zero(part);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every byte of the range is zeroed and none beside it, however it is shared out.
    #[test]
    fn the_whole_range_is_zeroed_and_nothing_beside_it() {
        for bytes in [0, 1, 7, 64, 1000, 4096, 4097, 99_991] {
            for threads in [0, 1, 2, 3, 8, 32] {
                for least in [1, 64, 5000, 1 << 20] {
                    let mut buf = vec![0xA5u8; bytes + 32];
                    // SAFETY: inside the buffer, which only this call touches.
                    unsafe { zero_shared(buf.as_mut_ptr().add(16), bytes, threads, least) };
                    let what = format!("{bytes} bytes, {threads} threads, {least} each");
                    assert!(buf[16..16 + bytes].iter().all(|&b| b == 0), "{what}");
                    assert!(buf[..16].iter().all(|&b| b == 0xA5), "{what}: before");
                    assert!(
                        buf[16 + bytes..].iter().all(|&b| b == 0xA5),
                        "{what}: after"
                    );
                }
            }
        }
    }

    /// Several gigabytes, for the rate one thread and all of them reach on this machine.
    #[test]
    #[ignore = "a measurement: several gigabytes"]
    fn rate() {
        let bytes = 8usize << 30;
        let mut buf = vec![1u8; bytes];
        let all = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        for threads in [1, all.min(MOST_THREADS)] {
            let began = std::time::Instant::now();
            // SAFETY: the whole buffer, which only this call touches.
            unsafe { zero_shared(buf.as_mut_ptr(), bytes, threads, LEAST) };
            let s = began.elapsed().as_secs_f64();
            println!(
                "zeroing 8 GiB with {threads} threads: {:.1} GB/s",
                bytes as f64 / s / 1e9
            );
        }
        assert!(buf.iter().step_by(4096).all(|&b| b == 0));
    }
}
