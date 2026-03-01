//! Memory-mapped file I/O helpers.
//!
//! Instead of loading entire files into heap-allocated `Vec<u8>` buffers,
//! these helpers use the operating system's virtual-memory subsystem to map
//! files directly into the process's address space.  This has several
//! advantages:
//!
//! * **Lower peak RSS** — the kernel pages data in and out on demand, so only
//!   the working set is physically resident at any time.
//! * **No extra copy** — the kernel's page cache *is* the buffer; there is no
//!   redundant heap copy.
//! * **Faster startup** — `mmap` returns almost instantly regardless of file
//!   size; actual I/O only occurs when the pages are first accessed.
//!
//! # Safety
//!
//! [`memmap2::Mmap`] is **unsafe** to create because the mapped file must not
//! be modified by another process while the mapping is live.  The helpers in
//! this module accept this invariant: the caller guarantees exclusive access
//! to the file for the lifetime of the returned [`Mmap`].

use std::{fs::File, io, path::Path};

use memmap2::{Advice, Mmap, MmapOptions};

/// Memory-maps the file at `path` as a read-only byte slice.
///
/// Returns the [`Mmap`] handle whose `Deref<Target = [u8]>` gives
/// zero-copy access to the file contents.  The mapping is dropped
/// (and the file descriptor closed) when the returned value goes out
/// of scope.
///
/// For empty files this returns a zero-length mapping that is safe to
/// dereference as an empty slice.
///
/// # Errors
///
/// Returns [`io::Error`] if the file cannot be opened or the `mmap`
/// system call fails.
pub fn mmap_read<P: AsRef<Path>>(path: P) -> io::Result<Mmap> {
    let file = File::open(path)?;

    // SAFETY: we assume exclusive read access — the file is not being
    // written to concurrently.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    mmap.advise(Advice::Sequential)?;
    Ok(mmap)
}
