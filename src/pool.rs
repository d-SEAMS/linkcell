//! Whether rayon's global pool can be used, asked before every use of it.
//!
//! Rayon starts its global pool on the first call that needs one and panics
//! when a thread cannot start. Behind the C ABI that panic ends the host's
//! process. Rayon also tries only once, so the answer never changes.

use std::sync::OnceLock;

use crate::Error;

/// Whether this thread has a pool: the one it is a worker of, or the global
/// pool. The first call from outside a pool starts the global one.
pub(crate) fn usable() -> bool {
    rayon::current_thread_index().is_some() || started()
}

/// [`Error::NoThreads`] when a search that may take the global pool cannot
/// have it. A search asked to run on this thread alone, or on a pool the
/// host chose, does not need it.
pub(crate) fn check() -> Result<(), Error> {
    if crate::on_caller() || usable() {
        Ok(())
    } else {
        Err(Error::NoThreads)
    }
}

fn started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(start)
}

/// A target without threads has rayon's one-thread stand-in, which only
/// rayon's own first use sets up.
#[cfg(target_family = "wasm")]
fn start() -> bool {
    true
}

#[cfg(not(target_family = "wasm"))]
fn start() -> bool {
    use std::error::Error as _;
    match rayon::ThreadPoolBuilder::new().build_global() {
        Ok(()) => true,
        // The system refused a thread.
        Err(err) if err.source().is_some() => false,
        // Rayon was asked before. Its pool runs, or that try failed too and
        // this one panics.
        Err(_) => std::panic::catch_unwind(rayon::current_num_threads).is_ok(),
    }
}
