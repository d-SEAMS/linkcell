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

/// [`Error::NoThreads`] when the system refuses an OpenMP team of `width`.
///
/// libgomp ends the process when it is refused a thread, and no call of it
/// asks first. So this starts as many threads, which end again, before the
/// first team and before a wider one. The team is not one of rayon's, and
/// its caller does not start rayon's pool.
#[cfg(linkcell_openmp)]
pub(crate) fn check_team(width: usize) -> Result<(), Error> {
    use std::sync::{Mutex, PoisonError};
    static STARTED: Mutex<usize> = Mutex::new(1);
    // Callers that ask at once try one after the other.
    let mut started = STARTED.lock().unwrap_or_else(PoisonError::into_inner);
    if width <= *started {
        return Ok(());
    }
    if !can_start(width - 1) {
        return Err(Error::NoThreads);
    }
    *started = width;
    Ok(())
}

/// The name of the threads [`can_start`] tries.
#[cfg(linkcell_openmp)]
const TRIAL: &str = "linkcell-try";

/// Whether the system starts `count` threads that exist at the same time.
/// They have ended when this returns.
#[cfg(linkcell_openmp)]
fn can_start(count: usize) -> bool {
    // The stack libgomp's threads have by default.
    const STACK: usize = 8 << 20;
    let gate = std::sync::RwLock::new(());
    std::thread::scope(|scope| {
        let shut = gate.write();
        let trials: Vec<_> = (0..count)
            .map_while(|_| {
                let thread = std::thread::Builder::new()
                    .name(TRIAL.into())
                    .stack_size(STACK);
                thread.spawn_scoped(scope, || drop(gate.read())).ok()
            })
            .collect();
        let all = trials.len() == count;
        drop(shut);
        // The scope waits only for the closures. A thread that is still
        // ending would count against the limit the team is about to meet.
        for trial in trials {
            let _ = trial.join();
        }
        // A join can return while the kernel still lists the thread.
        wait_trials();
        all
    })
}

/// How many of the threads [`can_start`] tries the kernel still lists.
#[cfg(all(linkcell_openmp, target_os = "linux"))]
fn trials_left() -> usize {
    std::fs::read_dir("/proc/self/task")
        .map(|dir| {
            dir.filter_map(|task| std::fs::read_to_string(task.ok()?.path().join("comm")).ok())
                .filter(|name| name.trim_end() == TRIAL)
                .count()
        })
        .unwrap_or(0)
}

#[cfg(all(linkcell_openmp, target_os = "linux"))]
fn wait_trials() {
    for _ in 0..200 {
        if trials_left() == 0 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[cfg(all(linkcell_openmp, not(target_os = "linux")))]
fn wait_trials() {}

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

#[cfg(all(test, linkcell_openmp, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn the_tried_threads_have_ended() {
        let rounds = 200;
        let seen = (0..rounds)
            .filter(|_| {
                assert!(can_start(7));
                trials_left() > 0
            })
            .count();
        assert_eq!(seen, 0, "{seen} of {rounds} rounds left a thread");
    }
}
