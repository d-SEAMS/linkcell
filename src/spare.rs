//! Buffers one call lends the next.

use std::sync::Mutex;

/// One set of buffers for the process. A search inside a thread pool runs
/// on whichever worker took the job, so a set per thread would be missed
/// by most calls. A call that finds the place empty starts with new
/// buffers, and a set given back to a filled place is dropped.
///
/// Each owner decides how large a set may be to be given back.
pub(crate) struct Spare<T>(Mutex<Option<T>>);

impl<T: Default> Spare<T> {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// The set the last call gave back, or an empty one.
    pub(crate) fn take(&self) -> T {
        self.0
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .take()
            .unwrap_or_default()
    }

    /// Keep `bufs` for the next [`Spare::take`].
    pub(crate) fn give(&self, bufs: T) {
        let mut slot = self.0.lock().unwrap_or_else(|err| err.into_inner());
        if slot.is_none() {
            *slot = Some(bufs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_goes_to_the_next_call_on_any_thread() {
        let spare = Spare::<Vec<u8>>::new();
        spare.give(vec![1]);
        let first = std::thread::scope(|scope| scope.spawn(|| spare.take()).join().unwrap());
        assert_eq!(first, [1]);
        // The place is empty while the set is out.
        assert!(spare.take().is_empty());
        // The set that comes back first stays.
        spare.give(vec![2]);
        spare.give(first);
        assert_eq!(spare.take(), [2]);
        assert!(spare.take().is_empty());
    }
}
