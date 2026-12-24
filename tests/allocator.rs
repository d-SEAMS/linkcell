//! A search changes no setting of the process's allocator. A repeated
//! search into the caller's memory allocates next to nothing: the crate
//! keeps the buffers it needs. A repeated search into new memory finds the
//! pages of the last list while glibc's heap has room for its arrays.
//!
//! A program of its own, on its main thread. The settings are those of the
//! whole process, and glibc serves the main thread from the heap that a
//! program without threads has.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use linkcell::{
    pairs_within_columns, pairs_within_csr, pairs_within_into, Cell, Pair, PairColumns, PairCsr,
    PbcQuery,
};

/// The system allocator, and the bytes asked of it so far.
struct Counted;

static ASKED: AtomicUsize = AtomicUsize::new(0);

// Safety: every call goes to `System` as it came.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ASKED.fetch_add(layout.size(), Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ASKED.fetch_add(layout.size(), Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ASKED.fetch_add(size, Ordering::Relaxed);
        System.realloc(block, layout, size)
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        System.dealloc(block, layout)
    }
}

#[global_allocator]
static COUNTED: Counted = Counted;

const EDGE: f64 = 18.0;
const CUTOFF: f64 = 4.0;

/// `n` points in a cube of edge [`EDGE`].
fn points(n: usize) -> Vec<[f64; 3]> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * EDGE
    };
    (0..n).map(|_| [next(), next(), next()]).collect()
}

#[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
mod glibc {
    use std::ffi::{c_int, c_long};
    use std::hint::black_box;

    use super::*;

    /// glibc's `struct mallinfo`: ten numbers, the fourth the blocks with a
    /// mapping of their own.
    #[repr(C)]
    struct MallInfo([c_int; 10]);

    extern "C" {
        fn mallinfo() -> MallInfo;
        fn sysconf(name: c_int) -> c_long;
    }

    const SC_PAGESIZE: c_int = 30;

    /// Whether a block of 64 MiB gets a mapping of its own. The size from
    /// which glibc maps a block follows the freed blocks, up to 32 MiB.
    fn large_block_is_mapped() -> bool {
        let mapped = || unsafe { mallinfo() }.0[3];
        let before = mapped();
        let block = black_box(Vec::<u8>::with_capacity(64 << 20));
        let after = mapped();
        drop(block);
        after == before + 1
    }

    /// Resident bytes of the process that no file backs, counted from its
    /// page tables. The kernel maps the pages of a program or a library in
    /// groups when one is touched, so those come and go on their own.
    fn resident() -> usize {
        let text = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap();
        let mut words = text
            .split_whitespace()
            .skip_while(|&word| word != "Anonymous:");
        let kib: usize = words.nth(1).unwrap().parse().unwrap();
        1024 * kib
    }

    /// Large blocks are mapped before and after a search, and the memory of
    /// its result goes back to the system.
    pub fn a_search_leaves_the_settings_alone(xyz: &[[f64; 3]], cell: &Cell) {
        let search = || linkcell::pairs_within(xyz, cell, CUTOFF, None, None, false).unwrap();
        assert!(large_block_is_mapped(), "before any search");
        drop(search());
        assert!(large_block_is_mapped(), "after a search");

        // A setting applies to the blocks allocated after it, so the rows
        // come from a second search. They are larger than any block glibc
        // takes from its heap. All their pages go back but the two at the
        // ends; the others are for what the measurement itself touches.
        let rows = search();
        let bytes = std::mem::size_of_val(&rows[..]);
        assert!(bytes > 32 << 20, "{bytes} bytes");
        let page = unsafe { sysconf(SC_PAGESIZE) } as usize;
        let freed = given_back(rows);
        assert!(freed + 16 * page > bytes, "{freed} of {bytes} bytes");
    }

    /// Bytes that go back to the system when `list` is freed.
    fn given_back<T>(list: T) -> usize {
        let held = resident();
        drop(list);
        held.saturating_sub(resident())
    }

    /// A list none of whose arrays is larger than a block of the heap keeps
    /// its pages there when it is freed, for the next one. The first list
    /// is a mapping, and its size raises the limits of the heap.
    pub fn the_next_list_finds_its_pages(xyz: &[[f64; 3]], cell: &Cell) {
        let rows = || linkcell::pairs_within(xyz, cell, CUTOFF, None, None, false).unwrap();
        let columns = || {
            let mut out = PairColumns::default();
            pairs_within_columns(xyz, cell, CUTOFF, None, None, false, &mut out).unwrap();
            out
        };
        drop(columns());
        let list = columns();
        let bytes = 28 * list.len();
        let freed = given_back(list);
        assert!(freed * 20 < bytes, "columns: {freed} of {bytes} bytes");

        drop(rows());
        let list = rows();
        let bytes = std::mem::size_of_val(&list[..]);
        assert!(bytes < 32 << 20, "{bytes} bytes");
        let freed = given_back(list);
        assert!(freed * 20 < bytes, "rows: {freed} of {bytes} bytes");
    }
}

/// A third search into the caller's memory asks for less than a twentieth
/// of what its hits take in the crate's buffers. On several threads a call
/// still allocates the staging areas of its bins, some 40 bytes a point; a
/// point has about 140 hits here.
fn a_repeated_search_allocates_no_buffer(xyz: &[[f64; 3]], cell: &Cell, threads: usize) {
    let mut rows = Vec::<Pair>::new();
    let mut columns = PairColumns::default();
    let mut csr = PairCsr::default();
    let query = PbcQuery::periodic(CUTOFF);
    let mut asked = [0; 3];
    for _ in 0..3 {
        let start = ASKED.load(Ordering::Relaxed);
        pairs_within_into(xyz, cell, CUTOFF, None, None, false, &mut rows).unwrap();
        let one = ASKED.load(Ordering::Relaxed);
        pairs_within_columns(xyz, cell, CUTOFF, None, None, false, &mut columns).unwrap();
        let two = ASKED.load(Ordering::Relaxed);
        pairs_within_csr(xyz, cell, &query, true, &mut csr).unwrap();
        let three = ASKED.load(Ordering::Relaxed);
        asked = [one - start, two - one, three - two];
    }
    // Two rows a hit, and a hit takes 16 bytes.
    let hits = rows.len() / 2 * 16;
    assert!(
        asked.iter().all(|asked| asked * 20 < hits),
        "threads={threads}: rows, columns, CSR asked for {asked:?} bytes, the hits take {hits}"
    );
}

fn main() {
    // On this path every hit goes through the crate's buffers.
    std::env::set_var("LINKCELL_SIMD", "scalar");
    let cell = Cell::ortho(EDGE, EDGE, EDGE).unwrap();
    let xyz = points(6000);
    #[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
    {
        glibc::a_search_leaves_the_settings_alone(&xyz, &cell);
        glibc::the_next_list_finds_its_pages(&xyz[..4096], &cell);
    }
    #[cfg(feature = "parallel")]
    for threads in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| a_repeated_search_allocates_no_buffer(&xyz, &cell, threads));
    }
    #[cfg(not(feature = "parallel"))]
    a_repeated_search_allocates_no_buffer(&xyz, &cell, 1);
}
