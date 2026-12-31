#![allow(clippy::disallowed_methods)]
//! One RCB of the million-point frame, then `pairs_within` on each rank.
//!
//! The clock splits into the cell partition, the halo masks, and each
//! rank's pair list. Masks are rewritten so the public main binary times
//! the same subsets.
//!
//! Env: `PAIRS_N`, `PAIRS_BOX`, `PAIRS_PARTS` (one part count), `PAIRS_MASK_DIR`.
#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::path::PathBuf;
    use std::time::Instant;

    use linkcell::{
        halo_width, mesh_cut, owned_cells, pairs_within_columns, pairs_within_into, rank_mask,
        Cell, Method, Pair, PairColumns, PartRequest,
    };

    fn env_usize(key: &str, default: usize) -> usize {
        std::env::var(key)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    }

    fn env_f64(key: &str, default: f64) -> f64 {
        std::env::var(key)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    }

    fn fill(n: usize, boxl: f64) -> Vec<[f64; 3]> {
        let m = (n as f64).cbrt().ceil() as usize;
        let mut xyz = Vec::with_capacity(n);
        let mut count = 0usize;
        'outer: for iz in 0..m {
            for iy in 0..m {
                for ix in 0..m {
                    if count >= n {
                        break 'outer;
                    }
                    xyz.push([
                        (ix as f64 + 0.5) * boxl / m as f64,
                        (iy as f64 + 0.5) * boxl / m as f64,
                        (iz as f64 + 0.5) * boxl / m as f64,
                    ]);
                    count += 1;
                }
            }
        }
        xyz
    }

    pub fn main() {
        let n = env_usize("PAIRS_N", 1_000_000);
        let boxl = env_f64("PAIRS_BOX", 207.5);
        let parts = env_usize("PAIRS_PARTS", 8) as u32;
        let dir = PathBuf::from(std::env::var("PAIRS_MASK_DIR").expect("PAIRS_MASK_DIR"));
        fs::create_dir_all(&dir).expect("mask dir");
        let xyz = fill(n, boxl);
        let cell = Cell::ortho(boxl, boxl, boxl).expect("box");
        // One rank is the serial list. Partition and halo would only add time.
        let (part_ns, halo_ns, masks, owned_n, halo_n) = if parts == 1 {
            let mask = vec![true; xyz.len()];
            let bytes = vec![1u8; xyz.len()];
            fs::write(dir.join(format!("mask-{parts}-0.bin")), &bytes).expect("mask");
            (0u64, 0u64, vec![mask], vec![xyz.len()], vec![0usize])
        } else {
            let t_part = Instant::now();
            let cut = mesh_cut(
                &xyz,
                &cell,
                4.0,
                None,
                None,
                PartRequest {
                    parts,
                    method: Method::Rcb,
                    balance: None,
                    device: false,
                },
            )
            .expect("partition");
            let part_ns = t_part.elapsed().as_nanos() as u64;
            let width = halo_width(4.0, 1, cut.grid.bin_width).expect("width");
            let t_halo = Instant::now();
            let lists = owned_cells(&cut.assign, parts);
            let built: Vec<_> = std::thread::scope(|scope| {
                let mut joins = Vec::new();
                for rank in 0..parts {
                    let cells = &lists[rank as usize];
                    let cut = &cut;
                    let dir = &dir;
                    joins.push(scope.spawn(move || {
                        let t_paint = Instant::now();
                        let view =
                            rank_mask(&cut.grid, &cut.assign, &cut.point_cell, cells, rank, width);
                        let paint_ns = t_paint.elapsed().as_nanos() as u64;
                        let bytes: Vec<u8> = view.mask.iter().map(|m| u8::from(*m)).collect();
                        fs::write(dir.join(format!("mask-{parts}-{rank}.bin")), &bytes)
                            .expect("mask");
                        (view, paint_ns)
                    }));
                }
                joins
                    .into_iter()
                    .map(|join| join.join().expect("halo"))
                    .collect()
            });
            let halo_ns = t_halo.elapsed().as_nanos() as u64;
            let paint_ns = built.iter().map(|(_, ns)| *ns).max().unwrap_or(0);
            let mut masks = Vec::new();
            let mut owned_n = Vec::new();
            let mut halo_n = Vec::new();
            for (view, _) in built {
                masks.push(view.mask);
                owned_n.push(view.owned);
                halo_n.push(view.ghosts);
            }
            println!("paint_ns={paint_ns}");
            (part_ns, halo_ns, masks, owned_n, halo_n)
        };
        println!(
            "parts={parts} part_ns={part_ns} halo_ns={halo_ns} cores={}",
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        );
        // One thread per rank, pinned for both the warmup and the timed
        // call. A fresh thread would allocate again and fault the row buffer.
        let ncores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let (mf0, mj0) = faults();
        let t_wall = Instant::now();
        let rows: Vec<_> = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for rank in 0..parts {
                let mask = &masks[rank as usize];
                let xyz = &xyz;
                let cell = &cell;
                joins.push(scope.spawn(move || {
                    pin((rank as usize) % ncores);
                    let mut rows = Vec::<Pair>::new();
                    let _ = pairs_within_into(xyz, cell, 4.0, Some(mask), None, false, &mut rows);
                    let cpu = current_cpu();
                    let (f0, j0) = faults();
                    let t_pairs = Instant::now();
                    pairs_within_into(xyz, cell, 4.0, Some(mask), None, false, &mut rows)
                        .expect("pairs");
                    let pairs_ns = t_pairs.elapsed().as_nanos() as u64;
                    let (f1, j1) = faults();
                    (
                        rank,
                        cpu,
                        rows.len(),
                        pairs_ns,
                        f1.saturating_sub(f0),
                        j1.saturating_sub(j0),
                    )
                }));
            }
            joins
                .into_iter()
                .map(|join| join.join().expect("rank"))
                .collect()
        });
        let wall_ns = t_wall.elapsed().as_nanos() as u64;
        let (mf1, mj1) = faults();
        println!(
            "parallel wall_ns={wall_ns} minflt={} majflt={}",
            mf1.saturating_sub(mf0),
            mj1.saturating_sub(mj0)
        );
        let mut bytes_out = 0u64;
        let mut slow_ns = 0u64;
        for (rank, cpu, pairs, pairs_ns, minflt, majflt) in rows {
            let active = masks[rank as usize].iter().filter(|m| **m).count();
            bytes_out += pairs as u64 * std::mem::size_of::<Pair>() as u64;
            slow_ns = slow_ns.max(pairs_ns);
            println!(
                "rank={rank} cpu={cpu} owned={} active={active} halo_cells={} pairs={pairs} pairs_ns={pairs_ns} minflt={minflt} majflt={majflt} bytes={}",
                owned_n[rank as usize],
                halo_n[rank as usize],
                pairs as u64 * std::mem::size_of::<Pair>() as u64
            );
        }
        let gbps = if slow_ns == 0 {
            0.0
        } else {
            bytes_out as f64 / (slow_ns as f64 / 1e9) / 1e9
        };
        let cold_ns = part_ns.saturating_add(halo_ns).saturating_add(slow_ns);
        println!("traffic bytes_out={bytes_out} slow_ns={slow_ns} store_gbps={gbps:.3}");
        // The domain driver keeps the cut. The cold total pays for it on the
        // first frame. A later frame pays the pair list only.
        println!("cold_ns={cold_ns} reused_ns={slow_ns}");
        if std::env::var("PAIRS_SOA").ok().as_deref() == Some("1") {
            time_columns(&xyz, &cell, &masks, parts);
        }
    }

    fn time_columns(xyz: &[[f64; 3]], cell: &Cell, masks: &[Vec<bool>], parts: u32) -> u64 {
        let ncores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let t0 = Instant::now();
        let slow = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for rank in 0..parts {
                let mask = &masks[rank as usize];
                joins.push(scope.spawn(move || {
                    pin((rank as usize) % ncores);
                    let mut cols = PairColumns::default();
                    let _ =
                        pairs_within_columns(xyz, cell, 4.0, Some(mask), None, false, &mut cols);
                    let t = Instant::now();
                    pairs_within_columns(xyz, cell, 4.0, Some(mask), None, false, &mut cols)
                        .expect("columns");
                    (t.elapsed().as_nanos() as u64, cols.len())
                }));
            }
            joins
                .into_iter()
                .map(|join| join.join().expect("columns"))
                .fold((0u64, 0u64), |(slow, bytes), (ns, rows)| {
                    let col = 2 * std::mem::size_of::<i32>()
                        + std::mem::size_of::<[i32; 3]>()
                        + std::mem::size_of::<f64>();
                    (slow.max(ns), bytes + rows as u64 * col as u64)
                })
        });
        let wall = t0.elapsed().as_nanos() as u64;
        let gbps = if slow.0 == 0 {
            0.0
        } else {
            slow.1 as f64 / (slow.0 as f64 / 1e9) / 1e9
        };
        println!(
            "soa wall_ns={wall} slow_ns={} bytes_out={} store_gbps={gbps:.3}",
            slow.0, slow.1
        );
        slow.0
    }

    fn pin(cpu: usize) {
        let mut set = [0u8; 128];
        if cpu < 1024 {
            set[cpu / 8] |= 1u8 << (cpu % 8);
        }
        unsafe {
            sched_setaffinity(0, set.len(), set.as_ptr());
        }
    }

    fn current_cpu() -> i32 {
        unsafe { sched_getcpu() }
    }

    fn faults() -> (u64, u64) {
        let raw = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let rest = raw.split_once(')').map(|(_, r)| r).unwrap_or("");
        let bits: Vec<&str> = rest.split_whitespace().collect();
        let num = |i: usize| bits.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
        (num(7), num(9))
    }

    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
        fn sched_getcpu() -> i32;
    }
}

#[cfg(target_os = "linux")]
fn main() {
    linux::main();
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("scale_out pins threads with sched_setaffinity and runs only on Linux");
}
