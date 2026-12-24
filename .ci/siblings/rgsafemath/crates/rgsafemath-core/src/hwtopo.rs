// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Runtime CPU topology for tile dispatch.
//!
//! `libhwloc` is loaded with `dlopen` (no new crate dependency). Cache sizes
//! come from sysfs so the probe does not depend on the `hwloc_obj` layout,
//! which moves between hwloc 2.x releases. Object counts use the stable C
//! entry points `hwloc_get_type_depth` and `hwloc_get_nbobjs_by_depth`.
//! Enum values below were checked against hwloc 2.16 (`HWLOC_OBJ_CORE = 2`,
//! `HWLOC_OBJ_PU = 3`, `HWLOC_OBJ_L1CACHE = 4`, `HWLOC_OBJ_L2CACHE = 5`,
//! `HWLOC_OBJ_L3CACHE = 6`, `HWLOC_OBJ_NUMANODE = 13`).

use crate::tuned_profiles::{
    ARM_NEON_PROFILE, CpuTunedProfile, PORTABLE_PROFILE, X86_AVX2_PROFILE, ZEN5_AVX512_PROFILE,
};

/// Where [`HardwareTopology`] was filled from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TopologySource {
    /// `hwloc_topology_load` succeeded. Counts are hwloc's; sizes are sysfs
    /// when that tree is readable.
    Hwloc,
    /// Linux sysfs plus `std::thread::available_parallelism`.
    Sysfs,
    /// Constants baked in for `no_std` and for hosts with no probe.
    CompileTime,
}

/// One process-wide snapshot of the host CPU.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HardwareTopology {
    pub source: TopologySource,
    pub l1d_bytes: usize,
    pub l2_bytes: usize,
    pub l3_bytes: usize,
    pub physical_cores: usize,
    pub logical_cpus: usize,
    pub numa_nodes: usize,
    pub has_avx512f: bool,
    pub has_avx512vnni: bool,
    pub has_avx2: bool,
    pub has_fma: bool,
    pub has_neon: bool,
}

impl HardwareTopology {
    /// Topology implied by the features this binary was compiled with.
    pub const fn compile_time_default() -> Self {
        Self {
            source: TopologySource::CompileTime,
            l1d_bytes: 32 * 1024,
            l2_bytes: 256 * 1024,
            l3_bytes: 8 * 1024 * 1024,
            physical_cores: 1,
            logical_cpus: 1,
            numa_nodes: 1,
            has_avx512f: cfg!(target_feature = "avx512f"),
            has_avx512vnni: cfg!(target_feature = "avx512vnni"),
            has_avx2: cfg!(target_feature = "avx2"),
            has_fma: cfg!(target_feature = "fma"),
            has_neon: cfg!(target_feature = "neon"),
        }
    }

    /// Profile selected from the detected ISA, not from `-C target-cpu`.
    #[must_use]
    pub const fn runtime_cpu_profile(&self) -> CpuTunedProfile {
        if self.has_avx512f {
            ZEN5_AVX512_PROFILE
        } else if self.has_avx2 {
            X86_AVX2_PROFILE
        } else if self.has_neon {
            ARM_NEON_PROFILE
        } else {
            PORTABLE_PROFILE
        }
    }

    /// L2 capacity used as the working-set divisor. Never zero.
    #[must_use]
    pub const fn l2_bytes_nonzero(&self) -> usize {
        if self.l2_bytes == 0 { 1 } else { self.l2_bytes }
    }
}

#[cfg(feature = "std")]
impl HardwareTopology {
    /// Process-wide probe. The first call does the work; later calls reuse it.
    pub fn detect() -> &'static Self {
        static CACHE: std::sync::OnceLock<HardwareTopology> = std::sync::OnceLock::new();
        CACHE.get_or_init(probe)
    }
}

#[cfg(feature = "std")]
fn probe() -> HardwareTopology {
    let isa = runtime_isa();
    let mut topo = try_hwloc()
        .or_else(try_sysfs)
        .unwrap_or_else(HardwareTopology::compile_time_default);
    fill_holes_from_sysfs(&mut topo);
    if topo.l2_bytes == 0 {
        topo.l2_bytes = 256 * 1024;
    }
    if topo.physical_cores == 0 {
        topo.physical_cores = 1;
    }
    if topo.logical_cpus == 0 {
        topo.logical_cpus = 1;
    }
    if topo.numa_nodes == 0 {
        topo.numa_nodes = 1;
    }
    topo.has_avx512f = isa.0;
    topo.has_avx512vnni = isa.1;
    topo.has_avx2 = isa.2;
    topo.has_fma = isa.3;
    topo.has_neon = isa.4;
    topo
}

#[cfg(feature = "std")]
fn runtime_isa() -> (bool, bool, bool, bool, bool) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        (
            std::arch::is_x86_feature_detected!("avx512f"),
            std::arch::is_x86_feature_detected!("avx512vnni"),
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("fma"),
            false,
        )
    }
    #[cfg(target_arch = "aarch64")]
    {
        (
            false,
            false,
            false,
            false,
            std::arch::is_aarch64_feature_detected!("neon"),
        )
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        (false, false, false, false, false)
    }
}

#[cfg(all(feature = "std", unix))]
mod hwloc_dl {
    use super::HardwareTopology;
    use super::TopologySource;
    use core::ffi::{CStr, c_char, c_void};

    const OBJ_CORE: i32 = 2;
    const OBJ_PU: i32 = 3;
    const OBJ_L1: i32 = 4;
    const OBJ_L2: i32 = 5;
    const OBJ_L3: i32 = 6;
    const OBJ_NUMA: i32 = 13;
    const RTLD_NOW: i32 = 2;

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    type InitFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
    type SetFlagsFn = unsafe extern "C" fn(*mut c_void, core::ffi::c_ulong) -> i32;
    type LoadFn = unsafe extern "C" fn(*mut c_void) -> i32;
    type DestroyFn = unsafe extern "C" fn(*mut c_void);
    /// `HWLOC_TOPOLOGY_FLAG_INCLUDE_DISALLOWED`. Shows the whole chip inside a cpuset.
    const FLAG_INCLUDE_DISALLOWED: core::ffi::c_ulong = 1;
    type DepthFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
    type CountFn = unsafe extern "C" fn(*mut c_void, i32) -> u32;

    unsafe fn load_fn<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        const {
            assert!(core::mem::size_of::<T>() == core::mem::size_of::<*mut c_void>());
        }
        let sym = unsafe { dlsym(handle, name.as_ptr()) };
        if sym.is_null() {
            None
        } else {
            Some(unsafe { core::mem::transmute_copy(&sym) })
        }
    }

    pub(super) fn try_hwloc() -> Option<HardwareTopology> {
        let handle = unsafe { dlopen(c"libhwloc.so.15".as_ptr(), RTLD_NOW) };
        let handle = if handle.is_null() {
            unsafe { dlopen(c"libhwloc.so".as_ptr(), RTLD_NOW) }
        } else {
            handle
        };
        if handle.is_null() {
            return None;
        }
        let loaded = unsafe { probe_handle(handle) };
        unsafe {
            dlclose(handle);
        }
        loaded
    }

    unsafe fn probe_handle(handle: *mut c_void) -> Option<HardwareTopology> {
        type ApiFn = unsafe extern "C" fn() -> u32;
        let api_version: ApiFn = unsafe { load_fn(handle, c"hwloc_get_api_version")? };
        // Object-type numbers below are the hwloc 2.x enum. 1.x numbers differ
        // (HWLOC_OBJ_CORE is 5 there), so a major version other than 2 is unusable.
        let version = unsafe { api_version() };
        if version >> 16 != 2 {
            return None;
        }
        let init: InitFn = unsafe { load_fn(handle, c"hwloc_topology_init")? };
        let load: LoadFn = unsafe { load_fn(handle, c"hwloc_topology_load")? };
        let destroy: DestroyFn = unsafe { load_fn(handle, c"hwloc_topology_destroy")? };
        let depth_of: DepthFn = unsafe { load_fn(handle, c"hwloc_get_type_depth")? };
        let count_at: CountFn = unsafe { load_fn(handle, c"hwloc_get_nbobjs_by_depth")? };

        let mut topo: *mut c_void = core::ptr::null_mut();
        if unsafe { init(&mut topo) } != 0 || topo.is_null() {
            return None;
        }
        if let Some(set_flags) =
            unsafe { load_fn::<SetFlagsFn>(handle, c"hwloc_topology_set_flags") }
        {
            unsafe {
                set_flags(topo, FLAG_INCLUDE_DISALLOWED);
            }
        }
        if unsafe { load(topo) } != 0 {
            unsafe { destroy(topo) };
            return None;
        }
        let cores = level_count(topo, depth_of, count_at, OBJ_CORE);
        let pus = level_count(topo, depth_of, count_at, OBJ_PU);
        let numa = level_count(topo, depth_of, count_at, OBJ_NUMA);
        let l1_n = level_count(topo, depth_of, count_at, OBJ_L1);
        let l2_n = level_count(topo, depth_of, count_at, OBJ_L2);
        let l3_n = level_count(topo, depth_of, count_at, OBJ_L3);
        unsafe { destroy(topo) };
        if cores == 0 && pus == 0 {
            return None;
        }
        // Cache object counts only prove the load. Sizes come from sysfs so
        // this probe does not dereference hwloc_obj (its layout moves in 2.x).
        if l1_n == 0 && l2_n == 0 && l3_n == 0 && cores == 0 {
            return None;
        }
        Some(HardwareTopology {
            source: TopologySource::Hwloc,
            l1d_bytes: 0,
            l2_bytes: 0,
            l3_bytes: 0,
            physical_cores: cores,
            logical_cpus: pus,
            numa_nodes: numa,
            has_avx512f: false,
            has_avx512vnni: false,
            has_avx2: false,
            has_fma: false,
            has_neon: false,
        })
    }

    fn level_count(
        topo: *mut c_void,
        depth_of: DepthFn,
        count_at: CountFn,
        obj_type: i32,
    ) -> usize {
        // -1 unknown, -2 multiple. NUMA's virtual depth is -3 and is valid.
        let depth = unsafe { depth_of(topo, obj_type) };
        if depth == -1 || depth == -2 {
            return 0;
        }
        unsafe { count_at(topo, depth) as usize }
    }
}

#[cfg(all(feature = "std", unix))]
fn try_hwloc() -> Option<HardwareTopology> {
    hwloc_dl::try_hwloc()
}

#[cfg(all(feature = "std", not(unix)))]
fn try_hwloc() -> Option<HardwareTopology> {
    None
}

#[cfg(feature = "std")]
fn try_sysfs() -> Option<HardwareTopology> {
    #[cfg(target_os = "linux")]
    {
        sysfs_linux()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(all(feature = "std", target_os = "linux"))]
fn sysfs_linux() -> Option<HardwareTopology> {
    let cpu_root = std::path::Path::new("/sys/devices/system/cpu");
    let rd = std::fs::read_dir(cpu_root).ok()?;
    let mut cores = std::collections::BTreeSet::new();
    let mut logical = 0usize;
    for ent in rd.flatten() {
        let name = ent.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !is_cpu_dir(name) {
            continue;
        }
        logical += 1;
        let topo = ent.path().join("topology");
        let pkg = read_usize(&topo.join("physical_package_id")).unwrap_or(0);
        let core = read_usize(&topo.join("core_id")).unwrap_or(0);
        cores.insert((pkg, core));
    }
    if logical == 0 {
        logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
    }
    if logical == 0 {
        return None;
    }
    let (l1, l2, l3) = sysfs_caches();
    Some(HardwareTopology {
        source: TopologySource::Sysfs,
        l1d_bytes: l1,
        l2_bytes: l2,
        l3_bytes: l3,
        physical_cores: cores.len().max(1),
        logical_cpus: logical,
        numa_nodes: sysfs_numa(),
        has_avx512f: false,
        has_avx512vnni: false,
        has_avx2: false,
        has_fma: false,
        has_neon: false,
    })
}

#[cfg(all(feature = "std", target_os = "linux"))]
fn is_cpu_dir(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("cpu") else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit())
}

#[cfg(all(feature = "std", target_os = "linux"))]
fn fill_holes_from_sysfs(topo: &mut HardwareTopology) {
    let Some(sys) = sysfs_linux() else {
        return;
    };
    if topo.l1d_bytes == 0 {
        topo.l1d_bytes = sys.l1d_bytes;
    }
    if topo.l2_bytes == 0 {
        topo.l2_bytes = sys.l2_bytes;
    }
    if topo.l3_bytes == 0 {
        topo.l3_bytes = sys.l3_bytes;
    }
    if topo.physical_cores == 0 {
        topo.physical_cores = sys.physical_cores;
    }
    if topo.logical_cpus == 0 {
        topo.logical_cpus = sys.logical_cpus;
    }
    if topo.numa_nodes == 0 {
        topo.numa_nodes = sys.numa_nodes;
    }
}

#[cfg(all(feature = "std", not(target_os = "linux")))]
fn fill_holes_from_sysfs(_topo: &mut HardwareTopology) {}

#[cfg(all(feature = "std", target_os = "linux"))]
fn sysfs_caches() -> (usize, usize, usize) {
    let base = std::path::Path::new("/sys/devices/system/cpu/cpu0/cache");
    let Ok(rd) = std::fs::read_dir(base) else {
        return (0, 0, 0);
    };
    let mut l1 = 0usize;
    let mut l2 = 0usize;
    let mut l3 = 0usize;
    for ent in rd.flatten() {
        let path = ent.path();
        let level = read_trimmed(&path.join("level")).and_then(|s| s.parse::<u32>().ok());
        let kind = read_trimmed(&path.join("type")).unwrap_or_default();
        let size = read_trimmed(&path.join("size"))
            .as_deref()
            .and_then(parse_cache_size)
            .unwrap_or(0);
        if size == 0 || (kind != "Data" && kind != "Unified") {
            continue;
        }
        match level {
            Some(1) if l1 == 0 => l1 = size,
            Some(2) if l2 == 0 => l2 = size,
            Some(3) if l3 == 0 => l3 = size,
            _ => {}
        }
    }
    (l1, l2, l3)
}

#[cfg(all(feature = "std", target_os = "linux"))]
fn sysfs_numa() -> usize {
    let Ok(rd) = std::fs::read_dir("/sys/devices/system/node") else {
        return 1;
    };
    let n = rd
        .flatten()
        .filter(|ent| {
            ent.file_name().to_str().is_some_and(|name| {
                name.strip_prefix("node").is_some_and(|rest| {
                    !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit())
                })
            })
        })
        .count();
    n.max(1)
}

#[cfg(all(feature = "std", target_os = "linux"))]
fn read_trimmed(path: &std::path::Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|text| text.trim().to_string())
}

#[cfg(all(feature = "std", target_os = "linux"))]
fn read_usize(path: &std::path::Path) -> Option<usize> {
    read_trimmed(path)?.parse().ok()
}

#[cfg(all(feature = "std", target_os = "linux"))]
fn parse_cache_size(text: &str) -> Option<usize> {
    let text = text.trim();
    let (digits, mult) = if let Some(rest) = text.strip_suffix(['K', 'k']) {
        (rest, 1024usize)
    } else if let Some(rest) = text.strip_suffix(['M', 'm']) {
        (rest, 1024 * 1024)
    } else if let Some(rest) = text.strip_suffix(['G', 'g']) {
        (rest, 1024 * 1024 * 1024)
    } else {
        (text, 1usize)
    };
    let n: usize = digits.trim().parse().ok()?;
    Some(n.saturating_mul(mult))
}

#[cfg(test)]
mod tests {
    use super::{HardwareTopology, TopologySource};

    #[test]
    fn compile_time_default_is_marked_and_has_an_l2() {
        let topo = HardwareTopology::compile_time_default();
        assert_eq!(topo.source, TopologySource::CompileTime);
        assert!(topo.l2_bytes > 0);
        assert!(topo.l2_bytes_nonzero() > 0);
        let profile = topo.runtime_cpu_profile();
        assert!(profile.dot2_unroll_lanes >= 4);
    }

    #[cfg(feature = "std")]
    #[test]
    fn detect_reports_hwloc_on_linux_with_libhwloc() {
        let topo = HardwareTopology::detect();
        let require_hwloc = std::env::var("RGSAFEMATH_REQUIRE_HWLOC").is_ok_and(|v| v == "1");
        if require_hwloc || super::try_hwloc().is_some() {
            assert_eq!(
                topo.source,
                TopologySource::Hwloc,
                "source {:?} l1 {} l2 {} l3 {} cores {} cpus {} numa {}",
                topo.source,
                topo.l1d_bytes,
                topo.l2_bytes,
                topo.l3_bytes,
                topo.physical_cores,
                topo.logical_cpus,
                topo.numa_nodes
            );
        } else {
            #[cfg(target_os = "linux")]
            assert_eq!(
                topo.source,
                TopologySource::Sysfs,
                "expected Sysfs fallback when libhwloc is absent: {topo:?}"
            );
        }
        assert!(topo.l1d_bytes >= 4 * 1024, "l1 {}", topo.l1d_bytes);
        assert!(topo.l2_bytes >= topo.l1d_bytes, "l2 {}", topo.l2_bytes);
        assert!(topo.l3_bytes >= topo.l2_bytes, "l3 {}", topo.l3_bytes);
        assert!(topo.physical_cores >= 1);
        assert!(topo.logical_cpus >= topo.physical_cores);
        assert!(topo.numa_nodes >= 1);
        assert_eq!(HardwareTopology::detect().l2_bytes, topo.l2_bytes);
        eprintln!("{topo:?}");
    }
}
