//! CUDA toolchain glue: arch resolution, the nvcc include/define flag set, and
//! compile/link invocations. Same arch convention as the pil2-stark build
//! (`auto` / `major` / explicit list); the objects the autotuner compiles are
//! exactly what the final `.so` links.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

const MAJOR_ARCHS: &[u32] = &[80, 86, 89, 90, 100, 120];

/// nvcc rejected a generated TU. Never a skip: the run fails with the full log.
#[derive(Debug)]
pub struct CompileFailed(pub String);

impl std::fmt::Display for CompileFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CompileFailed {}

/// The `-I` search path, in order: the work dir (gen_common.cuh), sppark/blst, then every
/// directory under `src` like the Makefile's `find src -type d`, then the system dirs.
pub(crate) fn include_path(stark_dir: &Path, work_dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![work_dir.to_path_buf()];
    out.extend(
        ["external/sppark/ff", "external/sppark", "external/sppark/util", "external/sppark/ec", "external/blst/src"]
            .map(|d| stark_dir.join(d)),
    );
    let mut dirs = Vec::new();
    let mut stack = vec![stark_dir.join("src")];
    while let Some(dir) = stack.pop() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            stack.extend(entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
        }
        dirs.push(dir);
    }
    dirs.sort();
    out.extend(dirs);
    out.extend(["/usr/include", "/usr/local/include", "/usr/lib/x86_64-linux-gnu/openmpi/include"].map(PathBuf::from));
    out
}

#[derive(Clone)]
pub struct Toolchain {
    pub arch_list: Vec<u32>,
    /// `-gencode …` flags (one pair per arch + forward-PTX), used by both compile and link.
    gencode: Vec<String>,
    /// Compile flags after `nvcc -c`: -Xcompiler/-std/-O3 + gencode + defines + includes.
    compile_flags: Vec<String>,
}

/// Path of a CUDA binary: PATH first, then $CUDA_HOME/bin, then /usr/local/cuda/bin.
/// A bare name only works when the CUDA bin dir is on PATH, which a plain shell
/// often lacks -- the generator then failed before compiling anything.
pub fn cuda_bin(name: &str) -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let p = dir.join(name);
            if p.is_file() {
                return p;
            }
        }
    }
    if let Ok(home) = std::env::var("CUDA_HOME") {
        let p = std::path::Path::new(&home).join("bin").join(name);
        if p.is_file() {
            return p;
        }
    }
    let p = std::path::Path::new("/usr/local/cuda/bin").join(name);
    if p.is_file() {
        return p;
    }
    name.into()
}

/// Is `nvcc` resolvable the way the generator resolves it (PATH, then
/// `$CUDA_HOME/bin`, then `/usr/local/cuda/bin`)? The gate callers use before
/// requesting codegen, so it cannot disagree with what `Toolchain` would find.
pub fn nvcc_present() -> bool {
    cuda_bin("nvcc").is_file()
}

/// Host GPU compute capability as an arch number (e.g. 120). Tries
/// `__nvcc_device_query` resolved like every other CUDA tool (`cuda_bin`), then
/// `nvidia-smi --query-gpu=compute_cap` ("12.0" -> 120). A bare
/// `__nvcc_device_query` needs /usr/local/cuda/bin on PATH, which a plain
/// shell often lacks -- that silently built all six major archs.
fn detect_host_arch() -> Option<u32> {
    let digits = |txt: &str| -> Option<u32> {
        let d: String = txt.lines().next().unwrap_or("").chars().filter(|c| c.is_ascii_digit()).collect();
        d.parse::<u32>().ok().filter(|a| (50..2000).contains(a))
    };
    if let Ok(out) = Command::new(cuda_bin("__nvcc_device_query")).output() {
        if out.status.success() {
            if let Some(a) = digits(&String::from_utf8_lossy(&out.stdout)) {
                return Some(a);
            }
        }
    }
    if let Ok(out) = Command::new("nvidia-smi").args(["--query-gpu=compute_cap", "--format=csv,noheader"]).output() {
        if out.status.success() {
            // "12.0" -> 120, "8.9" -> 89
            let first = String::from_utf8_lossy(&out.stdout).lines().next().unwrap_or("").trim().to_string();
            let mut it = first.split('.');
            if let (Some(maj), Some(min)) = (it.next(), it.next()) {
                if let (Ok(m), Ok(n)) = (maj.parse::<u32>(), min.parse::<u32>()) {
                    return Some(m * 10 + n);
                }
            }
        }
    }
    None
}

/// Resolve the requested arch spec into a sorted, de-duplicated arch list.
/// `auto` (or empty) detects the host GPU and falls back to `major`.
fn resolve_archs(archspec: &str) -> Vec<u32> {
    let spec = archspec.trim().to_lowercase();
    if spec == "major" {
        return MAJOR_ARCHS.to_vec();
    }
    if spec.is_empty() || spec == "auto" {
        if let Some(a) = detect_host_arch() {
            eprintln!("[exps-codegen] auto-detected host GPU arch: sm_{a}");
            return vec![a];
        }
        eprintln!("[exps-codegen] arch auto-detect failed -> building 'major': {MAJOR_ARCHS:?}");
        return MAJOR_ARCHS.to_vec();
    }
    // explicit list: "89,120" / "sm_120" / "120"
    let mut archs: Vec<u32> = spec.replace("sm_", "").split(',').filter_map(|s| s.trim().parse::<u32>().ok()).collect();
    archs.sort_unstable();
    archs.dedup();
    archs
}

impl Toolchain {
    pub fn new(stark_src: Option<PathBuf>, archspec: &str, work_dir: &Path) -> Result<Self> {
        // Default to the tree carried by `proofman-starks-src` — this workspace's
        // `pil2-stark/` under a path dependency, the registry checkout for a
        // published consumer. nvcc only reads headers from it, so the read-only
        // registry copy is used in place (no mirroring, unlike starks-lib-c).
        let stark_dir = stark_src.unwrap_or_else(proofman_starks_src::source_dir);
        let stark_dir = stark_dir.canonicalize().unwrap_or(stark_dir);
        if !stark_dir.join("src").is_dir() {
            bail!("pil2-stark source not found at {} (pass --stark-src)", stark_dir.display());
        }
        // Every path reads `cuobjdump -res-usage`: the chunk autotuners gate on STACK=0 and the
        // post-link audit proves no kernel keeps local memory. Fail here, not after nvcc has run.
        if !cuda_bin("cuobjdump").is_file() {
            bail!("cuobjdump not found (PATH, $CUDA_HOME/bin, /usr/local/cuda/bin); install the CUDA binutils");
        }

        let arch_list = resolve_archs(archspec);
        if arch_list.is_empty() {
            bail!("no valid CUDA archs in spec '{archspec}'");
        }

        // gencode: SASS for every arch + PTX for the newest arch of each Blackwell
        // lineage (sm_100-11x datacenter vs the rest) for forward compatibility.
        let mut gencode: Vec<String> = Vec::new();
        for a in &arch_list {
            gencode.push("-gencode".into());
            gencode.push(format!("arch=compute_{a},code=sm_{a}"));
        }
        // Blackwell datacenter lineage = arch whose decimal starts with 10 or 11 (e.g. 100, 110).
        let is_dc = |a: &u32| {
            let s = a.to_string();
            s.starts_with("10") || s.starts_with("11")
        };
        let ptx_dc = arch_list.iter().filter(|a| is_dc(a)).max().copied();
        let ptx_rest = arch_list.iter().filter(|a| !is_dc(a)).max().copied();
        for p in [ptx_dc, ptx_rest].into_iter().flatten() {
            gencode.push("-gencode".into());
            gencode.push(format!("arch=compute_{p},code=compute_{p}"));
        }

        let mut incs: Vec<String> =
            include_path(&stark_dir, work_dir).iter().map(|d| format!("-I{}", d.display())).collect();

        let defs: Vec<String> = [
            "-D__USE_CUDA__",
            "-DGL64_PARTIALLY_REDUCED",
            "-D__AVX2__",
            "-D__USE_ASSEMBLY__",
            "-D__ADX__",
            "-DFEATURE_BN254",
            "-DUSE_CUDA_GRAPH",
            "-DOMPI_SKIP_MPICXX",
            "-DMPICH_SKIP_MPICXX",
            "-D__USE_MPI_RMA__",
            "--diag-suppress",
            "114",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();

        let mut compile_flags: Vec<String> = ["-Xcompiler", "-fPIC", "-Xcompiler", "-mavx2", "-std=c++17", "-O3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        compile_flags.extend(gencode.iter().cloned());
        compile_flags.extend(defs);
        compile_flags.append(&mut incs);

        Ok(Toolchain { arch_list, gencode, compile_flags })
    }

    /// This toolchain building pilfflonk's device headers for `curve`: its defines in place of BN254's.
    pub fn with_curve(&self, curve: crate::field::Curve) -> Toolchain {
        let mut tc = self.clone();
        tc.compile_flags.retain(|f| f != "-DFEATURE_BN254");
        tc.compile_flags.extend(curve.nvcc_defines().iter().map(|d| d.to_string()));
        tc
    }

    pub fn arch_summary(&self) -> String {
        self.arch_list.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(" ")
    }

    /// Compile one TU to an object. `extra_inc` (the autotuner probe dir) is
    /// searched in addition to the standard includes. A rejected TU is a
    /// generator or toolchain bug: `CompileFailed` with nvcc's full log.
    pub fn compile_tu(&self, cuf: &Path, obj: &Path, extra_inc: Option<&Path>) -> Result<()> {
        let mut cmd = Command::new(cuda_bin("nvcc"));
        cmd.arg("-c").args(&self.compile_flags).arg(cuf).arg("-o").arg(obj);
        if let Some(inc) = extra_inc {
            cmd.arg(format!("-I{}", inc.display()));
        }
        let out = cmd.output().context("failed to spawn nvcc")?;
        if !out.status.success() {
            return Err(CompileFailed(format!(
                "nvcc failed for {}:\n{}",
                cuf.display(),
                String::from_utf8_lossy(&out.stderr)
            ))
            .into());
        }
        Ok(())
    }

    /// Link pre-compiled objects into a shared library (uses only gencode).
    pub fn link_objs(&self, objs: &[PathBuf], dest: &Path) -> Result<()> {
        let out = Command::new(cuda_bin("nvcc"))
            .arg("-shared")
            .args(&self.gencode)
            .args(objs)
            .args(LINK_FLAGS)
            .arg(dest)
            .output()
            .context("failed to spawn nvcc (link)")?;
        if !out.status.success() {
            bail!("link {} failed:\n{}", dest.display(), String::from_utf8_lossy(&out.stderr));
        }
        Ok(())
    }

    /// Compile sources and link them into a shared library in one nvcc call
    /// (the no-autotune fallback, where no objects were kept).
    pub fn compile_link_cus(&self, cus: &[PathBuf], dest: &Path) -> Result<()> {
        let out = Command::new(cuda_bin("nvcc"))
            .arg("-shared")
            .args(&self.compile_flags)
            .args(cus)
            .args(LINK_FLAGS)
            .arg(dest)
            .output()
            .context("failed to spawn nvcc (compile+link)")?;
        if !out.status.success() {
            bail!("compile+link {} failed:\n{}", dest.display(), String::from_utf8_lossy(&out.stderr));
        }
        Ok(())
    }
}

/// Trailing link flags shared by both link paths, ending in `-o` so the caller
/// appends the destination. `-cudart static` embeds the CUDA runtime so the
/// `.so` carries no `libcudart.so.<major>` dependency and loads regardless of
/// the host's CUDA toolkit major, fixing `dlopen failed: libcudart.so.N`
/// errors. `--strip-all` offsets the ~700KB the static runtime adds.
const LINK_FLAGS: &[&str] = &["-cudart", "static", "-Xlinker", "--strip-all", "-o"];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeSet, HashSet};

    /// Every quoted `#include` reachable from what a generated TU includes resolves against
    /// `include_path` (all `#if` branches taken): a missing `-I` fails here, without nvcc.
    #[test]
    fn generated_tu_includes_resolve() {
        let stark_dir = proofman_starks_src::source_dir();
        let work = std::env::temp_dir();
        let path = include_path(&stark_dir, &work);
        let quoted = |text: &str| -> Vec<String> {
            text.lines()
                .filter_map(|l| l.trim_start().strip_prefix('#'))
                .filter_map(|l| l.trim_start().strip_prefix("include"))
                .filter_map(|l| l.trim().strip_prefix('"').and_then(|r| r.split('"').next()).map(str::to_string))
                .collect()
        };
        let mut seen: HashSet<PathBuf> = HashSet::new();
        let mut missing: BTreeSet<String> = BTreeSet::new();
        let mut stack: Vec<(Option<PathBuf>, String)> = [crate::emit::COMMON_CUH, crate::pilfflonk::HEADER]
            .iter()
            .flat_map(|t| quoted(t))
            .filter(|inc| inc != "gen_common.cuh")
            .map(|inc| (None, inc))
            .collect();
        while let Some((from, inc)) = stack.pop() {
            let local = from.as_ref().and_then(|f| f.parent()).map(|d| d.join(&inc));
            let Some(hit) = local.into_iter().chain(path.iter().map(|d| d.join(&inc))).find(|p| p.is_file()) else {
                missing.insert(format!(
                    "{inc} (from {})",
                    from.map_or("generated TU".into(), |f| f.display().to_string())
                ));
                continue;
            };
            let hit = hit.canonicalize().unwrap();
            if seen.insert(hit.clone()) {
                let text = std::fs::read_to_string(&hit).unwrap();
                stack.extend(quoted(&text).into_iter().map(|i| (Some(hit.clone()), i)));
            }
        }
        assert!(seen.len() > 20, "closure suspiciously small: {}", seen.len());
        assert!(missing.is_empty(), "unresolved includes:\n{}", missing.into_iter().collect::<Vec<_>>().join("\n"));
    }
}
