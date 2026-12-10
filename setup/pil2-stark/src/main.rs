use clap::{Parser, Subcommand};
use pil2_stark_setup::commands::compile_pil::{self as compile_pil_cmd, CompilePilOptions};
use pil2_stark_setup::commands::gen_exps::{run_gen_exps, GenExpsOptions};
use pil2_stark_setup::commands::rebuild_witness::{self as rebuild_witness_cmd, RebuildWitnessOptions};
use pil2_stark_setup::commands::setup::{self, SetupOptions};
use pil2_stark_setup::commands::stats::{self as stats_cmd, StatsOptions};
use pil2_stark_setup::commands::setup_compressed_final::{self as compressed_final_cmd, SetupCompressedFinalOptions};
use pil2_stark_setup::commands::setup_recursivef::{self as recursivef_cmd, SetupRecursivefOptions};
use pil2_stark_setup::commands::setup_recursive_test::{self as recursive_test_cmd, SetupRecursiveTestOptions};
use pil2_stark_setup::commands::setup_snark::{self as snark_cmd, SetupSnarkOptions};
use pilfflonk_setup::command::{DEFAULT_EXTRA_MULS, DEFAULT_MAX_CONSTRAINT_DEGREE, DEFAULT_MAX_Q_DEGREE};
use pilfflonk_setup::solidity::export_verifier_sol;
use pilfflonk_setup::{run_setup_pilfflonk, run_setup_pilfflonk_with_fixed_dir, SetupPilfflonkOptions};

// Uses the default system allocator (glibc malloc). After each AIR,
// setup_cmd calls malloc_trim(0) to return freed pages to the OS and
// keep peak RSS bounded across the AIR sequence.

#[derive(Parser)]
#[command(name = "proofman-setup", about = "Proving key setup")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run non-recursive (and optionally recursive) setup for all AIRs.
    Setup(SetupArgs),
    /// Compute per-AIR statistics (constraints, intermediate polynomials, etc.).
    Stats(StatsArgs),
    /// Generate final SNARK setup (recursivef + pilfflonk final by default, or plonk/fflonk).
    SetupSnark(SetupSnarkArgs),
    /// Set up a BN128 pilout for the pilfflonk backend (one AIR, one instance): write its
    /// provingKey/.
    SetupPilfflonk(SetupPilfflonkArgs),
    /// Write the Solidity verifier of an existing pilfflonk vkey (pilfflonk.vkey.json), as
    /// `setup-pilfflonk --solidity` writes it with the key.
    PilfflonkSolidity(PilfflonkSolidityArgs),
    /// Run only the `vadcop_final_compressed` stage on top of an existing
    /// provingKey/<name>/vadcop_final/. Useful for iterating on this stage.
    SetupCompressedFinal(SetupCompressedFinalArgs),
    /// Set up the recursivef of a blake3 proving key (a Goldilocks STARK that verifies one
    /// vadcop_final proof) in provingKeySnark/recursivef/, which proofman proves before a blake3 key's final SNARK.
    /// setup-snark runs it, at its defaults, on a blake3 key that has none.
    SetupRecursivef(SetupRecursivefArgs),
    /// Set up a test recursive circuit from a user-provided circom file.
    SetupRecursiveTest(SetupRecursiveTestArgs),
    /// Rebuild every witness library (.so/.dylib) in an existing provingKey
    /// without re-running the full setup pipeline.
    RebuildWitnessLibs(RebuildWitnessArgs),
    /// Compile a `.pil` source into a `.pilout` via the JS pil2-compiler.
    CompilePil(CompilePilArgs),
    /// Generate + compile per-AIR Q-expression CUDA kernels (.exps.so) for an
    /// existing provingKey, without re-running setup. No-op if nvcc is absent.
    GenExps(GenExpsArgs),
}

#[derive(Parser)]
struct SetupArgs {
    /// Path to compiled .pilout file
    #[arg(short = 'a', long)]
    airout: String,

    /// Build output directory
    #[arg(short = 'b', long)]
    build_dir: String,

    /// Directory containing fixed column files
    #[arg(short = 'u', long)]
    fixed_dir: Option<String>,

    /// Enable recursive/aggregation setup
    #[arg(short = 'r', long)]
    recursive: bool,

    /// Path to starkstructs.json settings (default to a STARK with FRI-based configuration)
    #[arg(short = 's', long)]
    stark_structs: Option<String>,

    /// Max concurrent recursive1 air pipelines (default: min(2, num_cpus)).
    /// Each slot runs one circom compile + pil2com and uses ~1-4 GB peak RAM.
    /// Size by available RAM: set to floor(available_GB / per_air_peak_GB).
    #[arg(long, env = "RECURSIVE_JOBS")]
    recursive_jobs: Option<usize>,

    /// Max concurrent AIRs during non-recursive setup (default: min(4, num_cpus)).
    /// Each slot runs pil_info + file I/O and uses ~64 MB stack + working set.
    /// Size by available RAM.
    #[arg(long, env = "SETUP_JOBS")]
    setup_jobs: Option<usize>,

    /// Output file for per-AIR stats (same format as `stats` subcommand).
    /// If omitted, no stats file is written.
    #[arg(short = 'o', long)]
    output: Option<String>,

    /// Hash family: blake3. Poseidon1 and Poseidon2 are deprecated and refused.
    #[arg(long, default_value = proofman_common::hash_family::DEFAULT_HASH_ID)]
    hash: String,

    /// Proofs each recursive2 circuit aggregates: 2, 3 or 4. Defaults per hash family --
    /// 2 for blake3, 3 for poseidon -- see hash_family::default_aggregation_arity.
    #[arg(long)]
    agg_arity: Option<usize>,

    /// Pin every recursive air to 2^N rows instead of letting each size itself to its own gate
    /// count. The recursion fixpoint needs recursive1 and recursive2 to be the same size anyway,
    /// so the derived sizes are only ever a lower bound on what the pipeline can use. Setup fails,
    /// naming the air and both sizes, if any air needs more than N -- a pinned size that does not
    /// fit is a wrong answer, not something to silently round up.
    #[arg(long, env = "RECURSIVE_N_BITS")]
    recursive_n_bits: Option<usize>,

    /// Build the `vadcop_final_compressed` stage. Defaults per hash family: on for poseidon, off
    /// for blake3, where it measured a 2% smaller proof for a whole extra recursion layer. A key
    /// built without it can gain it later with `setup-compressed-final`.
    #[arg(long)]
    compressed_final: Option<bool>,

    /// Label written as `setupVersion` in pilout.globalInfo.json so a consumer can refuse a key
    /// that does not match the one it was built for. Omitted from the file when not given.
    #[arg(long)]
    setup_version: Option<String>,

    /// Generate + compile per-AIR Q-expression CUDA kernels (.exps.so) at the end
    /// of setup. No-op if nvcc is not on PATH.
    #[arg(long, default_value_t = false)]
    gen_exps: bool,

    /// CUDA arch spec for --gen-exps: auto | major | "89,120" | sm_120.
    #[arg(long, default_value = "auto")]
    exps_arch: String,

    /// Skip an AIR whose Q has more than N ops (stays on the interpreter).
    #[arg(long, default_value_t = 60000)]
    exps_cap: usize,

    /// Fixed ops/chunk for every AIR; omit to auto-tune the largest no-spill size.
    #[arg(long)]
    exps_chunk: Option<usize>,

    /// pil2-stark source root for the nvcc includes (default: resolved automatically).
    #[arg(long)]
    exps_stark_src: Option<String>,
}

#[derive(Parser)]
struct StatsArgs {
    /// Path to compiled .pilout file
    #[arg(
        short = 'a',
        long,
        required_unless_present = "proving_key",
        conflicts_with = "proving_key",
        default_value = ""
    )]
    airout: String,

    /// A built proving key to read as-built circuit stats from (uses the key's own hash
    /// family and the solved query counts, and can include the recursion circuits).
    #[arg(short = 'k', long)]
    proving_key: Option<String>,

    /// Include the recursion circuits (compressor/recursive/final) of the proving key.
    #[arg(long, requires = "proving_key")]
    aggregation: bool,

    /// Hash family the setup will use; determines tree/transcript geometry.
    /// Poseidon1 and Poseidon2 are deprecated and refused.
    #[arg(long, default_value = proofman_common::hash_family::DEFAULT_HASH_ID)]
    hash: String,

    /// Output file for detailed stats (default: tmp/stats.txt)
    #[arg(short = 'o', long)]
    output: Option<String>,

    /// Path to starkstructs.json settings (default to a STARK with FRI-based configuration)
    #[arg(short = 's', long)]
    starkstructs: Option<String>,

    /// Filter by airgroup names (repeat for multiple)
    #[arg(short = 'g', long = "airgroups", num_args = 1..)]
    airgroups: Vec<String>,

    /// Filter by air names (repeat for multiple)
    #[arg(short = 'i', long = "airs", num_args = 1..)]
    airs: Vec<String>,

    /// Show intermediate polynomial details per stage
    #[arg(short = 'm', long)]
    impols: bool,

    /// Lanes the blake3 recursion is built at; only affects needsCompressor.
    #[arg(long)]
    blake3_lanes: Option<usize>,
}

#[derive(Parser)]
struct SetupSnarkArgs {
    /// Build directory (must already contain provingKey/ from a previous setup run)
    #[arg(short = 'b', long)]
    build_dir: String,

    /// Powers-of-tau (.ptau) file for the final SNARK's setup. pilfflonk reads only its powers
    /// [τ^i]₁ and [τ]₂, and needs as many [τ^i]₁ as its layout's largest degree
    #[arg(long)]
    powers_of_tau: Option<String>,

    /// Final SNARK type: pilfflonk (default), plonk or fflonk. PLONK and FFLONK take a key of a
    /// poseidon family only (setup --hash Poseidon1 or Poseidon2)
    #[arg(long, default_value = "pilfflonk")]
    final_snark: String,

    /// Path to publics hash info JSON (optional)
    #[arg(long)]
    publics_info: Option<String>,

    /// Only generate the recursivef step; skip the final SNARK
    #[arg(long)]
    only_recursive_final: bool,

    /// pilfflonk: the extra scalar multiplications of its grouping, instead of the wrap family's
    #[arg(long)]
    extra_muls: Option<u64>,

    /// CUDA arch spec of the Q kernels (.exps.so), pilfflonk's wrap's and a blake3 key's recursivef's
    /// when setup-snark sets it up: auto | major | "89,120" | sm_120. No kernel without nvcc.
    #[arg(long, default_value = "major")]
    exps_arch: String,

    /// What the generated verifier contract's VERSION() returns (default: this tool's version)
    #[arg(long)]
    contract_version: Option<String>,
}

#[derive(Parser)]
struct SetupPilfflonkArgs {
    /// Path to the compiled .pilout file, over BN128
    #[arg(short = 'a', long)]
    airout: String,

    /// Build output directory: the provingKey/ goes in it
    #[arg(short = 'b', long)]
    build_dir: String,

    /// Powers-of-tau (.ptau) file, as snarkjs writes it. Only its powers [τ^i]₁ and [τ]₂ are
    /// read; it need not be prepared for phase 2
    #[arg(long)]
    powers_of_tau: String,

    /// Largest constraint degree the intermediate-polynomial search tries, from 2
    #[arg(long, default_value_t = DEFAULT_MAX_CONSTRAINT_DEGREE)]
    max_constraint_degree: u64,

    /// Extra scalar multiplications the fflonk grouping may spend to split its groups
    #[arg(long, default_value_t = DEFAULT_EXTRA_MULS)]
    extra_muls: u64,

    /// Split Q into pieces of this degree; 0 does not split it
    #[arg(long, default_value_t = DEFAULT_MAX_Q_DEGREE)]
    max_q_degree: u64,

    /// Pack no polynomials together: k = 1 in every f (for tests)
    #[arg(long)]
    no_packing: bool,

    /// Also write the Solidity verifier of the vkey, pilfflonk.verifier.sol, next to it
    #[arg(long)]
    solidity: bool,

    /// Directory of the fixed files compile-pil writes with --fixed-to-file (<air>.fixed): the fixed
    /// columns are read from them instead of from the pilout
    #[arg(short = 'u', long = "fixed-dir")]
    fixed_dir: Option<String>,
}

#[derive(Parser)]
struct PilfflonkSolidityArgs {
    /// The pilfflonk vkey, pilfflonk.vkey.json
    #[arg(short = 'k', long)]
    vkey: String,

    /// The Solidity file to write
    #[arg(short = 'o', long)]
    output: String,
}

#[derive(Parser)]
struct SetupCompressedFinalArgs {
    /// Build directory containing `provingKey/<name>/vadcop_final/`.
    #[arg(short = 'b', long)]
    build_dir: String,

    /// Low-degree test of the compressed proof: FRI or STIR (default: the family's, STIR for all)
    #[arg(long)]
    low_degree_test: Option<String>,
}

#[derive(Parser)]
struct SetupRecursivefArgs {
    /// Build directory containing `provingKey/<name>/vadcop_final/`.
    #[arg(short = 'b', long)]
    build_dir: String,
    /// Its blowup factor, as log2 (the extended domain is 2^(nBits + blowup)).
    #[arg(long, default_value_t = recursivef_cmd::RECURSIVEF_BLOWUP)]
    blowup: usize,
    /// The blake3 lanes of its AIR: compressions side by side in a row.
    #[arg(long, default_value_t = recursivef_cmd::RECURSIVEF_LANES)]
    lanes: usize,
    /// Its FRI folding factor, as log2.
    #[arg(long, default_value_t = recursivef_cmd::RECURSIVEF_FOLDING)]
    folding: usize,
    /// Its proof-of-work bits.
    #[arg(long, default_value_t = recursivef_cmd::RECURSIVEF_GRINDING)]
    grinding: usize,
    /// The Merkle levels its proof carries whole.
    #[arg(long, default_value_t = recursivef_cmd::RECURSIVEF_LAST_LEVELS)]
    last_levels: usize,
    /// Its FRI terminal, as log2 of the domain.
    #[arg(long, default_value_t = recursivef_cmd::RECURSIVEF_TERMINAL)]
    terminal: usize,
    /// CUDA arch spec of its Q kernel (.exps.so): auto | major | "89,120" | sm_120. No kernel
    /// without nvcc.
    #[arg(long, default_value = "major")]
    exps_arch: String,
}

#[derive(Parser)]
struct RebuildWitnessArgs {
    /// Path to the `provingKey/` directory.
    #[arg(short = 'p', long = "proving-key")]
    proving_key: String,

    /// Optional path to the `provingKeySnark/` directory. When set, the snark
    /// witness libraries (`recursivef`, `final`) are rebuilt too.
    #[arg(short = 's', long = "proving-key-snark")]
    proving_key_snark: Option<String>,

    /// Max number of witness libraries to compile concurrently. Each `make`
    /// build is g++-bound and uses ~1–2 GB RAM; defaults to the number of
    /// available CPUs. Lower it on memory-constrained machines.
    #[arg(short = 'j', long = "jobs", env = "REBUILD_JOBS")]
    jobs: Option<usize>,
}

#[derive(Parser)]
struct SetupRecursiveTestArgs {
    /// Build output directory
    #[arg(short = 'b', long)]
    build_dir: String,

    /// Path to the circom source file
    #[arg(short = 'c', long = "circom")]
    circom_path: String,

    /// Circuit name (e.g. "test")
    #[arg(short = 'n', long = "name")]
    circom_name: String,

    /// Setup type: compressor, aggregation
    #[arg(short = 't', long, default_value = "aggregation")]
    r#type: String,

    /// Hash family: blake3. Poseidon1 and Poseidon2 are deprecated and refused.
    #[arg(long, default_value = proofman_common::hash_family::DEFAULT_HASH_ID)]
    hash: String,

    #[arg(long)]
    blake3_lanes: Option<usize>,

    /// starkstructs.json whose "recursion" entry picks the tree's low-degree test (default FRI)
    #[arg(short = 's', long)]
    starkstructs: Option<String>,
    /// Floor the fixture's air at 2^n rows; omit to take what the circuit needs. Harness-only.
    #[arg(long)]
    min_n_bits: Option<usize>,

    /// Override the template's blowup for this fixture (2^b); omit to keep `recursive_blowup`.
    /// Harness-only -- a production starkstructs rejects initialBlowupFactor. The max constraint
    /// degree follows it, so the PIL and the row count move too.
    #[arg(long)]
    blowup: Option<usize>,

    /// Generate + compile per-AIR Q-expression CUDA kernels (.exps.so) at the end.
    /// No-op if nvcc is not on PATH.
    #[arg(long, default_value_t = false)]
    gen_exps: bool,

    /// CUDA arch spec for --gen-exps: auto | major | "89,120" | sm_120.
    #[arg(long, default_value = "auto")]
    exps_arch: String,

    /// Skip an AIR whose Q has more than N ops (stays on the interpreter).
    #[arg(long, default_value_t = 60000)]
    exps_cap: usize,

    /// Fixed ops/chunk for every AIR; omit to auto-tune the largest no-spill size.
    #[arg(long)]
    exps_chunk: Option<usize>,

    /// pil2-stark source root for the nvcc includes (default: resolved automatically).
    #[arg(long)]
    exps_stark_src: Option<String>,
}

#[derive(Parser)]
struct CompilePilArgs {
    /// Path to the entry `.pil` file
    #[arg(short = 'p', long = "pil")]
    pil_path: String,

    /// Output `.pilout` path
    #[arg(short = 'o', long = "output")]
    output_path: String,

    /// `-I` include search paths (repeat for multiple, or pass a comma-separated value)
    #[arg(short = 'I', long = "include", num_args = 1.., value_delimiter = ',')]
    include_paths: Vec<String>,

    /// `-u` directory for fixed columns
    #[arg(short = 'u', long = "fixed-dir")]
    fixed_dir: Option<String>,

    /// The prime field to compile over, passed to pil2com's `--field`: `goldilocks` (default) or
    /// `bn128`
    #[arg(long = "field")]
    field: Option<String>,

    /// Pass `-O fixed-to-file` to write fixed columns to disk
    #[arg(long = "fixed-to-file")]
    fixed_to_file: bool,

    /// Pass `-O no-proto-fixed-data` to omit fixed-column values from the pilout
    /// protobuf. Use with `--fixed-dir` + `--fixed-to-file` to avoid the V8 heap
    /// blowup on huge PILs (e.g. zisk.pil at ~9 M Keccakf constraints).
    #[arg(long = "no-proto-fixed-data")]
    no_proto_fixed_data: bool,
}

#[derive(Parser)]
struct GenExpsArgs {
    /// Path to an existing `provingKey/` directory (globbed for each AIR's
    /// `*.starkinfo.json` + `*.expressionsinfo.json`).
    #[arg(short = 'p', long = "proving-key")]
    proving_key: String,

    /// CUDA arch spec: auto | major | "89,120" | sm_120.
    #[arg(long, default_value = "auto")]
    exps_arch: String,

    /// Skip an AIR whose Q has more than N ops (stays on the interpreter).
    #[arg(long, default_value_t = 60000)]
    exps_cap: usize,

    /// Fixed ops/chunk for every AIR; omit to auto-tune the largest no-spill size.
    #[arg(long)]
    exps_chunk: Option<usize>,

    /// pil2-stark source root for the nvcc includes (default: resolved automatically).
    #[arg(long)]
    exps_stark_src: Option<String>,
}

fn main() -> anyhow::Result<()> {
    // The shared formatter, not a plain `fmt()`: it is the one the proofman entry points install, it
    // renders the span scope, and `initialize_logger` no-ops if a dispatcher is already set -- so
    // installing a different one here silently gave this binary a different log format from every
    // other, which is what hid the per-air spans.
    // RUST_LOG still selects the level, as it did under `fmt::init()`: this binary has no verbosity
    // flag, and the shared initializer takes a mode rather than reading the environment.
    let verbose = match std::env::var("RUST_LOG").unwrap_or_default().to_ascii_lowercase() {
        v if v.contains("trace") => proofman_common::VerboseMode::Trace,
        v if v.contains("debug") => proofman_common::VerboseMode::Debug,
        _ => proofman_common::VerboseMode::Info,
    };
    proofman_common::initialize_logger(verbose, None);

    let builder = rayon::ThreadPoolBuilder::new().stack_size(64 * 1024 * 1024); // 64 MB per thread
    builder.build_global().ok();

    let cli = Cli::parse();

    match cli.command {
        Commands::Setup(args) => {
            let available = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            // Conservative defaults: setup_jobs caps at 4 because pil_info uses
            // 64 MB stack × N slots and large airs hold working sets in memory;
            // recursive_jobs caps at 2 because each slot can use multiple GB
            // during plonk2pil. Both are overridable via env or --flag.
            let setup_jobs = args.setup_jobs.unwrap_or(available.min(4));
            let recursive_jobs = args.recursive_jobs.unwrap_or(available.min(2));

            tracing::info!("proofman-setup setup: starting");
            tracing::info!("  airout: {}", args.airout);
            tracing::info!("  build_dir: {}", args.build_dir);
            tracing::info!("  recursive: {}", args.recursive);
            tracing::info!("  setup_jobs: {} (override with --setup-jobs or SETUP_JOBS env)", setup_jobs);
            tracing::info!(
                "  recursive_jobs: {} (override with --recursive-jobs or RECURSIVE_JOBS env)",
                recursive_jobs
            );

            if let Some(refusal) = proofman_common::hash_family::setup_family_refusal(&args.hash) {
                anyhow::bail!("--hash {}: {refusal}", args.hash);
            }

            let agg_arity =
                args.agg_arity.unwrap_or_else(|| proofman_common::hash_family::default_aggregation_arity(&args.hash));
            let compressed_final = args
                .compressed_final
                .unwrap_or_else(|| proofman_common::hash_family::compressed_final_by_default(&args.hash));
            if !proofman_common::global_info::is_valid_aggregation_arity(agg_arity) {
                anyhow::bail!(
                    "unsupported --agg-arity {}; valid values: {:?}",
                    agg_arity,
                    proofman_common::global_info::VALID_AGGREGATION_ARITIES
                );
            }

            let opts = SetupOptions {
                airout_path: args.airout,
                build_dir: args.build_dir,
                fixed_dir: args.fixed_dir,
                stark_structs_path: args.stark_structs,
                recursive: args.recursive,
                recursive_jobs,
                setup_jobs,
                stats_output_path: args.output,
                hash: args.hash,
                agg_arity,
                recursive_n_bits: args.recursive_n_bits,
                compressed_final,
                setup_version: args.setup_version,
                gen_exps: args.gen_exps,
                exps_arch: args.exps_arch,
                exps_cap: args.exps_cap,
                exps_chunk: args.exps_chunk,
                exps_stark_src: args.exps_stark_src,
            };

            // Each airgroup's first recursive1 runs on this thread; at LANES 5 it overflows 8 MB.
            let result = std::thread::Builder::new()
                .stack_size(64 * 1024 * 1024)
                .spawn(move || setup::run_setup(&opts))
                .expect("failed to spawn setup thread")
                .join()
                .expect("setup thread panicked");

            // Log peak memory at exit for measurement validation
            if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
                for line in status.lines() {
                    if line.starts_with("VmHWM:") || line.starts_with("VmPeak:") {
                        tracing::info!("{}", line.trim());
                    }
                }
            }

            result
        }

        Commands::Stats(args) => {
            tracing::info!("proofman-setup stats: starting");
            if let Some(refusal) = proofman_common::hash_family::setup_family_refusal(&args.hash) {
                anyhow::bail!("--hash {}: {refusal}", args.hash);
            }
            let opts = StatsOptions {
                proving_key_path: args.proving_key,
                aggregation: args.aggregation,
                airout_path: args.airout,
                hash: args.hash,
                output_path: args.output,
                stark_structs_path: args.starkstructs,
                airgroups: args.airgroups,
                airs: args.airs,
                im_pols_stages: args.impols,
                blake3_lanes: args
                    .blake3_lanes
                    .unwrap_or(pil2_stark_recurser::plonk2pil::setups::blake3::DEFAULT_LANES),
            };
            // Expression trees in large AIRs (e.g. ZisK) can be thousands of levels deep,
            // which overflows the default 8 MB main-thread stack. Run on a thread with the
            // same 64 MB stack used by the rayon pool above.
            std::thread::Builder::new()
                .stack_size(64 * 1024 * 1024)
                .spawn(move || stats_cmd::run_stats(&opts))
                .expect("failed to spawn stats thread")
                .join()
                .expect("stats thread panicked")
        }

        Commands::SetupSnark(args) => {
            tracing::info!("proofman-setup setup-snark: starting");
            let opts = SetupSnarkOptions {
                build_dir: args.build_dir,
                powers_of_tau: args.powers_of_tau,
                final_snark: args.final_snark,
                publics_info: args.publics_info,
                only_recursive_final: args.only_recursive_final,
                extra_muls: args.extra_muls,
                exps_arch: args.exps_arch,
                contract_version: args.contract_version,
            };
            snark_cmd::run_setup_snark(&opts)
        }

        Commands::SetupPilfflonk(args) => {
            tracing::info!("proofman-setup setup-pilfflonk: starting");
            tracing::info!("  airout: {}", args.airout);
            tracing::info!("  build_dir: {}", args.build_dir);
            tracing::info!("  powers_of_tau: {}", args.powers_of_tau);
            let opts = SetupPilfflonkOptions {
                airout_path: args.airout.into(),
                build_dir: args.build_dir.into(),
                powers_of_tau: args.powers_of_tau.into(),
                max_constraint_degree: args.max_constraint_degree,
                extra_muls: args.extra_muls,
                max_q_degree: args.max_q_degree,
                no_packing: args.no_packing,
                solidity: args.solidity,
            };
            match args.fixed_dir {
                Some(fixed_dir) => {
                    tracing::info!("  fixed_dir: {fixed_dir}");
                    run_setup_pilfflonk_with_fixed_dir(&opts, std::path::Path::new(&fixed_dir))
                }
                None => run_setup_pilfflonk(&opts),
            }
        }

        Commands::PilfflonkSolidity(args) => {
            tracing::info!("proofman-setup pilfflonk-solidity: starting");
            tracing::info!("  vkey: {}", args.vkey);
            tracing::info!("  output: {}", args.output);
            export_verifier_sol(args.vkey.as_ref(), args.output.as_ref())?;
            tracing::info!("wrote {}", args.output);
            Ok(())
        }

        Commands::SetupCompressedFinal(args) => {
            tracing::info!("proofman-setup setup-compressed-final: starting");
            tracing::info!("  build_dir: {}", args.build_dir);
            let low_degree_test = match args.low_degree_test.as_deref() {
                None => None,
                Some("FRI") => Some(pil2_stark_setup::types::stark_struct::LowDegreeTestKind::Fri),
                Some("STIR") => Some(pil2_stark_setup::types::stark_struct::LowDegreeTestKind::Stir),
                Some(other) => anyhow::bail!("--low-degree-test must be FRI or STIR (got {other:?})"),
            };
            let opts = SetupCompressedFinalOptions { build_dir: args.build_dir, low_degree_test };
            compressed_final_cmd::run_setup_compressed_final(&opts)
        }

        Commands::SetupRecursivef(args) => {
            tracing::info!("proofman-setup setup-recursivef: starting");
            tracing::info!("  build_dir: {}", args.build_dir);
            recursivef_cmd::run_setup_recursivef(&SetupRecursivefOptions {
                build_dir: args.build_dir,
                geometry: recursivef_cmd::RecursivefGeometry {
                    blowup: args.blowup,
                    folding: args.folding,
                    grinding: args.grinding,
                    last_levels: args.last_levels,
                    terminal: args.terminal,
                },
                lanes: args.lanes,
                exps_arch: args.exps_arch,
            })
        }

        Commands::RebuildWitnessLibs(args) => {
            tracing::info!("proofman-setup rebuild-witness-libs: starting");
            tracing::info!("  proving_key: {}", args.proving_key);
            if let Some(ref pks) = args.proving_key_snark {
                tracing::info!("  proving_key_snark: {}", pks);
            }
            let jobs = args.jobs.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
            tracing::info!("  jobs: {} (override with --jobs or REBUILD_JOBS env)", jobs);
            let opts = RebuildWitnessOptions {
                proving_key: args.proving_key,
                proving_key_snark: args.proving_key_snark,
                jobs,
            };
            rebuild_witness_cmd::run_rebuild_witness(&opts)
        }

        Commands::SetupRecursiveTest(args) => {
            tracing::info!("proofman-setup setup-recursive-test: starting");
            tracing::info!("  build_dir: {}", args.build_dir);
            tracing::info!("  circom: {}", args.circom_path);
            tracing::info!("  name: {}", args.circom_name);
            tracing::info!("  type: {}", args.r#type);
            if let Some(refusal) = proofman_common::hash_family::setup_family_refusal(&args.hash) {
                anyhow::bail!("--hash {}: {refusal}", args.hash);
            }
            let build_dir = args.build_dir.clone();
            if let Some(b) = args.blowup {
                if !(1..=3).contains(&b) {
                    anyhow::bail!(
                        "--blowup must be in 1..=3 (past 3 the max constraint degree saturates at 8), got {b}"
                    );
                }
                tracing::info!("  blowup: 2^{b} (overriding the template default)");
            }
            if let Some(l) = args.blake3_lanes {
                if !(1..=8).contains(&l) {
                    anyhow::bail!("--blake3-lanes must be in 1..8 (the air's boundary depth caps it), got {l}");
                }
                tracing::info!("  blake3_lanes: {l}");
            }
            let opts = SetupRecursiveTestOptions {
                build_dir: args.build_dir,
                circom_path: args.circom_path,
                circom_name: args.circom_name,
                setup_type: args.r#type,
                hash: args.hash,
                blake3_lanes: args.blake3_lanes,
                starkstructs: args.starkstructs,
                blowup: args.blowup,
                min_n_bits: args.min_n_bits,
            };
            // The im-pol selection runs on this thread; at --blowup 1 it overflows 8 MB.
            std::thread::Builder::new()
                .stack_size(64 * 1024 * 1024)
                .spawn(move || recursive_test_cmd::run_setup_recursive_test(&opts))
                .expect("failed to spawn setup-recursive-test thread")
                .join()
                .expect("setup-recursive-test thread panicked")?;

            // Optionally generate the per-AIR Q-expression CUDA kernels for the
            // provingKey just produced. No-op when nvcc is absent.
            if args.gen_exps {
                let gen_opts = GenExpsOptions {
                    proving_key: std::path::PathBuf::from(&build_dir).join("provingKey"),
                    arch: args.exps_arch,
                    cap: args.exps_cap,
                    chunk: args.exps_chunk,
                    stark_src: args.exps_stark_src.map(std::path::PathBuf::from),
                };
                run_gen_exps(&gen_opts)?;
            }
            Ok(())
        }

        Commands::CompilePil(args) => {
            tracing::info!("proofman-setup compile-pil: starting");
            tracing::info!("  pil: {}", args.pil_path);
            tracing::info!("  output: {}", args.output_path);
            let opts = CompilePilOptions {
                pil_path: args.pil_path,
                output_path: args.output_path,
                include_paths: args.include_paths,
                fixed_dir: args.fixed_dir,
                field: args.field,
                fixed_to_file: args.fixed_to_file,
                no_proto_fixed_data: args.no_proto_fixed_data,
            };
            compile_pil_cmd::run_compile_pil(&opts)
        }

        Commands::GenExps(args) => {
            tracing::info!("proofman-setup gen-exps: starting");
            tracing::info!("  proving-key: {}", args.proving_key);
            let gen_opts = GenExpsOptions {
                proving_key: std::path::PathBuf::from(&args.proving_key),
                arch: args.exps_arch,
                cap: args.exps_cap,
                chunk: args.exps_chunk,
                stark_src: args.exps_stark_src.map(std::path::PathBuf::from),
            };
            run_gen_exps(&gen_opts)
        }
    }
}
