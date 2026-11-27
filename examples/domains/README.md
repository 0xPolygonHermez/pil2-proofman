# Domains Example

Domain constraints (`expr === expr domain NAME;`, `domain !NAME`, `domain NAME { ... }`) in one airgroup:

- `DomMain` (`N = 2^10`): every domain shape. A direct full-cycle domain (FIRST, LAST), complements of one
  (!FIRST, !LAST across the wrap row), a periodic domain written twice (EVEN, EVEN4: one boundary), two
  vanishing factors (LIMITS_16), and a periodic complement read through stage-2 challenges (!Q1).
- `DomSmall` (`N = 2^4`): an extended domain under 256 rows, a periodic domain (ODD), and no fixed columns. Its
  qDeg 1 at blowup 2 makes the generated GPU kernels evaluate Q on every other extended row.
- `DomSmallTwin`: DomSmall's PIL again; only its circuitType tells them apart, so neither's proofs pass as the other's.

The witness breaks each constraint outside its domain, so a proof that verifies shows those rows are free.
The example uses no std: a std bus would give its airs challenges and an airgroup value that the native Rust
verifier does not replay, and `cli/tests/domains_e2e.rs` checks that verifier on `DomMain` too.

`DOMAINS_TAMPER="<Air>:<col>:<row>:<value>"` overwrites one cell after the witness is filled.

## Commands

From the repository root, `pil/build.pilout` is checked in; recompile it only after changing the PIL, with a
pil2-compiler that has domains:

```bash
node $PIL2C_EXEC examples/domains/pil/build.pil -o examples/domains/pil/build.pilout
cargo run --release --bin proofman-cli pil-helpers --pilout examples/domains/pil/build.pilout --path examples/domains/src -o
```

Setup, then prove on the CPU and on the GPU (`gen-exps` builds the GPU's Q kernels):

```bash
cargo run --release --bin proofman-setup -- setup -a examples/domains/pil/build.pilout -b examples/domains/build
cargo build --release -p domains
cargo run --release --bin proofman-cli prove --witness-lib target/release/libdomains.so \
     --proving-key examples/domains/build/provingKey --output-dir examples/domains/build/proofs --verify-proofs
cargo run --release --bin proofman-cli gen-exps --proving-key examples/domains/build/provingKey
# the same prove with --gpu
```

A cell inside a domain fails `verify-constraints` and the proof; one outside verifies:

```bash
DOMAINS_TAMPER="DomMain:s:1008:5" cargo run --release --bin proofman-cli verify-constraints ...  # fails, row 1008
DOMAINS_TAMPER="DomMain:s:7:5" cargo run --release --bin proofman-cli verify-constraints ...     # passes
```

Aggregation: `setup -r`, then `prove --aggregation`. `cargo test --release -p proofman-cli --test domains_e2e
-- --include-ignored` runs all of it.
