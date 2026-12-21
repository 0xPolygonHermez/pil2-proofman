# Multilinear

A multilinear STARK for one AIR instance:

- the constraints are proven by a **zerocheck**, a sumcheck with univariate skip;
- the buses are proven by **LogUp-GKR**;
- every resulting evaluation claim is folded into a single opening of a batched
  column Φ, proven with the **WHIR** polynomial commitment scheme.

This crate is the CPU reference implementation. [`SPEC.md`](SPEC.md) pins the
proof format and the transcript: read it before writing another prover or a
verifier. This README is a guided tour of the code.

## Conventions

- **Variables are LSB-first.** A column with 2^n rows is a function on
  `{0,1}^n`, and `X₁` is the least significant bit of the row index. Binding
  `X₁` pairs `(t[2i], t[2i+1])`.
- **Value-to-coefficient encoding.** The values of a column are the
  coefficients of `g(x) = Σ w[i]·xⁱ`, which is RS-encoded on `SHIFT·⟨ω⟩`. Under
  that identification, the WHIR fold `(1−r)·even + r·odd` is the same as
  binding `X₁ = r` in the MLE of the values. This is why the sumcheck and the
  codeword fold share their challenges.
- **Global column order.** Stage 1, stage 2, …, constants, then custom commits.
  Commitments, the claims and the δ batching all use it
  (`global_col`).

## Modules

The verifier, and every type and formula it shares with the prover, live in
`proofman_verifier::multilinear` (`no_std`). This crate re-exports them from
the modules below and adds the prover.

| Verifier module | What it does |
|---|---|
| `shape.rs`, `vk.rs` | `MlShape`, `MlParams`, `MlHashFamily`, `MlGrinding`; `MlVerifierKey` (shape, claims, degree, constraints) |
| `constraints.rs` | `MlConstraints`: the setup's constraint DAG, resolved and evaluated on the claimed openings |
| `eq.rs`, `sumcheck.rs`, `kernels.rs` | closed-form `eq`/rotation/skip/`pow` kernels; the round check; claim kernels and column order |
| `transcript.rs`, `replay.rs` | Fiat–Shamir; `ml_transcript`: every challenge, query position and grinding as a pure function of the proof |
| `proof.rs`, `flat.rs` | `MlProof`, `MlSeed`; the flat proof and its section layout |
| `gkr.rs` | the GKR walk's messages and `check_fractional_sum` / `check_bus_phase` |
| `whir.rs` | WHIR's schedules, messages, Merkle checks and `whir_check` |
| `verify.rs` | `verify_air`: decode the flat proof, replay its transcript, check it |

| Prover module | What it does |
|---|---|
| `hypercube.rs`, `eq.rs` | MLE tables: the `eq`, rotation, skip and `pow` kernels in table form |
| `sumcheck.rs` | `SumcheckOracle` and the degree-2 `ProductOracle` |
| `encoding.rs` | value-to-coefficient coset LDE, in batch through the C++ NTT |
| `merkle.rs` | Merkle tree with every level kept (paths, `last_level`); built by the C++ hashers of each family |
| `transcript.rs` | the grinding searches (`Grind`) |
| `ir.rs`, `evaluator.rs` | `AirIr`, the compiled constraints of an AIR (`<AIR>.mlinfo.bin`), and an interpreter over several leaf sources |
| `zerocheck.rs` | `ZerocheckOracle`, with univariate skip |
| `reduction.rs` | the sparse opening reduction's prover (streamed rounds, then per-kernel tables) |
| `logup_gkr.rs` | fraction tree and the GKR walk's prover |
| `pcs/` | `Whir`: commit, `Φ` and the opening |
| `prover.rs` | `prove_air`: the full protocol of one instance |
| `constraints.rs`, `flat.rs`, `verifier.rs` | test-only: the synthetic AIRs' constraints, flat and verifier round trips |

## The protocol in five steps

1. **Commit** each stage matrix as a row tree: leaf `j` is row `j` of the
   codeword matrix. This is the same shape as the univariate trees. The
   constant tree is built at setup (`<AIR>.mlconst.bin`).
2. **Bus (LogUp-GKR).** The terms `num/den` of every row form the leaves of a
   fraction tree. The GKR walk reduces the output `p_out/q_out` to a claim on
   the leaves at a point `(u_row ‖ u_term)`: term bits are the high variables,
   so the padded `0/1` terms are a tail the prover never stores. The bus result
   is an airgroup value, checked against `p_out/q_out`.
3. **Zerocheck, fused with the bus input layer.** With `r = u_row`, one
   sumcheck proves `Σ_x eq(r,x)·[Σ_t α^t C_t(x) + β·Σ_t c_t·(Num_t + μ·Den_t)(x)]`
   equals the leaf claim. With `l` skip bits, the first round collapses `l`
   variables into a univariate round over a subgroup of size 2^l; the
   constraints vanish there, so only the bus terms are evaluated on it. It ends
   at one point λ, where the verifier needs the columns, shifted ones included.
4. **Opening reduction.**
   - Every claim is a column times a kernel: `Rot(s)` at λ, `Point(row)` for
     boundary constraints.
   - The prover sends only the claims something reads (`claim_pairs`).
   - A sumcheck `Σ_b Σ_k γ^k·K_k(b)·w_k(b) = σ` reduces them to every column's
     value at one point `u`, which the prover sends. Its first rounds stream
     from the trace; then one `(Φ_g, K_g)` table pair per kernel is materialized
     at 2^-4 of full size (`reduction.rs`).
   - The prover grinds, the verifier draws δ, and the prover commits
     Φ = Σ δ^c w_c, whose value at `u` the column values fix.
5. **WHIR** on Φ. In each block:
   - `k` sumcheck rounds;
   - re-encode the bound polynomial over a domain halved once, so the rate
     improves block after block;
   - one OOD sample;
   - `tᵢ` ground queries, batched by γ into the next weight.

   Block 1 opens the stage rows at the queried point and checks that they match
   Φ there. The last block sends the remaining polynomial in the clear.

The setup pins every parameter (`ml_params` in
`setup/pil2-stark/src/output/mlinfo.rs`); `SPEC.md` §1 lists them and why.

## Running it

An AIR is multilinear when its pilout carries the `@gkr_sum_bus` hint (the std
in GKR mode). The setup gives it the multilinear tail and writes the following
next to the AIR:

- `starkinfo.json` (`"multilinear": true`);
- `<AIR>.mlinfo.bin`;
- `<AIR>.mlconst.bin`.

```
proofman-setup setup -a main.pilout -b build --hash blake3 …
proofman-cli prove -w libwitness.so -k build/provingKey -y
```

`prove` mixes multilinear and univariate airs in one proof. A multilinear
instance:

1. contributes `[rootC | root1 | circuitType | stage-1 air values]` to the global
   challenge, with `root1` its multilinear stage-1 commitment;
2. is proven on the CPU under that global challenge;
3. with `-y`, is verified, and its airgroup values join the global constraints.

There is no aggregation (`-a`) or GPU support for multilinear airs yet.

Without `-a`, `prove -o <dir>` writes `<dir>/basic_proofs.bin`: the publics, the
proof values, the global challenge and every instance's proof (univariate words
or an `MlProof`). `proofman-cli verify-proofs -k <provingKey> -p basic_proofs.bin`
verifies it on its own:

1. It derives each instance's contribution from its proof (rootC, root1,
   circuitType, stage-1 air values), and from those the global challenge.
   A file whose stored challenge differs is rejected.
2. It verifies each instance with its own verifier under that challenge.
3. It checks the global constraints over the airgroup values.

`multilinear/e2e.sh` runs the end-to-end matrix from the repo root: hashes all
multilinear, and fibonacci-square all multilinear, mixed
(`build_mixed.pil`: `Module` univariate) and univariate. Each case also runs
`verify-proofs` on the file it wrote. It also runs the negative cases. These
rebuild the CLI with the `proofman/ml-negtest` feature, which uses
`PROOFMAN_ML_NEGTEST` to tamper with one multilinear instance at verification
(`root|proof|airgroup|drop`) or with the loaded file
(`file-root|file-regc|file-uni|file-public`).

`examples/zcgen.rs` is a prototype that generates the CUDA code of the zerocheck
from an `mlinfo`. It is a starting point for the GPU port.
