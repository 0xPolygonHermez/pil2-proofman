# Multilinear proof: format and transcript

The contract between the CPU reference prover (this crate), a GPU prover and the
circom verifier. It describes the proof of **one AIR instance** as the code
produces it. Where the code and this document disagree, the code is right and
this document has a bug.

Notation: `F` is Goldilocks, `E = F³` is its cubic extension. `n` is the AIR's
`nBits` (2^n rows). `D = n + log_blowup` is the bit size of the committed
domain.

## 1. Parameters

The setup pins every parameter in `MlParams`, inside `<AIR>.mlinfo.bin`
(`setup/pil2-stark/src/output/mlinfo.rs`, `ml_params`). Nothing is read from
the environment at prove time.

| Parameter | Rule | Where |
|---|---|---|
| `log_blowup` | the AIR's configured blowup (`nBitsExt − nBits` of its stark struct, at least 1) | stark struct |
| `whir_fold_schedule` | `k₁ ∈ 1..=4`, the one whose proof the verifier hashes least (ties to the larger), then 4 per block until ≤ 6 variables remain; the last block takes the remainder (`n = 22, k₁ = 1` → `[1,4,4,4,3]`) | `ml_params`, `ml_fold_schedule` |
| `log_final_poly_len` | `n − Σ kᵢ` (≤ 6) | |
| `whir_query_schedule` | from the WHIR solver (JBR regime, 128 bits, batch = all committed columns) | `security::pcs::Whir` |
| `grinding` | from the same solver: `batching`, `folding[block][round]`, `ood[block]`, `queries[block]` | |
| `last_level_verification` | the AIR's univariate `lastLevelVerification` | stark struct |
| `univariate_skip_bits` | `min(4, n)`, raised to ≤ 6 while the lift `leaves·2^(n−l)` > 2^27 | `ml_skip_bits` |
| `hash` | `blake3` (the only family since 1.6.0) | |
| `n_ood_samples` | `1`: the prover draws one; the verifier and the security check refuse any other | |

The schedule comes from a cost study of the recursive verifier: blake3
compressions, measured on 12 ZisK AIR shapes against a model validated on real
proofs. `k₁` sets Φ's fibre width (§4); the setup picks it per AIR and folds 4 bits per
block after it.

The setup refuses an AIR with witness stages after stage 1 (`write_ml_artifacts`),
and unless both of these reach 128 bits:

- the WHIR soundness (`Pcs::total_security_bits`);
- the PIOP soundness (`ml_piop_security_bits`, Schwartz–Zippel over `E`). This
  covers the zerocheck (α batching, the `eq(r,·)` zero test, the skip round and
  the Gruen rounds, fused with the LogUp-GKR input layer), the GKR walk, and the opening
  reduction (γ batching over the sent claims and its rounds). It comes to about 180 bits.

## 2. Hash family

blake3 only.

| | |
|---|---|
| Transcript | `Blake3Transcript` |
| Merkle arity | 2 (node = one compression of 8 words) |
| Leaf hash | `hash_le64` of the leaf's elements |
| Grinding hash | `Blake3_8` |

The trees have the same layout as the univariate trees: per-level zero padding
up to the arity, and `merkletree` for building and `verify_mt` for checking.

**`lastLevelVerification` (llv).** For each tree, the proof stores the level
`llv` below the root, and each path stops there. The verifier checks once per
tree that this level reduces to the root (`merkletreeReduce`). If the tree is
shorter than `llv`, the effective llv is its height. If the effective llv is 0,
the stored level is empty and the paths go up to the root.

**Grinding.** It follows the same convention as the univariate verifier:

1. Squeeze `c ∈ E`.
2. The prover finds a `nonce` such that `H8([c₀, c₁, c₂, nonce, 0, 0, 0, 0])[0] < 2^(64−bits)`.
3. Absorb `nonce`.

At 0 bits nothing is squeezed or absorbed, and the nonce must be 0.
**Query positions** always go through `grind_queries`, even at 0 bits:

1. Squeeze `c`.
2. Grind.
3. Draw the positions from a **fresh** transcript, `put(c); put(nonce); get_permutations(t, bits)`.
4. Absorb `nonce` into the main transcript.

## 3. Encoding

A base column `w` with 2^n values is encoded as the polynomial
`g(x) = Σᵢ w[i]·xⁱ`. Its RS codeword is `g` evaluated on the coset
`SHIFT·⟨ω_D⟩` of size 2^D, in natural order: position `j` is `SHIFT·ω_D^j`.
This is the **value-to-coefficient identification**. There is no iNTT and no
Möbius transform: the trace values are the coefficients. An extension column is
encoded limb by limb.

With this identification, the WHIR fold
`f'(x²) = (1−r)·(f(x)+f(−x))/2 + r·(f(x)−f(−x))/(2x)`
is exactly binding the multilinear MLE of the values to `X₁ = r`. Variable
`X₁` is the LSB of the row index.

## 4. Commitments

- **Stage matrices**, in this order: stage 1, stage 2, …, constants (built at
  setup, `<AIR>.mlconst.bin`), then the custom commits. Each is a **row tree**:
  leaf `j` is row `j` of the 2^D × cols codeword matrix, all columns in order.
  It has the same shape as the univariate stage trees, minus the iNTT. Only the
  tree is kept: the openings re-encode the queried rows from the columns.
- **Φ**, the batched column `Φ = Σ_j δ^j·w_j` over the global column order:
  stage columns, then constants, then customs. It is committed in `E` with
  fold-fibre packing `k₁`. Leaf `j`, for `j < 2^(D−k₁)`, is
  `[Φcw[j + t·2^(D−k₁)] for t in 0..2^k₁]`, 3 limbs each. Encoding is linear,
  so an honest `Φcw[x]` equals `Σ δ^c · row_x[c]`.
- **Fold oracles `fᵢ`** (WHIR blocks `i < R`): the bound MLE, re-encoded in `E`
  over 2^(D−i) points, with packing `k_{i+1}`.
- **Verifying key** (`<AIR>.verkey.json`, the contribution's rootC): the
  constants tree's root, or `[0; 4]` when the AIR has no fixed columns
  (`circuitType` still names it).

## 5. Transcript schedule

A single transcript, of the AIR's family. It starts in one of two ways
(`MlSeed`), the same two as the univariate `genProof`:

```
Global(c)      (inside a proof)
    absorb  c                                  (global challenge: binds rootC, root1,
                                                publics, stage-1 air values, proof values)
    squeeze the stage-2 challenges, in global order
    absorb  circuitType
SelfContained  (a proof on its own)
    absorb  rootC ([0;4] without fixed columns)
    absorb  digest(publics)                    (if any: a fresh transcript's state[0..4])
    absorb  root1
    absorb  stage-1 air values, stage-1 proof values
    squeeze the stage-2 challenges, in global order
then
    absorb  custom roots
    absorb  air values of stage ≥ 2; every airgroup value (the bus result included)
bus (LogUp-GKR, if the AIR has one):
    absorb p_out, q_out
    per step (j, a) of gkr_steps(K)  (a = 1 first if K is odd, then a = 2: 4-ary; j = bits bound so far):
        squeeze λ; j rounds {absorb [h(1)..h(2^a)]; squeeze ρ}; absorb 2·2^a split values; squeeze a μ's
        (next point = μ's ‖ ρ)
    squeeze μ (p/q batching)                       → input point (u_row ‖ u_term)
r = u_row with a bus, else squeeze r ∈ E^n;  squeeze α;  squeeze β (bus only)
zerocheck, fused with the bus input layer (degree d = max(constraint, bus term)):
    Σ_x eq(r,x)·[Σ_t α^t C_t(x) + β·Σ_t c_t·(Num_t(x) + μ·Den_t(x))] = β·(p̂ + μ·q̂ − μ·pad)
    with c_t = eq(bits(t), u_term) and pad the padded terms' (0/1) weight
    (leaf index row + t·2^n: term bits high, padding = a virtual tail)
    if l = skip bits > 0:  absorb v (d·(2^l−1)+1 evals at Z=0..);  squeeze γ_skip
    n−l Gruen rounds:      absorb [g(1)..g(d)]; squeeze λ_t
absorb  claims, in the key's claim order;  squeeze γ
n reduction rounds: absorb [g(1), g(2)]; squeeze u_t                    → point u
absorb  every column's value at u (global order)
grind   batching bits
squeeze δ
absorb  Φ root
WHIR, block i = 1..R (k = kᵢ):
    k rounds: absorb [g(1), g(2)]; grind folding[i][r]; squeeze α
    i < R:  absorb fᵢ root; grind ood[i]; squeeze z ∈ E^(n−Σk); absorb y₀
    i = R:  absorb final polynomial (2^(n−Σk) values)
    grind_queries(queries[i], tᵢ, bits) → indices;  squeeze γᵢ
tail: n−Σk rounds: absorb [g(1), g(2)]; squeeze
```

`K = n + log₂(next_pow2(#bus terms))`. Kernels come in canonical order: one
`Rot(s)` per opening offset, `Point(0)` if there is a first-row constraint,
`Point(N−1)` if there is a last-row one (`kernels::kernels`). The bus
terms read the same `Rot(s)` claims as the constraints.

**Claims.** Only the `(column, kernel)` pairs something reads are sent
(`MlConstraints::claims`, kept in the key; kernel-major then by column): each leaf the
constraints and bus terms reference at its offset's `Rot` kernel, and each
boundary constraint's cone columns at its corner. With `γ_k = γ^k` over that
order, the reduction proves `Σ_b Σ_k γ_k·K_k(b)·w_k(b) = Σ_k γ_k·claim_k` and
ends on `Σ_k γ_k·K̃_k(u)·w̃_k(u)`, which the verifier evaluates on the sent column
values. Those values then bind Φ: `δ` is drawn after them and `Φ̃(u) = Σ_j δ^j·w̃_j(u)`
is what WHIR opens, so a wrong value survives only if `δ` hits a root.

Squeezing the stage-2 challenges right after the global challenge is what
proofman's `set_global_challenge` does, so a multilinear and a univariate
instance get the same bus `γ`. Only stage 1 is committed: the witness cannot
depend on challenges the prover derives itself.

**Query bits.** Block 1 draws indices `x` over the **full** domain (`D` bits).
It opens the stage rows at `x` and the Φ leaf `p = x mod 2^(D−k₁)`, and checks
`Φleaf[x >> (D−k₁)] == Σ_c δ^c·row_x[c]`. Drawing over the full domain is what
makes the consistency check cover every point. Block `i ≥ 2` draws `p` over
`D − (i−1) − kᵢ` bits.

**Why commit Φ.** Without it, block 1 must open every stage's `2^k₁`-row fibre
per query and rebuild Φ's fibre from them. The committed Φ is the batched
codeword of FRI's `s1_vals` and STIR's `stirF0Claims`: if `Φcw` differs from
`Σ δ^c·row` on a fraction `ρ` of the domain, each full-domain query catches it
with probability `ρ`, and an undetected `ρ` only adds to WHIR's distance. On ZisK it
ties fibre stage trees with a per-AIR `k₁` on the total, but cuts the widest AIRs
(Keccakf ~30%) and the verifier's per-query arithmetic; `stats --ml` prints both.

## 6. Proof (flat, `MlProofLayout`)

The proof is a flat `u64` word array, sections in this order; each is laid out
row-major over its dims, an `E` element as 3 limbs. Field words must be
canonical (below the prime); nonces are any `u64`. The key fixes every
section's dims (`MlProofLayout::new`), so a proof of another shape is refused.
Publics and proof values are not in it (they come with the statement); nor
are the fixed root (the key's rootC) and the custom roots (publics).

| Section | Dims | Content |
|---|---|---|
| `airgroup_values`, `air_values` | `[#, 3]` | statement; a stage-1 value is base-field, limbs 1, 2 = 0 |
| `stage_roots` | `[committed stages, 4]` | §4 |
| `gkr_p_out`, `gkr_q_out` | `[3]` each | bus only |
| `gkr{i}_rounds`, `gkr{i}_claims` | `[j, 2^a, 3]`, `[2·2^a, 3]` | per step `(j, a)` of `gkr_steps(K)`, bus only |
| `zc_skip` | `[l>0, d·(2^l−1)+1, 3]` | the skip round |
| `zc_rounds` | `[n−l, d, 3]` | Gruen rounds |
| `claims` | `[#claims, 3]` | one per key claim: `w̃_col` under its kernel; corner claims are plain trace reads |
| `reduction_rounds` | `[n, 2, 3]` | |
| `column_evals` | `[total cols, 3]` | `w̃_j(u)`, global order |
| `batching_nonce`, `phi_root` | `[1]`, `[4]` | §5 |
| `last_level{m}`, `phi_last_level` | | stored last levels: each committed matrix (stages, fixed, custom), then Φ |
| per block `i = 1..R` | | `whir{i}_rounds [k,2,3]`, `whir{i}_folding_nonces [k]`; `i < R`: `whir{i}_root`, `whir{i}_last_level`, `whir{i}_ood_nonce`, `whir{i}_ood_answer`; `i = R`: `final_poly [2^(n−Σk), 3]`; then `whir{i}_query_nonce` |
| block 1 queries | | `whir1_rows{m} [t, cols]`, `whir1_row_paths{m}`, `whir1_phi_leaves [t, 2^k₁, 3]`, `whir1_phi_paths` |
| block `i ≥ 2` queries | | `whir{i}_leaves [t, 2^kᵢ, 3]`, `whir{i}_paths` |
| `tail_rounds` | `[n−Σk, 2, 3]` | |

## 7. Verifier checks (`verify_air`, `whir_check`)

1. The key: one committed stage, one OOD sample (what the prover does);
   constraints read stage-2 challenges only (`MlVerifierKey::new`). The proof:
   publics and proof values of the key's shape, the flat words of its layout
   (§6), stage-1 air and airgroup values with zero padding limbs.
2. Transcript replay (§5).
3. Bus: `q_out ≠ 0`, then the GKR layer checks, which give the fused zerocheck
   its point and target.
4. Zerocheck: the round checks, then the final claim against the constraints and
   the β-weighted bus terms evaluated on the claims.
5. Boundary constraints on the corner claims; the bus result
   `result·q_out·s_den == p_out·s_den + s_num·q_out`.
6. Opening reduction: `σ = Σ_k γ^k·claims[k]`, then `n` round checks, then
   `claim == Σ_k γ^k·K̃_k(u)·column_evals[col_k]`, each kernel MLE in closed form;
   `Φ̃(u) = Σ_j δ^j·column_evals[j]`.
7. WHIR:
   - check the last levels;
   - per block: rounds and grinding, the commit and OOD (or the final
     polynomial), ground query positions, the Merkle openings, the Φ
     consistency check on block 1, and the fold of each fibre to `y_j`;
   - accumulate `γ`-batched `eq(z)` and `pow(z_j)` weights;
   - final check `claim == Φ̃_final(rs)·W(rs)`.

## 8. Not yet part of the format

- **Zero knowledge.** There is no masking, as in the univariate prover.
