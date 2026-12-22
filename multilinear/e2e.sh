#!/usr/bin/env bash
# End-to-end matrix for multilinear (LogUp-GKR) airs inside `prove`, plus negative cases.
#
#   multilinear/e2e.sh [--keep-going]
#
# Run from the repo root. Each case: setup, `prove -y`, `verify-proofs` on the basic_proofs.bin
# it wrote, `verify-constraints`. The negative cases rebuild proofman-cli with `ml-negtest` and
# expect each tampering in the prover's verifier to be rejected; a tampered file is gen_verifiers' case.
# Overwrites examples/{hashes,fibonacci-square}/build and the generated pil-helpers.
set -uo pipefail

KEEP_GOING=0
[[ "${1:-}" == "--keep-going" ]] && KEEP_GOING=1

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
T=${CARGO_TARGET_DIR:-$ROOT/target}/release
OUT=${ML_E2E_OUT:-$ROOT/target/ml-e2e}
mkdir -p "$OUT"
STD=pil2-components/lib/std/pil
FAILED=()

fail() {
    echo "FAIL: $1"
    FAILED+=("$1")
    [[ $KEEP_GOING == 1 ]] || summary
}

summary() {
    echo
    if ((${#FAILED[@]})); then
        echo "${#FAILED[@]} failed:"
        printf '  %s\n' "${FAILED[@]}"
        exit 1
    fi
    echo "all passed"
    exit 0
}

# run <name> <cmd...>: run quietly into $OUT/<name>.log, report pass/fail.
run() {
    local name=$1
    shift
    if "$@" >"$OUT/$name.log" 2>&1; then
        echo "ok:   $name"
    else
        fail "$name (see $OUT/$name.log)"
        return 1
    fi
}

# expect_fail <name> <pattern> <cmd...>: the command must fail and log <pattern>.
expect_fail() {
    local name=$1 pattern=$2
    shift 2
    if "$@" >"$OUT/$name.log" 2>&1; then
        fail "$name: accepted (see $OUT/$name.log)"
    elif grep -qE "$pattern" "$OUT/$name.log"; then
        echo "ok:   $name (rejected)"
    else
        fail "$name: failed without /$pattern/ (see $OUT/$name.log)"
    fi
}

# Every air's multilinear flag, as "Name=true|false ...".
ml_flags() {
    python3 - "$1" <<'EOF'
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + "/**/airs/*/air/*.starkinfo.json", recursive=True)):
    print(f"{f.split('/')[-1].split('.')[0]}={bool(json.load(open(f)).get('multilinear'))}", end=" ")
EOF
}

# expect_flags <case> <build> <Name=bool...>
expect_flags() {
    local name=$1 build=$2
    shift 2
    local got
    got=$(ml_flags "$build/provingKey")
    for want in "$@"; do
        [[ " $got " == *" $want "* ]] || fail "$name: expected $want, got: $got"
    done
}

# One package set, always: building a witness lib alone unifies features differently, and the
# CLI then loads a lib built against another proofman.
FEATURES=()
cargo_build() { cargo build --release -p proofman-cli -p pil2-stark-setup -p hashes -p fibonacci-square "${FEATURES[@]}"; }
build() {
    FEATURES=("$@")
    cargo_build >"$OUT/build.log" 2>&1 || { fail "cargo build $* (see $OUT/build.log)"; summary; }
}

setup_hashes() { # <pil> <hash>
    local EX=examples/hashes
    rm -rf $EX/build
    $T/proofman-setup compile-pil --pil $EX/pil/$1 -I $STD -I setup/stark-recurser/plonk2pil/pil -I $EX/pil \
        -o $EX/pil/main.pilout -u $EX/build/fixed --fixed-to-file \
        && $T/proofman-setup setup -a $EX/pil/main.pilout -b $EX/build -u $EX/build/fixed --hash "$2" -s $EX/pil/config.json \
        && $T/proofman-cli pil-helpers --pilout $EX/pil/main.pilout --path $EX/src -o \
        && cargo_build
}

setup_fib() { # <pil> <hash> [setup flags]
    local EX=examples/fibonacci-square pil=$1 hash=$2
    shift 2
    rm -rf $EX/build
    $T/proofman-setup compile-pil --pil $EX/pil/$pil -I $STD -o $EX/pil/build.pilout -u $EX/build/fixed --fixed-to-file \
        && $T/proofman-setup setup -a $EX/pil/build.pilout -b $EX/build -u $EX/build/fixed --hash "$hash" "$@" \
        && $T/proofman-cli pil-helpers --pilout $EX/pil/build.pilout --path $EX/src -o \
        && cargo_build \
        && $T/proofman-cli gen-custom-commits-fixed --witness-lib $T/libfibonacci_square.so \
            --proving-key $EX/build/provingKey --custom-commits rom=$EX/build/rom.bin
}

FIB=examples/fibonacci-square
fib_prove() { # <out> [extra prove flags]
    local o=$1
    shift
    $T/proofman-cli prove -w $T/libfibonacci_square.so -k $FIB/build/provingKey -i $FIB/src/inputs.json \
        --custom-commits rom=$FIB/build/rom.bin -o "$OUT/$o" -y "$@"
}
fib_vc() {
    $T/proofman-cli verify-constraints -w $T/libfibonacci_square.so -k $FIB/build/provingKey -p $FIB/src/inputs.json \
        --custom-commits rom=$FIB/build/rom.bin
}

HASHES=examples/hashes
hashes_prove() { # <out> [extra prove flags]
    local o=$1
    shift
    $T/proofman-cli prove -w $T/libhashes.so -k $HASHES/build/provingKey -o "$OUT/$o" -y "$@"
}
hashes_vc() { $T/proofman-cli verify-constraints -w $T/libhashes.so -k $HASHES/build/provingKey; }

verify_file() { # <out> <proving key>
    $T/proofman-cli verify-proofs -p "$OUT/$1/basic_proofs.bin" -k "$2"
}

# gen_verifiers <out> <proving key>: the generated global.verifier.rs, with every air's (multilinear or univariate),
# compiled, on the whole file.
gen_verifiers() {
    PIL2_GLOBAL_GENERATED_VERIFIER=$(realpath "$2/global.verifier.rs") PIL2_BASIC_PROOFS="$OUT/$1/basic_proofs.bin" \
        cargo test --release -p proofman-verifier --features generated-verifier-test --test generated_global_verifier
}

# basic_values <out> <proving key>: circom's BasicValues on one proof of each air mints its native vadcop values.
basic_values() {
    PIL2_PROVING_KEY=$(realpath "$2") PIL2_BASIC_PROOFS="$OUT/$1/basic_proofs.bin" \
        cargo test --release -p pil2-stark-recurser basic_values -- --ignored
}

# ml_verifier <out> <proving key>: circom's StarkVerifierMultilinear accepts each multilinear air's proof and refuses a tampered one.
ml_verifier() {
    PIL2_PROVING_KEY=$(realpath "$2") PIL2_BASIC_PROOFS="$OUT/$1/basic_proofs.bin" \
        cargo test --release -p pil2-stark-recurser -- --ignored --exact stark2circom::check::ml_tests::ml_verifier_matches_native
}

build

# --- hashes: every air multilinear ---
for hash in blake3; do
    c=hashes_ml_$hash
    run "$c.setup" setup_hashes main_gkr.pil $hash || continue
    expect_flags $c $HASHES/build Blake2b=True Blake3=True Sha2=True
    run "$c.prove" hashes_prove $c && run "$c.verify" verify_file $c $HASHES/build/provingKey \
        && run "$c.gen_verifiers" gen_verifiers $c $HASHES/build/provingKey \
        && run "$c.basic_values" basic_values $c $HASHES/build/provingKey \
        && run "$c.ml_verifier" ml_verifier $c $HASHES/build/provingKey
    run "$c.vc" hashes_vc
done

# --- fibonacci-square: all multilinear, mixed, univariate control ---
for spec in "fib_ml:build_gkr.pil:blake3:FibonacciSquare=True Module=True" \
    "fib_mixed:build_mixed.pil:blake3:FibonacciSquare=True Module=False" \
    "fib_uni:build.pil:blake3:FibonacciSquare=False Module=False"; do
    IFS=: read -r c pil hash flags <<<"$spec"
    run "$c.setup" setup_fib "$pil" "$hash" || continue
    # shellcheck disable=SC2086
    expect_flags $c $FIB/build $flags
    run "$c.prove" fib_prove $c && run "$c.verify" verify_file $c $FIB/build/provingKey
    run "$c.gen_verifiers" gen_verifiers $c $FIB/build/provingKey
    run "$c.basic_values" basic_values $c $FIB/build/provingKey
    if [ "$c" != fib_uni ]; then run "$c.ml_verifier" ml_verifier $c $FIB/build/provingKey; fi
    run "$c.vc" fib_vc
done

# --- mixed aggregation: multilinear and univariate recursive1s up to a verified vadcop_final ---
run "fib_mixed.agg.setup" setup_fib build_mixed.pil blake3 -r
run "fib_mixed.agg.prove" fib_prove agg -a

# --- negatives, on the mixed proof ---
expect_fail fib_mixed.neg.gpu "multilinear \(LogUp-GKR bus\)" fib_prove neg_gpu --gpu

negtest() { # <mode> <cmd...>
    local mode=$1
    shift
    PROOFMAN_ML_NEGTEST=$mode "$@"
}

build --features proofman/ml-negtest
for mode in root proof airgroup drop; do
    case $mode in
        root) pattern="not the contributed one" ;;
        proof | airgroup) pattern="multilinear proof rejected" ;;
        drop) pattern="Not all global constraints were verified" ;;
    esac
    expect_fail "fib_mixed.neg.$mode" "$pattern" negtest $mode fib_prove neg_$mode
done
expect_fail fib_mixed.neg.recursive "Failed assert in template.*main.verifier" negtest recursive fib_prove neg_recursive -a
# Leave a normal build behind.
build

summary
