#!/bin/sh
# Makes development powers-of-tau files over BLS12-381 for the tests (pilfflonk/tests/data/ptau.rs):
#
#     pilfflonk/tests/make-dev-ptau-bls12381.sh [<power>...]
#
# One snarkjs beacon of a fixed hash, deterministic, so τ is known to whoever reads this script: for
# tests only, never for a key that guards anything. The file of power k is bls12381_dev_<k>.ptau, with
# 2^(k+1) - 1 powers [τ^i]₁, in $PILFFLONK_PTAU_DIR, by default
# ${XDG_CACHE_HOME:-$HOME/.cache}/pilfflonk/ptau. Without arguments, power 12 (about 10 s).
set -eu

dir="${PILFFLONK_PTAU_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/pilfflonk/ptau}"
mkdir -p "$dir"
[ $# -gt 0 ] || set -- 12
# sha256("pilfflonk bls12381 dev")
beacon=6bb8d35489c9c91c632c3eaf8a7056a350339c4a1f06b651dfa903ba777785da
for power in "$@"; do
    name=$(printf 'bls12381_dev_%02d.ptau' "$power")
    if [ -f "$dir/$name" ]; then
        echo "$name: already there"
        continue
    fi
    tmp=$(mktemp -d)
    snarkjs powersoftau new bls12381 "$power" "$tmp/0.ptau" >/dev/null
    # Not `contribute`: it mixes the system's randomness into -e.
    snarkjs powersoftau beacon "$tmp/0.ptau" "$tmp/1.ptau" "$beacon" 10 --name=dev >/dev/null
    snarkjs powersoftau prepare phase2 "$tmp/1.ptau" "$tmp/$name" >/dev/null
    mv "$tmp/$name" "$dir/$name"
    rm -rf "$tmp"
    echo "$name: made"
done
