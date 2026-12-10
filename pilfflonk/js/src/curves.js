// The pairing curves pilfflonk runs on, by the vkey's "curve" (pilfflonk/docs/formats.md#verkey):
// ffjavascript's curve, and what pilfflonk needs of it that ffjavascript does not say. One entry per
// curve, as pilfflonk/src/curve/<curve>.rs and pil2-stark/src/pilfflonk/curves/<curve>.hpp.
// - rootGenerator: a generator g of Fr*, ω_n = g^((r-1)/n) (pilfflonk/docs/protocol.md#roots);
//   on BN128 its 2-adic roots are ffjavascript's Fr.w;
// - g1CofactorOne: whether every point of the curve is in G1, or G1 needs a check of its order;
// - twoAdicity: the 2-adicity of r - 1, the largest nBits (curve/<curve>.rs, TWO_ADICITY).

import { buildBls12381, buildBn128 } from "ffjavascript";

export const CURVES = {
    bn128: { build: buildBn128, rootGenerator: 5n, g1CofactorOne: true, twoAdicity: 28 },
    // 7, sppark's: 5 is a cube mod r.
    bls12381: {
        build: buildBls12381,
        rootGenerator: 7n,
        g1CofactorOne: false,
        twoAdicity: 32,
    },
};

export const DEFAULT_CURVE = "bn128";

const built = new Map();

// The curve of that name, single-threaded: a verification is small, and no workers are left to
// terminate. Its entry of CURVES is its `pilfflonk` property.
export function getCurve(name = DEFAULT_CURVE) {
    const entry = CURVES[name];
    if (!entry) throw new Error(`no curve ${name}`);
    if (!built.has(name)) {
        built.set(
            name,
            entry.build(true).then((curve) => Object.assign(curve, { pilfflonk: entry })),
        );
    }
    return built.get(name);
}
