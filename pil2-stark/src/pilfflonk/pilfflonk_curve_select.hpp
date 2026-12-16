#ifndef PILFFLONK_CURVE_SELECT_HPP
#define PILFFLONK_CURVE_SELECT_HPP

// Which pairing curve pilfflonk is built for: at most one PILFFLONK_CURVE_<NAME> from the build,
// BLS12-381 if none (BN254 is for tests only). Each curve is three files in curves/: its host side (PILFFLONK_CURVE_HOST, read
// through pilfflonk_curve.hpp), the host side of its GPU MSM and NTTs (PILFFLONK_CURVE_GPU_HOST,
// through pilfflonk_kernels.hpp) and its scalars on the device (PILFFLONK_CURVE_DEVICE, through
// pilfflonk_cuda.cuh). Adding a curve is those files, its name in the count and its branch below.
// Includes nothing, so that the host side and the kernels can both read it.
#if defined(PILFFLONK_CURVE_BN254) + defined(PILFFLONK_CURVE_BLS12_381) > 1
#error "pilfflonk: define at most one PILFFLONK_CURVE_<NAME>"
#endif

#if defined(PILFFLONK_CURVE_BN254)
#define PILFFLONK_CURVE_HOST "curves/bn254.hpp"
#define PILFFLONK_CURVE_GPU_HOST "curves/bn254_gpu.hpp"
#define PILFFLONK_CURVE_DEVICE "curves/bn254.cuh"
#else
#ifndef PILFFLONK_CURVE_BLS12_381
#define PILFFLONK_CURVE_BLS12_381
#endif
#define PILFFLONK_CURVE_HOST "curves/bls12_381.hpp"
#define PILFFLONK_CURVE_GPU_HOST "curves/bls12_381_gpu.hpp"
#define PILFFLONK_CURVE_DEVICE "curves/bls12_381.cuh"
#endif

#endif
