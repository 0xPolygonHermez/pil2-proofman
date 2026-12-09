#ifndef PILFFLONK_CURVES_BN254_CUH
#define PILFFLONK_CURVES_BN254_CUH

// BN254's scalars on the device, for pilfflonk's kernels (pilfflonk_cuda.cuh): sppark's Montgomery
// arithmetic, which keeps every result fully reduced, as ffiasm does.
#ifndef FEATURE_BN254
#define FEATURE_BN254
#endif
#include "../../bn128/src/ffigpu/fr.cuh"

namespace PilFflonkCurveGpu {
using Fr = BN128GPUScalarField;
}

#endif
