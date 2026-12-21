#ifndef PILFFLONK_CURVES_BLS12_381_CUH
#define PILFFLONK_CURVES_BLS12_381_CUH

// BLS12-381's scalars on the device, for pilfflonk's kernels (pilfflonk_cuda.cuh): sppark's Montgomery
// arithmetic (R = 2^256, as ffiasm's), which keeps every result fully reduced, as ffiasm does.
#include <cstdint>

#include <ff/bls12-381.hpp>

namespace PilFflonkCurveGpu {

struct Bls12381Fr {
    struct Element {
        bls12_381::fr_t v;

        __host__ __device__ __forceinline__ uint32_t &operator[](size_t i) { return reinterpret_cast<uint32_t *>(&v)[i]; }
        __host__ __device__ __forceinline__ const uint32_t &operator[](size_t i) const {
            return reinterpret_cast<const uint32_t *>(&v)[i];
        }
    };
    static_assert(sizeof(Element) == 32, "a scalar is 32 bytes, as on the host");

    static __device__ __forceinline__ Element zero();
    static __device__ __forceinline__ Element one();
    static __device__ __forceinline__ void add(Element &r, const Element &a, const Element &b);
    static __device__ __forceinline__ void sub(Element &r, const Element &a, const Element &b);
    static __device__ __forceinline__ void mul(Element &r, const Element &a, const Element &b);
    static __device__ __forceinline__ Element add(const Element &a, const Element &b);
    static __device__ __forceinline__ Element sub(const Element &a, const Element &b);
    static __device__ __forceinline__ Element mul(const Element &a, const Element &b);
    static __device__ __forceinline__ void square(Element &r, const Element &a);
    static __device__ __forceinline__ Element square(const Element &a);
    static __device__ __forceinline__ void reciprocal(Element &r, const Element &a);
    static __device__ __forceinline__ Element reciprocal(const Element &a);
    static __device__ __forceinline__ void pow(Element &r, const Element &base, uint32_t exp);
    static __device__ __forceinline__ Element pow(const Element &base, uint32_t exp);
    static __device__ __forceinline__ void toMontgomery(Element &r);
    static __device__ __forceinline__ void fromMontgomery(Element &r);
};

#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
__device__ __forceinline__ Bls12381Fr::Element Bls12381Fr::zero() {
    Element r;
    for (size_t i = 0; i < sizeof(Element) / sizeof(uint32_t); ++i) {
        r[i] = 0;
    }
    return r;
}
__device__ __forceinline__ Bls12381Fr::Element Bls12381Fr::one() { return {bls12_381::fr_t::one()}; }
__device__ __forceinline__ void Bls12381Fr::add(Element &r, const Element &a, const Element &b) { r.v = a.v + b.v; }
__device__ __forceinline__ void Bls12381Fr::sub(Element &r, const Element &a, const Element &b) { r.v = a.v - b.v; }
__device__ __forceinline__ void Bls12381Fr::mul(Element &r, const Element &a, const Element &b) { r.v = a.v * b.v; }
__device__ __forceinline__ Bls12381Fr::Element Bls12381Fr::add(const Element &a, const Element &b) { return {a.v + b.v}; }
__device__ __forceinline__ Bls12381Fr::Element Bls12381Fr::sub(const Element &a, const Element &b) { return {a.v - b.v}; }
__device__ __forceinline__ Bls12381Fr::Element Bls12381Fr::mul(const Element &a, const Element &b) { return {a.v * b.v}; }
__device__ __forceinline__ void Bls12381Fr::square(Element &r, const Element &a) { r.v = sqr(a.v); }
__device__ __forceinline__ Bls12381Fr::Element Bls12381Fr::square(const Element &a) { return {sqr(a.v)}; }
__device__ __forceinline__ void Bls12381Fr::reciprocal(Element &r, const Element &a) { r.v = a.v.reciprocal(); }
__device__ __forceinline__ Bls12381Fr::Element Bls12381Fr::reciprocal(const Element &a) { return {a.v.reciprocal()}; }
__device__ __forceinline__ void Bls12381Fr::pow(Element &r, const Element &base, uint32_t exp) { r.v = base.v ^ exp; }
__device__ __forceinline__ Bls12381Fr::Element Bls12381Fr::pow(const Element &base, uint32_t exp) { return {base.v ^ exp}; }
__device__ __forceinline__ void Bls12381Fr::toMontgomery(Element &r) { r.v.to(); }
__device__ __forceinline__ void Bls12381Fr::fromMontgomery(Element &r) { r.v.from(); }
#endif

using Fr = Bls12381Fr;

} // namespace PilFflonkCurveGpu

#endif
