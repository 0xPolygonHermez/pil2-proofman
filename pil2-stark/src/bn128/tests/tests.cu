
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include "bn128.cuh"
#include "fq.cuh"
#include "msm_bn128.cuh"
#include "ntt_bn128.cuh"
#include "point.cuh"
#include "alt_bn128.hpp"
#include "fft.hpp"
#include "cuda_utils.cuh"
#include "fr.hpp"

__global__ void kernel_fr_add_one_one(int* ok);

#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
__global__ void kernel_fr_add_one_one(int* ok)
{
    BN128GPUScalarField::Element a;
    BN128GPUScalarField::Element b;
    BN128GPUScalarField::Element r;

    a[0] = 1;
    b[0] = 1;
    for(int i = 1; i < 8; ++i) {
        a[i] = 0;
        b[i] = 0;
    }    
    a.v.to(); // Convert to montgomery form
    b.v.to(); // Convert to montgomery form

    BN128GPUScalarField::add(r, a, b);

    r.v.from(); // Convert back from montgomery form
    
    bool same = true;    
    for(int i = 0; i < 8; ++i) {
        uint32_t expected = (i == 0) ? 2 : 0;
        if(r[i] != expected) {
            same = false;
        }
    }
    *ok = same;
}
#endif

TEST(BN128_FR, add)
{
    int *d_ok = nullptr;
    int h_ok = 0;
    cudaMalloc(&d_ok, sizeof(int));
    cudaMemset(d_ok, 0, sizeof(int));

    kernel_fr_add_one_one<<<1,1>>>(d_ok);
    cudaDeviceSynchronize();
    cudaMemcpy(&h_ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_ok);

    EXPECT_EQ(h_ok, 1);
}

// =====================
// Fq (Base Field) Tests
// =====================
__global__ void kernel_fq_add_one_one(int* ok);

#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
__global__ void kernel_fq_add_one_one(int* ok)
{
    BN128GPUBaseField::Element a;
    BN128GPUBaseField::Element b;
    BN128GPUBaseField::Element r;

    a[0] = 1;
    b[0] = 1;
    for(int i = 1; i < 8; ++i) {
        a[i] = 0;
        b[i] = 0;
    }    
    a.v.to(); // Convert to montgomery form
    b.v.to(); // Convert to montgomery form

    BN128GPUBaseField::add(r, a, b);

    r.v.from(); // Convert back from montgomery form
    
    bool same = true;    
    for(int i = 0; i < 8; ++i) {
        uint32_t expected = (i == 0) ? 2 : 0;
        if(r[i] != expected) {
            same = false;
        }
    }
    *ok = same;
}
#endif

TEST(BN128_FQ, add)
{
    int *d_ok = nullptr;
    int h_ok = 0;
    cudaMalloc(&d_ok, sizeof(int));
    cudaMemset(d_ok, 0, sizeof(int));

    kernel_fq_add_one_one<<<1,1>>>(d_ok);
    cudaDeviceSynchronize();
    cudaMemcpy(&h_ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_ok);

    EXPECT_EQ(h_ok, 1);
}

// =====================
// MSM (Multi-Scalar Multiplication) GPU Test
// =====================

TEST(BN128_MSM, msm) {
    // Use CPU curve for computing expected result
    AltBn128::G1PointAffine& G = AltBn128::G1.oneAffine();
    
    // Create points: [G, 2G, 4G, 8G]
    // With large 253-bit scalars (same as CPU test)
    // MSM result: s0*G + s1*(2G) + s2*(4G) + s3*(8G) = (s0 + 2*s1 + 4*s2 + 8*s3)*G
    const size_t npoints = 4;
    const size_t scalarSize = 32;  // 256-bit scalars
    PointAffineGPU* h_points = new PointAffineGPU[npoints];
    BN128GPUScalarField::Element* h_scalars = new BN128GPUScalarField::Element[npoints];
    
    // Compute points: G, 2G, 4G, 8G using CPU
    AltBn128::G1Point P;
    AltBn128::G1PointAffine P_affine;
    AltBn128::G1.copy(P, G);  // P = G
    
    for (size_t i = 0; i < npoints; i++) {
        AltBn128::G1.copy(P_affine, P);
        memcpy(&h_points[i].x, &P_affine.x, sizeof(AltBn128::F1Element));
        memcpy(&h_points[i].y, &P_affine.y, sizeof(AltBn128::F1Element));
        AltBn128::G1.dbl(P, P);
    }
    
    // Large 253-bit scalars (same as CPU multiexp test)
    const char* scalarStrs[4] = {
        "5708990770823839524233143877797980545530985996",
        "8563486156235759286349715816696970818296478975",
        "9234567890123456789012345678901234567890123456",
        "10876543210987654321098765432109876543210987654"
    };
    
    // Parse scalars and convert to little-endian format for GPU
    AltBn128::FrElement rawScalars[4];
    for (size_t i = 0; i < npoints; i++) {
        AltBn128::Fr.fromString(rawScalars[i], scalarStrs[i], 10);
        // Fr stores in Montgomery form internally, but we need raw LE for GPU
        // Convert to big-endian bytes, then reverse to little-endian
        uint8_t beBytes[scalarSize];
        AltBn128::Fr.toRprBE(rawScalars[i], beBytes, scalarSize);
        // Reverse to little-endian (GPU MSM expects LE)
        uint8_t leBytes[scalarSize];
        for (size_t j = 0; j < scalarSize; j++) {
            leBytes[j] = beBytes[scalarSize - 1 - j];
        }
        memcpy(&h_scalars[i], leBytes, scalarSize);
    }
    
    // ========== GPU MSM ==========
    PointJacobianGPU gpu_result;
    memset(&gpu_result, 0, sizeof(gpu_result));
    
    MSM_BN128_GPU::msm(gpu_result, h_points, h_scalars, npoints, false);
    
    // ========== CPU verification ==========
    // Compute combined scalar: s0 + 2*s1 + 4*s2 + 8*s3
    AltBn128::FrElement combinedScalar;
    AltBn128::Fr.fromUI(combinedScalar, 0);
    
    for (size_t i = 0; i < npoints; i++) {
        AltBn128::FrElement powerOfTwo;
        AltBn128::Fr.fromUI(powerOfTwo, 1ULL << i);
        AltBn128::FrElement term;
        AltBn128::Fr.mul(term, rawScalars[i], powerOfTwo);
        AltBn128::Fr.add(combinedScalar, combinedScalar, term);
    }
    
    // Convert combined scalar to little-endian bytes
    uint8_t combinedBE[scalarSize];
    AltBn128::Fr.toRprBE(combinedScalar, combinedBE, scalarSize);
    uint8_t combinedLE[scalarSize];
    for (size_t j = 0; j < scalarSize; j++) {
        combinedLE[j] = combinedBE[scalarSize - 1 - j];
    }
    
    // Compute expected: (s0 + 2*s1 + 4*s2 + 8*s3) * G
    AltBn128::G1Point cpu_result;
    AltBn128::G1.mulByScalar(cpu_result, G, combinedLE, scalarSize);
    
    // Convert CPU result to affine
    AltBn128::G1PointAffine cpu_affine;
    AltBn128::G1.copy(cpu_affine, cpu_result);
    
    // Convert GPU result (Jacobian) to affine using CPU field operations
    // GPU Jacobian: affine_x = X/Z^2, affine_y = Y/Z^3
    
    AltBn128::F1Element gpu_X, gpu_Y, gpu_Z;
    memcpy(&gpu_X, &gpu_result.X, sizeof(AltBn128::F1Element));
    memcpy(&gpu_Y, &gpu_result.Y, sizeof(AltBn128::F1Element));
    memcpy(&gpu_Z, &gpu_result.Z, sizeof(AltBn128::F1Element));
    
    // Compute Z^2 and Z^3
    AltBn128::F1Element z2, z3, z2_inv, z3_inv;
    AltBn128::F1.square(z2, gpu_Z);
    AltBn128::F1.mul(z3, z2, gpu_Z);
    
    // Compute inverses
    AltBn128::F1.inv(z2_inv, z2);
    AltBn128::F1.inv(z3_inv, z3);
    
    // Compute affine coordinates
    AltBn128::F1Element gpu_affine_x, gpu_affine_y;
    AltBn128::F1.mul(gpu_affine_x, gpu_X, z2_inv);
    AltBn128::F1.mul(gpu_affine_y, gpu_Y, z3_inv);
    
    // Compare with CPU affine result
    bool x_eq = AltBn128::F1.eq(gpu_affine_x, cpu_affine.x);
    bool y_eq = AltBn128::F1.eq(gpu_affine_y, cpu_affine.y);
    
    EXPECT_TRUE(x_eq) << "GPU X coordinate does not match CPU";
    EXPECT_TRUE(y_eq) << "GPU Y coordinate does not match CPU";
    
    if (!x_eq || !y_eq) {
        // Print both results for debugging
        const uint32_t* gx = reinterpret_cast<const uint32_t*>(&gpu_affine_x);
        const uint32_t* gy = reinterpret_cast<const uint32_t*>(&gpu_affine_y);
        const uint32_t* cx = reinterpret_cast<const uint32_t*>(&cpu_affine.x);
        const uint32_t* cy = reinterpret_cast<const uint32_t*>(&cpu_affine.y);
        
        printf("GPU affine X = %08x%08x%08x%08x%08x%08x%08x%08x\n",
               gx[7], gx[6], gx[5], gx[4], gx[3], gx[2], gx[1], gx[0]);
        printf("CPU affine X = %08x%08x%08x%08x%08x%08x%08x%08x\n",
               cx[7], cx[6], cx[5], cx[4], cx[3], cx[2], cx[1], cx[0]);
        printf("GPU affine Y = %08x%08x%08x%08x%08x%08x%08x%08x\n",
               gy[7], gy[6], gy[5], gy[4], gy[3], gy[2], gy[1], gy[0]);
        printf("CPU affine Y = %08x%08x%08x%08x%08x%08x%08x%08x\n",
               cy[7], cy[6], cy[5], cy[4], cy[3], cy[2], cy[1], cy[0]);
    }
    
    delete[] h_points;
    delete[] h_scalars;
}

// =====================
// NTT GPU Tests
// =====================

TEST(BN128_NTT_GPU_TEST, ntt_then_intt_roundtrip) {
    // Test: NTT followed by INTT should recover the original data
    const uint32_t lg_n = 4;
    const uint64_t n = 1ULL << lg_n;
    
    // Use CPU field to initialize data properly
    RawFr field;
    
    // Allocate host memory (RawFr::Element has same layout as GPU element)
    RawFr::Element* h_data = new RawFr::Element[n];
    RawFr::Element* h_original = new RawFr::Element[n];
    
    // Initialize data: data[i] = i
    for (uint64_t i = 0; i < n; i++) {
        field.fromUI(h_data[i], i);
        field.copy(h_original[i], h_data[i]);
    }
    
    // Cast to GPU type (same memory layout)
    BN128GPUScalarField::Element* gpu_data = reinterpret_cast<BN128GPUScalarField::Element*>(h_data);
    
    // Apply NTT then INTT
    NTT_BN128_GPU::ntt(gpu_data, lg_n);
    NTT_BN128_GPU::intt(gpu_data, lg_n);
        
    // Verify result matches original
    bool all_match = true;
    for (uint64_t i = 0; i < n; i++) {
        if (!field.eq(h_data[i], h_original[i])) {
            all_match = false;
            printf("Mismatch at index %lu: expected %s, got %s\n", i,
                   field.toString(h_original[i], 10).c_str(),
                   field.toString(h_data[i], 10).c_str());
        }
    }
    
    EXPECT_TRUE(all_match) << "NTT->INTT roundtrip failed";
    
    delete[] h_data;
    delete[] h_original;
}

TEST(BN128_NTT_GPU_TEST, intt_then_ntt_roundtrip) {
    // Test: INTT followed by NTT should recover the original data
    const uint32_t lg_n = 4;
    const uint64_t n = 1ULL << lg_n;
    
    RawFr field;
    
    RawFr::Element* h_data = new RawFr::Element[n];
    RawFr::Element* h_original = new RawFr::Element[n];
    
    // Initialize data: data[i] = i
    for (uint64_t i = 0; i < n; i++) {
        field.fromUI(h_data[i], i);
        field.copy(h_original[i], h_data[i]);
    }
    
    BN128GPUScalarField::Element* gpu_data = reinterpret_cast<BN128GPUScalarField::Element*>(h_data);
    
    // Apply INTT then NTT
    NTT_BN128_GPU::intt(gpu_data, lg_n);
    NTT_BN128_GPU::ntt(gpu_data, lg_n);
    
    // Verify result matches original
    bool all_match = true;
    for (uint64_t i = 0; i < n; i++) {
        if (!field.eq(h_data[i], h_original[i])) {
            all_match = false;
            printf("Mismatch at index %lu: expected %s, got %s\n", i,
                   field.toString(h_original[i], 10).c_str(),
                   field.toString(h_data[i], 10).c_str());
        }
    }
    
    EXPECT_TRUE(all_match) << "INTT->NTT roundtrip failed";
    
    delete[] h_data;
    delete[] h_original;
}

TEST(BN128_NTT_GPU_TEST, ntt_linearity) {
    // Test: NTT(a + b) == NTT(a) + NTT(b)  (NTT is a linear operation)
    const uint32_t lg_n = 4;
    const uint64_t n = 1ULL << lg_n;
    
    RawFr field;
    
    RawFr::Element* h_a = new RawFr::Element[n];
    RawFr::Element* h_b = new RawFr::Element[n];
    RawFr::Element* h_a_plus_b = new RawFr::Element[n];
    
    // Initialize vectors a and b
    for (uint64_t i = 0; i < n; i++) {
        field.fromUI(h_a[i], i + 1);           // a = [1, 2, 3, ..., 16]
        field.fromUI(h_b[i], (i * 7) % 13);    // b = different pattern
        field.add(h_a_plus_b[i], h_a[i], h_b[i]);
    }
    
    // Cast to GPU type
    BN128GPUScalarField::Element* gpu_a = reinterpret_cast<BN128GPUScalarField::Element*>(h_a);
    BN128GPUScalarField::Element* gpu_b = reinterpret_cast<BN128GPUScalarField::Element*>(h_b);
    BN128GPUScalarField::Element* gpu_a_plus_b = reinterpret_cast<BN128GPUScalarField::Element*>(h_a_plus_b);
    
    // Compute NTT(a), NTT(b), NTT(a+b)
    NTT_BN128_GPU::ntt(gpu_a, lg_n);
    NTT_BN128_GPU::ntt(gpu_b, lg_n);
    NTT_BN128_GPU::ntt(gpu_a_plus_b, lg_n);
    
    // Verify: NTT(a+b) == NTT(a) + NTT(b)
    bool all_match = true;
    for (uint64_t i = 0; i < n; i++) {
        RawFr::Element expected_sum;
        field.add(expected_sum, h_a[i], h_b[i]);
        
        if (!field.eq(h_a_plus_b[i], expected_sum)) {
            all_match = false;
            printf("Linearity failed at index %lu\n", i);
        }
    }
    
    EXPECT_TRUE(all_match) << "NTT linearity test failed";
    
    delete[] h_a;
    delete[] h_b;
    delete[] h_a_plus_b;
}

TEST(BN128_NTT_GPU_TEST, ntt_gpu_vs_cpu) {
    // Test: GPU NTT result should match CPU FFT result
    RawFr field;
    const uint32_t lg_n = 4;
    const uint64_t n = 1ULL << lg_n;
    
    // Allocate memory
    RawFr::Element* h_gpu_data = new RawFr::Element[n];
    std::vector<RawFr::Element> cpu_data(n);
    
    // Initialize both with same data
    for (uint64_t i = 0; i < n; i++) {
        field.fromUI(cpu_data[i], i);
        field.copy(h_gpu_data[i], cpu_data[i]);
    }
    
    // Run GPU NTT
    BN128GPUScalarField::Element* gpu_data = reinterpret_cast<BN128GPUScalarField::Element*>(h_gpu_data);
    NTT_BN128_GPU::ntt(gpu_data, lg_n);
    
    // Run CPU FFT
    FFT<RawFr> fft(n);
    fft.fft(cpu_data.data(), n);
    
    // Compare results
    bool all_match = true;
    for (uint64_t i = 0; i < n; i++) {
        if (!field.eq(h_gpu_data[i], cpu_data[i])) {
            all_match = false;
            printf("Index %lu mismatch:\n", i);
            printf("  GPU: %s\n", field.toString(h_gpu_data[i], 16).c_str());
            printf("  CPU: %s\n", field.toString(cpu_data[i], 16).c_str());
        }
    }
    
    EXPECT_TRUE(all_match) << "GPU NTT does not match CPU FFT";
    
    delete[] h_gpu_data;
}

// =====================
// Device Pointer NTT/MSM Tests
// =====================

// Extern declarations for device pointer functions
extern "C" void ntt_bn128_gpu_dev_ptr(void* d_data, uint32_t lg_n);
extern "C" void intt_bn128_gpu_dev_ptr(void* d_data, uint32_t lg_n);
extern "C" void msm_bn128_gpu_dev_ptr(void* out, const void* d_points, const void* d_scalars, size_t npoints, bool mont);

// Also declare the host-pointer versions for comparison
extern "C" void ntt_bn128_gpu(void* data, uint32_t lg_n);
extern "C" void intt_bn128_gpu(void* data, uint32_t lg_n);
extern "C" void msm_bn128_gpu(void* out, const void* points, const void* scalars, size_t npoints, bool mont);

TEST(BN128_NTT_DEV_PTR, ntt_dev_ptr_vs_host_ptr) {
    // Test: NTT with device pointer should produce same result as host pointer version
    const uint32_t lg_n = 10;
    const uint64_t n = 1ULL << lg_n;
    
    RawFr field;
    
    RawFr::Element* h_data_host = new RawFr::Element[n];
    RawFr::Element* h_data_dev = new RawFr::Element[n];
    
    for (uint64_t i = 0; i < n; i++) {
        field.fromUI(h_data_host[i], i + 1);
        field.copy(h_data_dev[i], h_data_host[i]);
    }
    
    ntt_bn128_gpu(h_data_host, lg_n);
    
    void* d_data;
    CHECKCUDAERR(cudaMalloc(&d_data, n * sizeof(RawFr::Element)));
    CHECKCUDAERR(cudaMemcpy(d_data, h_data_dev, n * sizeof(RawFr::Element), cudaMemcpyHostToDevice));
    
    ntt_bn128_gpu_dev_ptr(d_data, lg_n);
    
    CHECKCUDAERR(cudaMemcpy(h_data_dev, d_data, n * sizeof(RawFr::Element), cudaMemcpyDeviceToHost));
    CHECKCUDAERR(cudaFree(d_data));
    
    // Compare
    bool all_match = true;
    for (uint64_t i = 0; i < n; i++) {
        if (!field.eq(h_data_host[i], h_data_dev[i])) {
            all_match = false;
            printf("NTT dev_ptr mismatch at index %lu: host=%s, dev=%s\n", i,
                   field.toString(h_data_host[i], 10).c_str(),
                   field.toString(h_data_dev[i], 10).c_str());
            if (i > 5) break;  // Limit output
        }
    }
    
    EXPECT_TRUE(all_match) << "NTT device pointer version differs from host pointer version";
    
    delete[] h_data_host;
    delete[] h_data_dev;
}

TEST(BN128_NTT_DEV_PTR, intt_dev_ptr_vs_host_ptr) {
    const uint32_t lg_n = 10;
    const uint64_t n = 1ULL << lg_n;
    
    RawFr field;
    
    RawFr::Element* h_data_host = new RawFr::Element[n];
    RawFr::Element* h_data_dev = new RawFr::Element[n];
    
    for (uint64_t i = 0; i < n; i++) {
        field.fromUI(h_data_host[i], i + 1);
        field.copy(h_data_dev[i], h_data_host[i]);
    }
    
    intt_bn128_gpu(h_data_host, lg_n);
    
    void* d_data;
    CHECKCUDAERR(cudaMalloc(&d_data, n * sizeof(RawFr::Element)));
    CHECKCUDAERR(cudaMemcpy(d_data, h_data_dev, n * sizeof(RawFr::Element), cudaMemcpyHostToDevice));
    
    intt_bn128_gpu_dev_ptr(d_data, lg_n);
    
    CHECKCUDAERR(cudaMemcpy(h_data_dev, d_data, n * sizeof(RawFr::Element), cudaMemcpyDeviceToHost));
    CHECKCUDAERR(cudaFree(d_data));
    
    // Compare
    bool all_match = true;
    for (uint64_t i = 0; i < n; i++) {
        if (!field.eq(h_data_host[i], h_data_dev[i])) {
            all_match = false;
            printf("INTT dev_ptr mismatch at index %lu\n", i);
            if (i > 5) break;
        }
    }
    
    EXPECT_TRUE(all_match) << "INTT device pointer version differs from host pointer version";
    
    delete[] h_data_host;
    delete[] h_data_dev;
}

TEST(BN128_NTT_DEV_PTR, ntt_intt_roundtrip_dev_ptr) {
    // Test: NTT followed by INTT using device pointers should recover original data
    const uint32_t lg_n = 12;
    const uint64_t n = 1ULL << lg_n;
    
    RawFr field;
    
    RawFr::Element* h_original = new RawFr::Element[n];
    RawFr::Element* h_result = new RawFr::Element[n];
    
    for (uint64_t i = 0; i < n; i++) {
        field.fromUI(h_original[i], (i * 17 + 5) % 1000000);
    }
    
    void* d_data;
    CHECKCUDAERR(cudaMalloc(&d_data, n * sizeof(RawFr::Element)));
    CHECKCUDAERR(cudaMemcpy(d_data, h_original, n * sizeof(RawFr::Element), cudaMemcpyHostToDevice));
    
    ntt_bn128_gpu_dev_ptr(d_data, lg_n);
    intt_bn128_gpu_dev_ptr(d_data, lg_n);
    
    CHECKCUDAERR(cudaMemcpy(h_result, d_data, n * sizeof(RawFr::Element), cudaMemcpyDeviceToHost));
    CHECKCUDAERR(cudaFree(d_data));
    
    // Verify roundtrip
    bool all_match = true;
    for (uint64_t i = 0; i < n; i++) {
        if (!field.eq(h_original[i], h_result[i])) {
            all_match = false;
            printf("Roundtrip mismatch at index %lu: expected=%s, got=%s\n", i,
                   field.toString(h_original[i], 10).c_str(),
                   field.toString(h_result[i], 10).c_str());
            if (i > 5) break;
        }
    }
    
    EXPECT_TRUE(all_match) << "NTT->INTT roundtrip with device pointers failed";
    
    delete[] h_original;
    delete[] h_result;
}

TEST(BN128_MSM_DEV_PTR, msm_dev_ptr_vs_host_ptr) {
    // Test: MSM with device pointers should produce same result as host pointer version
    AltBn128::G1PointAffine& G = AltBn128::G1.oneAffine();
    
    const size_t npoints = 64;
    const size_t scalarSize = 32;
    
    PointAffineGPU* h_points = new PointAffineGPU[npoints];
    BN128GPUScalarField::Element* h_scalars = new BN128GPUScalarField::Element[npoints];
    
    // Generate points: G, 2G, 3G, ..., nG
    AltBn128::G1Point P;
    AltBn128::G1PointAffine P_affine;
    AltBn128::G1.copy(P, G);
    
    for (size_t i = 0; i < npoints; i++) {
        AltBn128::G1.copy(P_affine, P);
        memcpy(&h_points[i].x, &P_affine.x, sizeof(AltBn128::F1Element));
        memcpy(&h_points[i].y, &P_affine.y, sizeof(AltBn128::F1Element));
        AltBn128::G1Point temp;
        AltBn128::G1.add(temp, P, G);
        AltBn128::G1.copy(P, temp);
    }
    
    // Generate scalars: small values for simplicity (in little-endian)
    for (size_t i = 0; i < npoints; i++) {
        AltBn128::FrElement scalar;
        AltBn128::Fr.fromUI(scalar, (i + 1) * 1000);
        
        uint8_t beBytes[scalarSize];
        AltBn128::Fr.toRprBE(scalar, beBytes, scalarSize);
        uint8_t leBytes[scalarSize];
        for (size_t j = 0; j < scalarSize; j++) {
            leBytes[j] = beBytes[scalarSize - 1 - j];
        }
        memcpy(&h_scalars[i], leBytes, scalarSize);
    }
    
    // Run host-pointer version
    PointJacobianGPU host_result;
    memset(&host_result, 0, sizeof(host_result));
    msm_bn128_gpu(&host_result, h_points, h_scalars, npoints, false);
    
    // Allocate device memory
    void* d_points;
    void* d_scalars;
    CHECKCUDAERR(cudaMalloc(&d_points, npoints * sizeof(PointAffineGPU)));
    CHECKCUDAERR(cudaMalloc(&d_scalars, npoints * sizeof(BN128GPUScalarField::Element)));
    CHECKCUDAERR(cudaMemcpy(d_points, h_points, npoints * sizeof(PointAffineGPU), cudaMemcpyHostToDevice));
    CHECKCUDAERR(cudaMemcpy(d_scalars, h_scalars, npoints * sizeof(BN128GPUScalarField::Element), cudaMemcpyHostToDevice));
    
    // Run device-pointer version
    PointJacobianGPU dev_result;
    memset(&dev_result, 0, sizeof(dev_result));
    msm_bn128_gpu_dev_ptr(&dev_result, d_points, d_scalars, npoints, false);
    
    CHECKCUDAERR(cudaFree(d_points));
    CHECKCUDAERR(cudaFree(d_scalars));
    
    // Compare Jacobian coordinates
    bool match = true;
    
    // Compare X, Y, Z fields
    AltBn128::F1Element host_X, host_Y, host_Z;
    AltBn128::F1Element dev_X, dev_Y, dev_Z;
    memcpy(&host_X, &host_result.X, sizeof(AltBn128::F1Element));
    memcpy(&host_Y, &host_result.Y, sizeof(AltBn128::F1Element));
    memcpy(&host_Z, &host_result.Z, sizeof(AltBn128::F1Element));
    memcpy(&dev_X, &dev_result.X, sizeof(AltBn128::F1Element));
    memcpy(&dev_Y, &dev_result.Y, sizeof(AltBn128::F1Element));
    memcpy(&dev_Z, &dev_result.Z, sizeof(AltBn128::F1Element));
    
    // Convert both to affine and compare
    AltBn128::F1Element host_z2, host_z3, dev_z2, dev_z3;
    AltBn128::F1.square(host_z2, host_Z);
    AltBn128::F1.mul(host_z3, host_z2, host_Z);
    AltBn128::F1.square(dev_z2, dev_Z);
    AltBn128::F1.mul(dev_z3, dev_z2, dev_Z);
    
    AltBn128::F1Element host_z2_inv, host_z3_inv, dev_z2_inv, dev_z3_inv;
    AltBn128::F1.inv(host_z2_inv, host_z2);
    AltBn128::F1.inv(host_z3_inv, host_z3);
    AltBn128::F1.inv(dev_z2_inv, dev_z2);
    AltBn128::F1.inv(dev_z3_inv, dev_z3);
    
    AltBn128::F1Element host_affine_x, host_affine_y, dev_affine_x, dev_affine_y;
    AltBn128::F1.mul(host_affine_x, host_X, host_z2_inv);
    AltBn128::F1.mul(host_affine_y, host_Y, host_z3_inv);
    AltBn128::F1.mul(dev_affine_x, dev_X, dev_z2_inv);
    AltBn128::F1.mul(dev_affine_y, dev_Y, dev_z3_inv);
    
    if (!AltBn128::F1.eq(host_affine_x, dev_affine_x)) {
        match = false;
        printf("MSM dev_ptr X mismatch\n");
    }
    if (!AltBn128::F1.eq(host_affine_y, dev_affine_y)) {
        match = false;
        printf("MSM dev_ptr Y mismatch\n");
    }
    
    EXPECT_TRUE(match) << "MSM device pointer version differs from host pointer version";
    
    delete[] h_points;
    delete[] h_scalars;
}

int main(int argc, char **argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
