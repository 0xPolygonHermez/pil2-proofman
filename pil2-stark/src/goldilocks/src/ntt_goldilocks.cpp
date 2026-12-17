#include "ntt_goldilocks.hpp"

//Explicar extend parameter
//Explicar inverse parameter
//Extension parameter

static inline uint64_t BR(uint64_t x, uint64_t domainPow)
{
    x = (x >> 16) | (x << 16);                              //swaps 32bit halves of x
    x = ((x & 0xFF00FF00) >> 8) | ((x & 0x00FF00FF) << 8);  //swaps 16bit halves of 32bit halves
    x = ((x & 0xF0F0F0F0) >> 4) | ((x & 0x0F0F0F0F) << 4);  //swaps 8bit halves of 16bit halves
    x = ((x & 0xCCCCCCCC) >> 2) | ((x & 0x33333333) << 2);  //swaps 4bit halves of 8bit halves
    return (((x & 0xAAAAAAAA) >> 1) | ((x & 0x55555555) << 1)) >> (32 - domainPow); //swaps 2bit halves of 4bit halves
}

/**
 * @brief Iterations of the NTT algorithm
 * 
 * @param dst destination pointer
 * @param src source pointer
 * @param nrows number of rows (power of 2)
 * @param offset_cols offset of the first column considered
 * @param ncols number of columns considered
 * @param ncols_all total number of columns
 * @param nphase number of phases of the NTT
 * @param aux auxiliary buffer
 * @param inverse if true, computes the inverse NTT
 * @param extend if true, multiplies the result by r_ (adoc optimization for the LDE)
 * @param strideSrc, offsetSrc layout of src when it is not dst's (strideSrc 0: dst's)
 * @param final where the last phase writes instead of dst, with its stride and column offset
 * */
void NTT_Goldilocks::NTT_iters(Goldilocks::Element *dst, Goldilocks::Element *src, uint64_t nrows, uint64_t offset_cols, uint64_t ncols, uint64_t ncols_all, uint64_t nphase, Goldilocks::Element *aux, bool inverse, bool extend, uint64_t strideSrc, uint64_t offsetSrc, Goldilocks::Element *final, uint64_t strideFinal, uint64_t offsetFinal)
{
    Goldilocks::Element *dst_;
    if (dst != NULL)
    {
        dst_ = dst;
    }
    else
    {
        dst_ = src;
    }
    Goldilocks::Element *a = dst_;
    uint64_t strideA = ncols_all;
    uint64_t offsetA = offset_cols;
    Goldilocks::Element *a2 = aux;
    uint64_t strideA2 = ncols;
    uint64_t offsetA2 = 0;
    Goldilocks::Element *tmp;
    uint64_t strideTmp;
    uint64_t offsetTmp;

    uint64_t domainPow = log2(nrows);
    assert(((uint64_t)1 << domainPow) == nrows);
    if (nphase < 1 || domainPow == 0)
    {
        nphase = 1;
    }
    else if (nphase > domainPow)
    {
        nphase = domainPow;
    }
    uint64_t maxBatchPow = s / nphase;
    uint64_t res = s % nphase;
    if (res > 0)
    {
        maxBatchPow += 1;
    }
    bool iseven = true;
    tmp = a;
    strideTmp = strideA;
    offsetTmp = offsetA;
    
    if (nphase % 2 == 1)
    {
        iseven = false;
        tmp = a2;
        strideTmp = strideA2;
        offsetTmp = offsetA2;
    }
    reversePermutation(tmp, strideTmp, offsetTmp, src, strideSrc ? strideSrc : ncols_all, strideSrc ? offsetSrc : offset_cols, nrows, ncols);
    if (iseven == false)
    {
        tmp = a2;
        strideTmp = strideA2;
        offsetTmp = offsetA2;
        a2 = a;
        strideA2 = strideA;
        offsetA2 = offsetA;
        a = tmp;
        strideA = strideTmp;
        offsetA = offsetTmp;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(nThreads);
    uint64_t count = 1;
    for (uint64_t s = 1; s <= domainPow; s += maxBatchPow, ++count)
    {
        if (res > 0 && count == res + 1 && maxBatchPow > 1)
        {
            maxBatchPow -= 1;
        }
        uint64_t sInc = s + maxBatchPow <= domainPow ? maxBatchPow : domainPow - s + 1;
        uint64_t rs = s - 1;
        uint64_t re = domainPow - 1;
        uint64_t rb = 1 << rs;
        uint64_t rm = (1 << (re - rs)) - 1;
        uint64_t batchSize = 1 << sInc;
        uint64_t nBatches = nrows / batchSize;
        // The last phase lands in a2, which the start buffer makes dst, unless redirected to final.
        const bool toFinal = final != NULL && s + maxBatchPow > domainPow;
        Goldilocks::Element *o = toFinal ? final : a2;
        const uint64_t strideO = toFinal ? strideFinal : strideA2;
        const uint64_t offsetO = toFinal ? offsetFinal : offsetA2;

        int chunk1 = nBatches / nThreads;
        if (chunk1 == 0)
        {
            chunk1 = 1;
        }

#pragma omp parallel for schedule(static, chunk1)
        for (uint64_t b = 0; b < nBatches; b++)
        {
            for (uint64_t si = 0; si < sInc; si++)
            {
                uint64_t m = 1 << (s + si);
                uint64_t mdiv2 = m >> 1;
                uint64_t mdiv2i = 1 << si;
                uint64_t mi = mdiv2i * 2;
                for (uint64_t i = 0; i < (batchSize >> 1); i++)
                {
                    uint64_t ki = b * batchSize + (i / mdiv2i) * mi;
                    uint64_t ji = i % mdiv2i;

                    uint64_t offset1 = (ki + ji + mdiv2i) * strideA + offsetA;
                    uint64_t offset2 = (ki + ji) * strideA + offsetA;

                    uint64_t j = (b * batchSize / 2 + i);
                    j = (j & rm) * rb + (j >> (re - rs));
                    j = j % mdiv2;

                    Goldilocks::Element w = root(s + si, j);
                    for (uint64_t k = 0; k < ncols; ++k)
                    {
                        Goldilocks::Element t = w * a[offset1 + k];
                        Goldilocks::Element u = a[offset2 + k];

                        Goldilocks::add(a[offset2 + k], t, u);
                        Goldilocks::sub(a[offset1 + k], u, t);
                    }
                }
            }
            if (s + maxBatchPow <= domainPow || !inverse)
            {
                //case: any phase and not inverse
                for (uint64_t x = 0; x < batchSize; x++)
                {
                    uint64_t offset_a2 = (x * nBatches + b) * strideO + offsetO;
                    uint64_t offset_a = (b * batchSize + x) * strideA + offsetA;
                    std::memcpy(&o[offset_a2], &a[offset_a], ncols * sizeof(Goldilocks::Element));
                }
            }
            else
            {
                if (extend)
                {
                    //case: last phase and extend
                    for (uint64_t x = 0; x < batchSize; x++)
                    {
                        uint64_t dsty = intt_idx((x * nBatches + b), nrows);
                        uint64_t offset_a2 = dsty * strideO + offsetO;
                        uint64_t offset_a = (b * batchSize + x) * strideA + offsetA;
                        for (uint64_t k = 0; k < ncols; k++)
                        {
                            Goldilocks::mul(o[offset_a2 + k], a[offset_a + k], r_[dsty]);
                        }
                    }
                }
                else 
                {
                    //case: last phase and inverse
                    assert(inverse);
                    for (uint64_t x = 0; x < batchSize; x++)
                    {
                        uint64_t dsty = intt_idx((x * nBatches + b), nrows);
                        uint64_t offset_a2 = dsty * strideO + offsetO;
                        uint64_t offset_a = (b * batchSize + x) * strideA + offsetA;
                        for (uint64_t k = 0; k < ncols; k++)
                        {
                            Goldilocks::mul(o[offset_a2 + k], a[offset_a + k], powTwoInv[domainPow]);
                        }
                    }
                }
            }
        }
        tmp = a2;
        strideTmp = strideA2;
        offsetTmp = offsetA2;
        a2 = a;
        strideA2 = strideA;
        offsetA2 = offsetA;
        a = tmp;
        strideA = strideTmp;
        offsetA = offsetTmp;
    }
    if (final == NULL && a != dst_)
    {
        if (nrows > 1)
        {
            assert(0); // should never need this copy...
        }
        Goldilocks::parcpy(dst_, a, nrows * ncols, nThreads);
    }
}

void NTT_Goldilocks::NTT(Goldilocks::Element *dst, Goldilocks::Element *src, uint64_t size, uint64_t ncols, Goldilocks::Element *buffer, uint64_t nphase, uint64_t nblock, bool inverse, bool extend)
{
    if (ncols == 0 || size == 0)
    {
        return;
    }
    if (nblock < 1)
    {
        nblock = 1;
    }
    if (nblock > ncols)
    {
        nblock = ncols;
    }

    uint64_t offset_cols = 0;
    uint64_t ncols_block = ncols / nblock;
    uint64_t ncols_res = ncols % nblock;
    uint64_t ncols_alloc = ncols_block;
    if (ncols_res > 0)
    {
        ncols_alloc += 1;
    }
    Goldilocks::Element *aux = NULL;
    if (buffer == NULL)
    {
        aux = (Goldilocks::Element *)malloc(sizeof(Goldilocks::Element) * size * ncols_alloc);
        if(aux == NULL){
            std::cerr << "Error: NTT_Goldilocks::NTT: Memory allocation failed" << std::endl;   
            exit(1);
        }
    }
    else
    {
        aux = buffer;
    }
    
    for (uint64_t ib = 0; ib < nblock; ++ib)
    {
        uint64_t aux_ncols = ncols_block;
        if (ib < ncols_res)
            aux_ncols += 1;
        NTT_Goldilocks::NTT_iters(dst, src, size, offset_cols, aux_ncols, ncols, nphase, aux, inverse, extend);
        offset_cols += aux_ncols;
    }
    if (buffer == NULL)
    {
        free(aux);
    }
}
/**
 * @brief permutation of components of an array in bit-reversal order. If dst==src the permutation is performed on-site.
 *
 * @param dst destination pointer (may be equal to src)
 * @param strideDst stride between consecutive elements of the same column in dst array
 * @param offsetDst offset of the first element of the first column in dst array
 * @param src source pointer
 * @param strideSrc stride between consecutive elements of the same column in src array
 * @param offsetSrc offset of the first element of the first column in src array
 * @param nrows number rows
 * @param ncols number of columns being permuted
 */
void NTT_Goldilocks::reversePermutation(Goldilocks::Element *dst, uint64_t strideDst, uint64_t offsetDst,  Goldilocks::Element *src, uint64_t strideSrc, uint64_t offsetSrc, uint64_t nrows, uint64_t ncols)
{
    uint32_t domainSize = log2(nrows);
    if (dst != src)
    {
        if (extension <= 1)
        {
#pragma omp parallel for schedule(static)
            for (uint64_t i = 0; i < nrows; i++)
            {
                uint64_t r = BR(i, domainSize);
                uint64_t offset_r1 = r * strideSrc + offsetSrc;
                uint64_t offset_i1 = i * strideDst + offsetDst;
                std::memcpy(&dst[offset_i1], &src[offset_r1], ncols * sizeof(Goldilocks::Element));
            }
        }
        else
        {
            //When the source is suposed to be an extension of a vector of size; nrows/extension, then we know that the source is zero from de component nrows/extension to nrows
            uint64_t ext_rows = nrows / extension;

#pragma omp parallel for schedule(static)
            for (uint64_t i = 0; i < nrows; i++)
            {
                uint64_t r = BR(i, domainSize);
                uint64_t offset_r1 = r * strideSrc + offsetSrc;
                uint64_t offset_i1 = i * strideDst + offsetDst;
                if (r < ext_rows)
                {
                    std ::memcpy(&dst[offset_i1], &src[offset_r1], ncols * sizeof(Goldilocks::Element));
                }
                else
                {
                    std::memset(&dst[offset_i1], 0, ncols * sizeof(Goldilocks::Element));
                }
            }
        }
    }
    else
    {
        uint32_t maxth = omp_get_max_threads();
        Goldilocks::Element **tmp_buffers = new Goldilocks::Element*[maxth];
        for (uint32_t i = 0; i < maxth; ++i)
        {
            tmp_buffers[i] = new Goldilocks::Element[ncols];
        }
        if (extension <= 1)
        {
#pragma omp parallel for schedule(static)
            for (uint64_t i = 0; i < nrows; i++)
            {
                uint64_t r = BR(i, domainSize);
                uint64_t offset_r = r * strideSrc + offsetSrc;
                uint64_t offset_i = i * strideDst + offsetDst;
                if (r < i)
                {
                    Goldilocks::Element* tmp = tmp_buffers[omp_get_thread_num()];
                    std::memcpy(&tmp[0], &src[offset_r], ncols * sizeof(Goldilocks::Element));
                    std::memcpy(&dst[offset_r], &src[offset_i], ncols * sizeof(Goldilocks::Element));
                    std::memcpy(&dst[offset_i], &tmp[0], ncols * sizeof(Goldilocks::Element));
                }
            }
        }
        else
        {
            //When the source is suposed to be an extension of a vector of size; nrows/extension, then we know that the source is zero from de component nrows/extension to nrows
            uint64_t ext_rows = nrows / extension;

#pragma omp parallel for schedule(static)
            for (uint64_t i = 0; i < nrows; i++)
            {
                uint64_t r = BR(i, domainSize);
                uint64_t offset_r = r * strideSrc + offsetSrc;
                uint64_t offset_i = i * strideDst + offsetDst;
                if (r < ext_rows)
                {
                    Goldilocks::Element* tmp = tmp_buffers[omp_get_thread_num()];
                    std::memcpy(&tmp[0], &src[offset_r], ncols * sizeof(Goldilocks::Element));
                    std::memcpy(&dst[offset_r], &src[offset_i], ncols * sizeof(Goldilocks::Element));
                    std::memcpy(&dst[offset_i], &tmp[0], ncols * sizeof(Goldilocks::Element));
                }
                else
                {
                    std::memset(&dst[offset_i], 0, ncols * sizeof(Goldilocks::Element));
                }
            }

        }
        for (uint32_t i = 0; i < maxth; ++i)
        {
            delete[] tmp_buffers[i];
        }
        delete[] tmp_buffers;
    }
}

void NTT_Goldilocks::LDE(Goldilocks::Element *output, Goldilocks::Element *input, uint64_t N_Extended, uint64_t N, uint64_t ncols, Goldilocks::Element *buffer, uint64_t nphase, uint64_t nblock)
{
    if (N == 0 || ncols == 0) {
        return;
    }

    NTT_Goldilocks ntt_extension(N_Extended, nThreads, N_Extended / N);

    // The NTT works one column block at a time, so the scratch is one block wide.
    if (nblock < 1) nblock = 1;
    if (nblock > ncols) nblock = ncols;
    Goldilocks::Element *tmp = NULL;
    if (buffer == NULL)
    {
        tmp = (Goldilocks::Element *)malloc(N_Extended * ((ncols + nblock - 1) / nblock) * sizeof(Goldilocks::Element));
        if(tmp == NULL){
            std::cerr << "Error: NTT_Goldilocks::LDE: Memory allocation failed" << std::endl;
            exit(1);
        }
    }
    else
    {
        tmp = buffer;
    }
    // TODO: Pre-compute r
    if (r == NULL)
    {
        computeR(N);
    }

    INTT(output, input, N, ncols, tmp, nphase, nblock, true);
    ntt_extension.NTT(output, output, N_Extended, ncols, tmp, nphase, nblock);

    if (buffer == NULL)
    {
        free(tmp);
    }
//#endif
}

// LDE of LDE_BLOCK_COLS columns at a time, so the scratch does not grow with ncols. `input` may be
// `output` itself (its first N rows): a block's columns are read before any of them is written, and no
// other block's columns are touched.
void NTT_Goldilocks::NTTBlockedInPlace(Goldilocks::Element *buf, uint64_t size, uint64_t ncols, uint64_t blockCols, Goldilocks::Element *scratch)
{
    static_assert(NUM_PHASES % 2 == 1, "the bit reversal must land in aux, not on the strided source");
    assert(size >= (1ull << NUM_PHASES));
    Goldilocks::Element *P = scratch;
    Goldilocks::Element *Q = scratch + size * blockCols;
    for (uint64_t c0 = 0; c0 < ncols; c0 += blockCols)
    {
        const uint64_t cw = std::min<uint64_t>(blockCols, ncols - c0);
        // Reads the block's columns of `buf`, writes them back in the last phase; other columns are untouched.
        NTT_iters(P, buf, size, 0, cw, cw, NUM_PHASES, Q, false, false, ncols, c0, buf, ncols, c0);
    }
}

void NTT_Goldilocks::LDEBlocked(Goldilocks::Element *output, Goldilocks::Element *input, uint64_t N_Extended, uint64_t N, uint64_t ncols, Goldilocks::Element *scratch)
{
    if (ncols <= LDE_BLOCK_COLS)
    {
        LDE(output, input, N_Extended, N, ncols, scratch);
        return;
    }
    if (r == NULL)
    {
        computeR(N);
    }
    static_assert(NUM_PHASES % 2 == 1, "the extension's bit reversal must not land on its source");
    assert(N_Extended >= (1ull << NUM_PHASES));
    NTT_Goldilocks ntt_extension(N_Extended, nThreads, N_Extended / N);
    Goldilocks::Element *P = scratch;
    Goldilocks::Element *Q = scratch + N_Extended * LDE_BLOCK_COLS;
    for (uint64_t c0 = 0; c0 < ncols; c0 += LDE_BLOCK_COLS)
    {
        const uint64_t cw = std::min<uint64_t>(LDE_BLOCK_COLS, ncols - c0);
        // INTT straight off the block's columns of `input`; the coefficients stay in P or Q.
        // INTT reading the block's columns straight off `input`; the coefficients land in P.
        NTT_iters(P, input, N, 0, cw, cw, NUM_PHASES, Q, true, true, ncols, c0);
        // The extension's last phase writes the block's columns of `output`. With an odd phase count
        // the bit reversal writes aux, so Q: the zero-padded permutation cannot run in place on P.
        ntt_extension.NTT_iters(P, P, N_Extended, 0, cw, cw, NUM_PHASES, Q, false, false, 0, 0, output, ncols, c0);
    }
}
