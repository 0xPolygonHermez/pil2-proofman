#ifndef MSM_WINDOW_HPP
#define MSM_WINDOW_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The np to build sppark's msm_t with for an MSM of `npoints`: msm_t picks its window as
// wbits = min(lg2(np + np/2) - 8, 18), a bit or two below the fastest from 2^16 to ~10M points on
// current GPUs; this np makes it pick the faster one. Below 2^16 points sppark's own window stays.
inline size_t msm_window_points(size_t npoints) {
    if (npoints < (size_t(1) << 16)) {
        return npoints;
    }
    uint32_t lg = 0;
    for (size_t n = npoints + npoints / 2; n >>= 1;) lg++;
    const uint32_t wbits = npoints < (size_t(1) << 21)   ? 14
                           : npoints < (size_t(1) << 22) ? 16
                                                         : std::min<uint32_t>(lg - 7, 17);
    return ((size_t(1) << (wbits + 8)) * 2 + 2) / 3;
}

#endif
