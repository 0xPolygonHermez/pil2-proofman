#ifndef GATE_BANDS_HPP
#define GATE_BANDS_HPP

// Rebuilding a hash gate's interior trace cells from its boundary cells.
//
// `getWitnessTrace` can only place values the circom witness carries. A gate's interiors are a
// pure function of its inputs, and those inputs are boundary cells the map already places, so
// they are recomputed here rather than routed through the witness.
//
// A band's layout is fixed per gate shape, so the exec file records only where each band starts
// and which shape it is. See GateBand in plonk2pil/r1cs/types.rs.

#include <cstdint>
#include <climits>
#include "goldilocks_base_field.hpp"
#include "../exec_layout.hpp"

// Mirrors GateBandKind. Serialized, so these are a wire format: append, never renumber.
// 1..=8 and 12 were the retired Poseidon kinds: never reuse them.
enum GateBandKind : uint64_t {
    // 56-row blocks hosting LANES permutations. Neither LANES nor the band width is per band --
    // both are the air's, and both arrive packed in the band section's aux word: LANES in the low
    // 32 bits, the a[]/S[] band width in the high 32. The band is there because it is not a
    // constant (18 on the aggregator, 27 on the compressor) and it fixes where every lane column
    // starts.
    GB_BLAKE3_NODE = 9,
    GB_BLAKE3_COMPRESS_CHUNK = 10,
    GB_BLAKE3_COMPRESS_PARENT = 11,
};

namespace gate_bands {

// constexpr so device code can use these without a __device__ duplicate.
constexpr bool is_blake3(uint64_t kind) {
    return kind >= GB_BLAKE3_NODE && kind <= GB_BLAKE3_COMPRESS_PARENT;
}

// Every kind this build can expand; callers reject any other.
constexpr bool is_known_kind(uint64_t kind) {
    return is_blake3(kind);
}

// Which back-end expands a band. A setup is ONE hash family, so this is an air-wide property --
// but it is derived from the bands rather than declared, so `Mixed` exists to be rejected: each
// back-end skips kinds it does not own, and a mixed list would leave the other family's bands
// unwritten rather than failing.
enum class Family : uint64_t {
    None = 0,      // no bands at all
    // 1 was Poseidon: retired.
    Blake3 = 2,
    Mixed = 3,     // never valid; a band list must be one family
};

// Only meaningful for a kind `is_known_kind` accepts.
constexpr Family family_of(uint64_t kind) { return is_blake3(kind) ? Family::Blake3 : Family::None; }

inline Family family_of_bands(const uint64_t *b, uint64_t nBands) {
    Family f = Family::None;
    for (uint64_t i = 0; i < nBands; i++) {
        const Family k = family_of(b[i * 3 + 1]);
        if (f == Family::None) f = k;
        else if (f != k) return Family::Mixed;
    }
    return f;
}

// Rows a band of this kind occupies; 0 for a kind `is_known_kind` refuses.
constexpr int BLAKE3_ROWS = 56;
constexpr int band_rows(uint64_t kind) {
    return is_blake3(kind) ? BLAKE3_ROWS : 0;
}

// Layout version of the band section; `band_section` refuses one it does not know. Bump on any
// layout change. Mirrored by GATE_BAND_FORMAT_VERSION in common/src/exec_format.rs.
//
// This cannot reach a reader that predates the section entirely -- such a reader stops at the
// map. That case is safe anyway: a key with bands has no interior placements, so a prover that
// skips the expansion leaves them zero and the AIR rejects the proof.
constexpr uint64_t GATE_BAND_FORMAT_VERSION = 2;

enum class BandSection {
    Absent,                 // no section past the map: nothing to expand
    Ok,
    Malformed,              // header or count does not describe this buffer
    UnsupportedVersion,     // the key's section layout is not the one this build reads
    UnsupportedExecFormat,  // the enclosing exec file's layout is not the one this build reads
};

struct BandsView {
    const uint64_t *bands = nullptr;
    uint64_t n = 0;
    uint64_t version = 0;
    /// A per-air parameter the expander cannot infer: BLAKE3's LANES.
    uint64_t aux = 0;
    BandSection status = BandSection::Absent;
};

// The band section of an exec buffer: version, count, a per-air aux word, then
// (row, kind, payload) per band.
// The payload carries a per-block constant the expander cannot read off the witness trace --
// BLAKE3's `flags`, which the AIR holds in a fixed column. `execWords` is
// the buffer's true length, which is how absence is detected -- the prefix alone is a complete
// exec file. Where the section starts comes from the exec header, so this needs no trace width.
inline BandsView band_section(const uint64_t *exec, uint64_t execWords) {
    BandsView v;
    const exec_layout::Header h = exec_layout::header(exec, execWords);
    if (!h.valid) {
        // Without a header this build reads, the section's offset is unknown. A refused version
        // is reported apart from a corrupt header, since only one of them is worth regenerating.
        v.version = h.version;
        v.status = h.magic && !h.versionOk ? BandSection::UnsupportedExecFormat : BandSection::Malformed;
        return v;
    }
    const uint64_t prefix = exec_layout::bands_at(h);
    if (execWords <= prefix) return v;                        // Absent
    if (execWords < prefix + 3) {                             // version without a count and aux
        v.status = BandSection::Malformed;
        return v;
    }
    v.version = exec[prefix];
    if (v.version != GATE_BAND_FORMAT_VERSION) {
        v.status = BandSection::UnsupportedVersion;
        return v;
    }
    const uint64_t count = exec[prefix + 1];
    // Three words per band must actually be there, or reading them runs off the buffer.
    if (count > (execWords - prefix - 3) / 3) {
        v.status = BandSection::Malformed;
        return v;
    }
    v.n = count;
    v.aux = exec[prefix + 2];
    v.bands = &exec[prefix + 3];
    v.status = BandSection::Ok;
    return v;
}

// Why an expansion stopped. Reported rather than logged so the back-ends need nothing beyond the
// field; the API boundary owns the logging and the abort.
enum class ExpandStatus {
    Ok = 0,
    MalformedSection,       // the band section does not describe this buffer
    UnsupportedVersion,     // the key's section layout is not the one this build reads
    UnsupportedExecFormat,  // the enclosing exec file's layout is not the one this build reads
    UnexpandableBand,       // unknown kind, or a band that would run off the end of the trace
    OutputMismatch,         // the band's own input does not hash to the output already in place
    TableTooLargeForTrace,  // a BLAKE3 air whose trace cannot hold the 2^17-row lookup table
    MixedFamilies,          // one band list naming two hash families; no back-end owns all of it
};

struct ExpandResult {
    uint64_t nBands = 0;    // bands in the section (all expanded when status is Ok)
    uint64_t badBand = 0;   // index of the offending band, meaningful only for the band errors
    uint64_t row = 0;
    uint64_t kind = 0;
    uint64_t version = 0;   // section version seen, for the version error
    ExpandStatus status = ExpandStatus::Ok;
};

// Index of the first band this expander cannot fill -- unknown kind, or one that would write
// past row `nRows` -- or `nBands` if they are all good.
inline uint64_t first_bad_band(const uint64_t *b, uint64_t nBands, uint64_t nRows) {
    for (uint64_t i = 0; i < nBands; i++) {
        const uint64_t kind = b[i * 3 + 1];
        if (!is_known_kind(kind)) return i;
        if (b[i * 3] + (uint64_t)band_rows(kind) > nRows) return i;
    }
    return nBands;
}

}  // namespace gate_bands

#endif
