// A stand-in .exps.so for the loader tests (StaleExpsSoRejected): the symbols expsOpenForAir resolves, no kernels.
// Built as C++: exps_abi() must return the prover's EXPS_ABI, which sizes StepsParams (pointers only here).
#include <cstdint>
struct Goldilocks { struct Element; };
#include "steps.hpp"
extern "C" {
void exps_launch(void) {}
unsigned long long exps_min_scratch(void) { return 0; }
unsigned long long exps_abi(void) { return EXPS_ABI; }
#ifdef LAYOUT_HASH
uint64_t boundary_layout_hash(void) { return LAYOUT_HASH; }
#endif
}
