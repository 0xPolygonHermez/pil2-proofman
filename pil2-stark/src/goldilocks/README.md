# Goldilocks

## Setup
### Dependencies
```
sudo apt-get install libgtest-dev libomp-dev libgmp-dev libbenchmark-dev
```

For CUDA 12.3:

```
sudo apt install nvidia-driver-535
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-12-3

```
For MacOS:

brew install libomp gmp gmpxx googletest google-benchmark

## Usage
Compile:
```
g++ tests/tests.cpp src/*.cpp -lgtest -lgmp -lomp -o test -g  -Wall -pthread -fopenmp -mavx2 -L$(find /usr/lib/llvm-* -name "libomp.so" | sed 's/libomp.so//')
```
```
g++ benchs/bench.cpp src/*.cpp -lbenchmark -lomp -lpthread -lgmp  -std=c++17 -Wall -pthread -fopenmp -mavx2 -L$(find /usr/lib/llvm-* -name "libomp.so" | sed 's/libomp.so//') -O3 -o bench
```

## CUDA support

CUDA code is enabled with the flag ``__USE_CUDA__``.

To build the tests running only on CPU: ``make testscpu``.

To build the tests running on CPU+GPU: ``make testsgpu``.

Similarly for benchmarks: ``make benchscpu`` and ``make benchsgpu``.

The script [``configure.sh``](configure.sh) finds the CUDA capability of the GPU installed on the host system and updates the file [``CudaArch.mk``](CudaArch.mk) which is used by the Makefile.

## GPU NTT: correctness gate and prover workload

The prover's NTTs are the ColMajor engine in [`src/ntt_goldilocks.cu`](src/ntt_goldilocks.cu)
(`ldeColMajor`, `computeQColMajor`, `nttColMajor`, `inttColMajor`). `NTT()`, `ldeTiled` and
`computeQTiled` are the legacy tiled backend, kept only as a reference.

```
git -C ../../.. submodule update --init pil2-stark/external/sppark   # gl64_t.cuh
./configure.sh                                             # CudaArch.mk for the local GPU
make testsgpu benchsgpu -j
```

Correctness gate (about 20 s on an RTX 5090): every engine entry point against the CPU reference, at the sizes
the prover runs (2^19 to 2^24), including the in-place and preserving LDE variants and computeQ.
```
./testsgpu --gtest_filter='*ntt_gpu*:-*backends_equivalent*'
```
`ntt_gpu_lde_backends_equivalent` (about 3 min) also compares against the legacy backend; run
the full `--gtest_filter='*ntt_gpu*'` before proposing a change.

Metric: `PROVER_BLOCK_GPU_BENCH`, the GPU time of every LDE and computeQ call the prover makes
for one block (shapes, widths and call counts in `kProverBlock`, `benchs/bench_ntt_gpu.cu`).
Lower is better; the per-row counters show where the time goes.
```
./benchsgpu --benchmark_filter=PROVER_BLOCK --benchmark_repetitions=5 \
    --benchmark_report_aggregates_only=true
```
The single-shape benches (`NTT_GPU_BENCH`, `INTT_GPU_BENCH`, `LDE_GPU_BENCH`) time one transform
at 2^20-2^22 with 24-56 columns; useful for iterating on a kernel, but the prover's mix is
`PROVER_BLOCK`.

## Profiling and Timers

Timers (similar to those in zkProver) can be enabled with the flag ``GPU_TIMING``.

## Original Readme - Example of Usage
```cpp
#include <iostream>

#include "src/goldilocks_base_field.hpp"

int main(int argc, char **argv)
{

    Goldilocks::Element a = Goldilocks::fromU64(0xFFFFFFFF00000005ULL);
    uint64_t b = Goldilocks::toU64(a);
    Goldilocks::Element c = Goldilocks::fromString("6277101731002175852863927769280199145829365870197997568000");

    std::cout << Goldilocks::toString(a) << " " << b << " " << Goldilocks::toString(c) << "\n";

    return 0;
}
```
