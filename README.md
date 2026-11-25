# GPU Selection-Side Decoder and CPU Stack Engine for the 3D Container Loading Problem

Companion code for the paper.

## What is here

This repository contains the solver engine and the reproduction material behind
the paper's main-table results for the 3D container loading problem
(Bischoff-Ratcliff classes):

- A CPU stack/block engine (`stack/`) that builds packings block by block and
  selects placements by a multi-objective archive-and-select procedure under
  the Bischoff-Ratcliff interlocking metrics (m1, m2) and a stability
  constraint (C3).
- CUDA feasibility backends (`gpu/`) for the decoder, validated bit-exact
  against the C++ host build and the Python CPU reference.
- A Python CPU baseline (`plp/`), unit tests (`tests/`), benchmark instances
  (`data/`), and checked-in bit-parity references (`parity/`).
- The development and campaign harness that produced the reported numbers
  (`lab/`): gate scripts, batch runners, profiling scripts, statistical
  evaluators.

## Repository layout

```
gpu/            C++17 / CUDA solver: shared core, host main, CUDA main
stack/          CPU stack/block engine (the paper main-table engine)
plp/            Python CPU baseline (pure stdlib): parser, geometry, solver
tests/          Python unit tests (pytest)
data/           benchmark instances BR1-BR15 + synthetic + manifest
parity/         bit-parity reference JSONs (CPython / g++ / nvcc) + compare script
lab/            development harness: gates, batch runners, profiling, statistics
```

## Engine

- **Block-building selection.** The engine (`stack/plp_stack.cpp`, built via
  `stack/Makefile`) enumerates candidate placements per block, keeps a Pareto
  archive over (fill volume, -m1, m2), and selects the final packing under a
  registered dual-floor rule: m1 above the interlocking floor, m2 below the
  stability ceiling, C3 violations exactly zero at TAU = 0.5, maximizing fill;
  ties broken by m1, m2, arm order.
- **One shared source for both C++ builds.** `gpu/plp_common.hpp` contains the
  decoder, stability ratio, RNG, and JSON output. `gpu/plp_gpu.cpp` (C++17
  host) and `gpu/plp_gpu.cu` (CUDA) differ only in the feasibility backend.
- **Bit-exact parity with the Python CPU reference** (`plp/solver.py`):
  floating-point expressions mirror the Python source 1:1 (IEEE-754 double,
  same operand order, FMA contraction disabled at build time) and the MT19937
  stream mirrors CPython `random.Random(seed)` bit for bit.
- **Friction Stability Ratio (FSR)** - post-hoc, packing-level
  stability-acceptance score (mu = 0.2, a_lat = 0.3 g, theta = 0.9),
  orientation-aware through the cumulative stack load.

## Build

Requirements: C++17 compiler (g++ / clang) for the host builds; CUDA toolkit +
`nvcc` for the GPU build (developed with CUDA 13.0 on NVIDIA GB10, `sm_121`;
other architectures: `make cuda ARCH=sm_XX`).

```
make -C gpu host     # g++  -O3 -std=c++17 -ffp-contract=off           -> gpu/plp_gpu
make -C gpu cuda     # nvcc -O3 -std=c++17 -arch=sm_121 --fmad=false   -> gpu/plp_gpu_cuda
make -C stack        # g++  -O3 -std=c++17 stack/plp_stack.cpp         -> stack/plp_stack
```

## Test

```
python3 -m pytest tests/ -v      # 58 unit tests (parser, geometry, solver)
./gpu/plp_gpu --selftest         # decoder self-check against frozen references
python3 parity/compare_parity.py # bit-parity vs checked-in CPython/g++/nvcc refs
```

## Reproducing the paper numbers

The paper main-table row (the BR1 stack headline) is produced by the stack
engine with the frozen configuration recorded in `stack/`. The seven-class
decoder wave rows (BR1-BR7 class-mean fills) are produced by the GPU decoder
under the v2 rollout configuration with an eight-seed archive union per
instance. The frozen champion header `stack/plp_common_champion.hpp` pins the
engine at paper-run time.

## License

MIT - see LICENSE.
