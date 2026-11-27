# GPU Selection-Side Decoder and CPU Stack Engine for the 3D Container Loading Problem

Companion code for the paper.

## What is here

This repository contains the solver engine and the reproduction material behind
the paper's main-table results for the 3D container loading problem
(Bischoff-Ratcliff classes):

- A CPU stack engine (`stack/`) that builds packings by stability-scored
  vertical stack enumeration and tree search, audited under the
  Bischoff-Ratcliff interlocking metrics (m1, m2) and the support constraint
  (C3).
- CUDA feasibility backends (`gpu/`) for the decoder, validated bit-exact
  against the C++ host build and the Python CPU reference.
- A Python CPU baseline (`plp/`), unit tests (`tests/`), benchmark instances
  (`data/`), and checked-in bit-parity references (`parity/`).
- The development and campaign harness that produced the reported numbers
  (`lab/`): gate scripts, batch runners, profiling scripts, statistical
  evaluators.
- The public campaign records (`fullcampaign/`): runner logs (`logs/`),
  per-instance GO2 and L1 JSONs (`results_guide/`), and the seven-class wave
  audit TSVs (`records_wave/`).

## Repository layout

```
gpu/            C++17 / CUDA solver: shared core, host main, CUDA main
stack/          CPU stack engine (paper main-table engine) + v2 rollout decoder sources
plp/            Python CPU baseline (pure stdlib): parser, geometry, solver
tests/          Python unit tests (pytest)
data/           benchmark instances BR1-BR15 + synthetic + manifest
parity/         bit-parity reference JSONs (CPython / g++ / nvcc) + compare script
lab/            development harness: gates, batch runners, profiling, statistics
fullcampaign/   public campaign records: logs, results_guide JSONs, records_wave audit TSVs
```

## Engine

- **Stability-scored stack construction (Engine B).** The engine
  (`stack/plp_stack.cpp`, built via `stack/Makefile`) enumerates feasible
  vertical box stacks and runs a tree search over the residual container
  cuboids. Stability-aware scoring under the frozen support weights reorders
  candidates only inside the registered emit band (frozen band 0.015,
  headline emission at 0.03), so fill is a hard gate and m1 the secondary
  objective by structure, not by weighting; every final packing carries
  C3 = 0 at TAU = 0.5 and is re-verified through the unchanged CPU
  feasibility checker before output.
- **One shared source for both C++ builds.** `gpu/plp_common.hpp` contains the
  decoder, stability ratio, RNG, and JSON output. `gpu/plp_gpu.cpp` (C++17
  host) and `gpu/plp_gpu.cu` (CUDA) differ only in the feasibility backend.
- **Bit-exact parity with the Python CPU reference** (`plp/solver.py`):
  floating-point expressions mirror the Python source 1:1 (IEEE-754 double,
  same operand order, FMA contraction disabled at build time) and the MT19937
  stream mirrors CPython `random.Random(seed)` bit for bit.
- **v2 rollout decoder (seven-class wave).** `stack/plp_rollout_gpu.cu`
  with `plp_rollout_core.h` / `plp_rollout_warp.h` implements the
  warp-per-leaf rollout evaluation that produced the wave rows; the rollout
  feasibility check is bit-identical to the CPU build. The wave binary was
  md5-locked before and after the campaign, as stated in the paper.
- **Friction Stability Ratio (FSR)** - reported as a negative result, not a
  live engine feature. An earlier decoder-side variant used this
  packing-level acceptance gate; re-verified against the source campaign
  (mu in {0.25, 0.28}), the acceptance threshold theta = 0.9 was never met
  (highest observed pack score 0.8049) and an on/off ablation showed no
  measurable stability effect. The reported stability gains come from
  selection-side frozen-weight scoring, not from a friction gate.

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
engine at paper-run time. The per-instance records behind these rows are
public in this repository: the wave audit TSVs under
`fullcampaign/records_wave/` and the GO2 and L1 per-instance JSONs under
`fullcampaign/results_guide/`.

## License

MIT - see LICENSE.
