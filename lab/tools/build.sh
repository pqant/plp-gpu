#!/usr/bin/env bash
# build.sh -- make cuda + source/binary md5 stamp (audit: which source, which binary).
# if rc != 0 the run halts: gate/bench/nsys NOT RUN (PLP_SKILL.md protocol steps 4-5).
set -euo pipefail
cd "$(dirname "$0")/.."
make -C gpu cuda
echo "--- source md5 ---"
md5sum gpu/plp_common.hpp gpu/plp_gpu.cpp gpu/plp_gpu.cu gpu/Makefile
echo "--- binary md5 ---"
md5sum gpu/plp_gpu_cuda
