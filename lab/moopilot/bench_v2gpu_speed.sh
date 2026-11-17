#!/usr/bin/env bash
# bench_v2gpu_speed.sh - fixed-workload rollout/s benchmark for the v2gpu binary (cp-230).
# Metric: rollouts/s = total leaves / wall time. Workload is fixed by reusing the
# exact gate GT flags (BR5_001, config A seed 2, iters1=9 iters2=9) so every
# replica computes the same number of rollouts (leaves are deterministic).
# Usage: BENCH_TAG=plain_p4 P=4 REPS=2 bash bench_v2gpu_speed.sh
set -u
BIN="${BIN:-/tmp/v2p2gate.5ZyDqe/v2gpu}"
INST="${INST:-$(pwd)/data/instances_full/BR5_001.txt}"
P="${P:-1}"; REPS="${REPS:-1}"
TAG="${BENCH_TAG:-run_$(date +%H%M%S)}"
OUTDIR="${OUTDIR:-$(pwd)/logs/bench_v2gpu}"
mkdir -p "$OUTDIR"
LEDGER="$OUTDIR/speed.tsv"
[ -f "$LEDGER" ] || printf 'tag\tp\trep\twall_s\tleaves\trps\texit_sum\tgpu_util_before\tgpu_util_after\n' >> "$LEDGER"

ARGS=(--tlimit 600 --json --scoring fsr-band --emit-band 0.03 --emit-m1-floor 1.3
      --archive 500 --lns-rounds 200 --lns-k 6 --lns-seed 2 --rcl-seed 2 --rcl-theta 0.05
      --seq-rounds 40 --seq-seed 2 --iters1 9 --iters2 9 --v2 --v2-eval gpu)

GPUQ() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1; }

for rep in $(seq 1 "$REPS"); do
  UB=$(GPUQ)
  t0=$(date +%s.%N)
  pids=()
  for j in $(seq 1 "$P"); do
    ( "$BIN" "$INST" "${ARGS[@]}" > "$OUTDIR/${TAG}_p${rep}_$j.json" \
        2> "$OUTDIR/${TAG}_p${rep}_$j.err"; echo $? > "$OUTDIR/${TAG}_p${rep}_$j.rc" ) &
    pids+=($!)
  done
  wait "${pids[@]}"
  t1=$(date +%s.%N)
  UA=$(GPUQ)
  wall=$(echo "$t0 $t1" | awk '{printf "%.2f", $2-$1}')
  tot=0; rcsum=0
  for j in $(seq 1 "$P"); do
    L=$(grep -o 'leaves=[0-9]*' "$OUTDIR/${TAG}_p${rep}_$j.err" | head -1 | cut -d= -f2)
    L=${L:-0}
    tot=$((tot+L))
    rcsum=$((rcsum+$(cat "$OUTDIR/${TAG}_p${rep}_$j.rc" 2>/dev/null || echo 9)))
  done
  rps=$(echo "$tot $wall" | awk '{if($2>0) printf "%.1f",$1/$2; else print 0}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$TAG" "$P" "$rep" "$wall" "$tot" "$rps" "$rcsum" "$UB" "$UA" >> "$LEDGER"
  echo "tag=$TAG p=$P rep=$rep wall=$wall leaves=$tot rps=$rps exit_sum=$rcsum"
done
echo "LEDGER=$LEDGER"
