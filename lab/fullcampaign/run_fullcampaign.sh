#!/usr/bin/env bash
# cp-158 full-family literature-comparison campaign (run on DGX Spark).
#
# Protocol (documented in paper at insertion time):
#   binary: plp_gpu_cuda md5 68c9e46f9a2693a309885e6fceb42a1e (cp-147 lock)
#   --device 12 (12-seed lockstep), --time 300, --eps 0.3, --theta 0.9,
#   --order volume, --mu default (0.2)
#   instances: instances/BR{1..15}_{001..100}.txt (1500, sha256 per
#   data/instances_full/MANIFEST.json)
#
# Resumable: skips existing valid JSON. Concurrency via xargs -P ${POOL}.
# md5 lock: pre/post hash of the binary must match the pinned value.
set -u
ROOT=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HOME/$WORKSPACE/plp-parity/gpu/plp_gpu_cuda}
MD5_EXPECT=68c9e46f9a2693a309885e6fceb42a1e
POOL=${POOL:-16}
TIME=${TIME:-300}
mkdir -p "$ROOT/results" "$ROOT/logs"

md5_pre=$(md5sum "$BIN" | cut -d' ' -f1)
if [ "$md5_pre" != "$MD5_EXPECT" ]; then
  echo "MD5 PRE MISMATCH ($md5_pre) - campaign refused" | tee -a "$ROOT/logs/campaign.log"
  exit 1
fi
echo "$(date '+%F %T') CAMPAIGN_START pool=$POOL time=$TIME md5=$md5_pre" >> "$ROOT/logs/campaign.log"

run_one() {
  inst_file=$1
  inst=$(basename "$inst_file" .txt)
  out="$ROOT/results/${inst}.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$inst_file" --seed 0 --time "$TIME" --eps 0.3 --theta 0.9 \
       --order volume --device 12 --json > "$out.tmp" 2>> "$ROOT/logs/campaign.log" \
     && grep -q '"rows"' "$out.tmp"; then
    mv "$out.tmp" "$out"
    echo "$(date '+%F %T') DONE $inst" >> "$ROOT/logs/campaign.log"
  else
    rm -f "$out.tmp"
    echo "$(date '+%F %T') FAIL $inst" >> "$ROOT/logs/campaign.log"
  fi
}
export -f run_one
export ROOT BIN TIME

find "$ROOT/instances" -name 'BR*_*.txt' ! -name '*_050.txt.bak' | sort \
  | xargs -P "$POOL" -I{} bash -c 'run_one "$@"' _ {}

md5_post=$(md5sum "$BIN" | cut -d' ' -f1)
if [ "$md5_post" != "$MD5_EXPECT" ]; then
  echo "$(date '+%F %T') MD5 POST MISMATCH ($md5_post) - CAMPAIGN INVALID" >> "$ROOT/logs/campaign.log"
  exit 1
fi
echo "$(date '+%F %T') CAMPAIGN_COMPLETE md5=$md5_post" >> "$ROOT/logs/campaign.log"
