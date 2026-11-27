#!/usr/bin/env bash
# Profile ModelDeployTensorRT with perf and render an interactive flame graph.
#
# Usage:
#   bash scripts/perf_flamegraph.sh <path-to-onnx-model> [runs]
# Env:
#   RUNS            program launches to sample (default 300)
#   FLAMEGRAPH_DIR  path to the FlameGraph repo (cloned automatically if missing)
#
# Dependencies: perf (linux-tools), cmake/make, git.
#   sudo apt install -y linux-tools-common "linux-tools-$(uname -r)"
set -euo pipefail

MODEL="${1:?usage: $0 <path-to-onnx-model> [runs]}"
RUNS="${2:-${RUNS:-300}}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$REPO_DIR/build"
BIN="$BUILD_DIR/ModelDeployTensorRT"
OUT_DIR="$BUILD_DIR/perf"
FG_DIR="${FLAMEGRAPH_DIR:-$REPO_DIR/third_party/FlameGraph}"

mkdir -p "$OUT_DIR"

echo "==> building"
cmake -S "$REPO_DIR" -B "$BUILD_DIR" >/dev/null
cmake --build "$BUILD_DIR" -j"$(nproc)"

if [ ! -f "$FG_DIR/flamegraph.pl" ]; then
  echo "==> cloning FlameGraph tools"
  git clone --depth 1 https://github.com/brendangregg/FlameGraph "$FG_DIR"
fi

echo "==> perf record: $RUNS launches of $BIN"
# dwarf call graphs pair well with the repo's -g build; frames-based call
# graphs miss frames on Ubuntu default builds.
sudo perf record -F 499 --call-graph dwarf -o "$OUT_DIR/perf.data" -- \
  bash -c "for i in \$(seq 1 $RUNS); do \"$BIN\" \"$MODEL\" >/dev/null 2>&1; done"

echo "==> collapsing stacks"
sudo perf script -i "$OUT_DIR/perf.data" > "$OUT_DIR/perf.stacks"
"$FG_DIR/stackcollapse-perf.pl" "$OUT_DIR/perf.stacks" > "$OUT_DIR/perf.folded"

echo "==> rendering SVG"
"$FG_DIR/flamegraph.pl" \
  --title "LLMDeploy: ModelDeployTensorRT flame graph ($RUNS launches)" \
  "$OUT_DIR/perf.folded" > "$OUT_DIR/flamegraph.svg"

echo
echo "Done: $OUT_DIR/flamegraph.svg  (open in a browser, click a frame to zoom)"
