#!/bin/bash
# Builds sim_dc in the peg-search image (g++ 11, Eigen; no network) against the venv's MuJoCo (headers + libmujoco).
# peg_search_core.inc: peg_search.cpp up to main without the libfranka headers (its options, helpers, result writer).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
ctrl="$here/../robot_session/controller"
mj="$here/.venv/lib/python3.12/site-packages/mujoco"
mkdir -p "$here/build"
sed '/^int main(/,$d' "$ctrl/peg_search.cpp" | grep -v '#include <franka/' > "$here/build/peg_search_core.inc"
lib=$(basename "$(ls "$mj"/libmujoco.so.* | head -1)")
docker run --rm --network none -u "$(id -u):$(id -g)" -v "$here:/sim" -v "$ctrl:/ctrl:ro" -v "$mj:/mj:ro" \
  peg-search-libfranka-0.9.2 bash -c "
    g++ -std=c++17 -O2 -Wno-unused-function -I/ctrl -I/sim/build -I/mj/include -I/usr/include/eigen3 \
      /sim/sim_dc.cpp -o /sim/build/sim_dc /mj/$lib -Wl,-rpath,'$mj'"
echo "built $here/build/sim_dc"
