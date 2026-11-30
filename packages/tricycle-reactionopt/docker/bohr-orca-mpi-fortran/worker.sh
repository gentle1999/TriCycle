#!/usr/bin/env bash
set -euo pipefail

expected=/opt/openmpi/4.1.8-fortran/bin/mpirun
actual=$(command -v mpirun || true)
[[ -x "$expected" && -n "$actual" &&
   "$(readlink -f "$actual")" == "$(readlink -f "$expected")" ]] || {
  echo "The image does not select the Fortran-enabled Open MPI" >&2
  exit 2
}
[[ -f common/runtime.tar.gz ]] || {
  echo "Frozen substrate QM runtime is missing" >&2
  exit 2
}
mkdir -p .runtime results
tar -xzf common/runtime.tar.gz -C .runtime
export PYTHONPATH="$PWD/.runtime/tricycle-core/src:$PWD/.runtime/tricycle-reactionopt/src:$PWD/.runtime/tricycle-rits/src"
mapfile -t specs < manifest.txt
[[ "${#specs[@]}" -eq 1 ]] || {
  echo "Expected one partition per worker" >&2
  exit 2
}
python3 -m tricycle_reactionopt.substrate_qm_bohr "${specs[0]}" --results results
