#!/usr/bin/env bash
# Reproduce the figures and tables of the memory-kernel data-requirements study.
#
#   reproduce/memory_kernel/run_all.sh            every step except the slow noise study
#   reproduce/memory_kernel/run_all.sh --full     also the tempered-benchmark noise study (about 1.5 h)
#
# One log per step goes to reproduce/memory_kernel/logs/. Figures go to figures/.
# Set GFCKIT_FIGURE_DIR to copy the figures to one extra directory.
# The real-cell steps need data/real/ (reproduce/battery/fetch_real_data.sh).
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOGS="$ROOT/reproduce/memory_kernel/logs"
PY="${PYTHON:-python}"
cd "$ROOT"
mkdir -p "$LOGS" figures
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

FAILED=()
step() {   # name script [args]
  local name="$1"; shift
  printf '%-34s' "$name"
  local t0=$SECONDS
  if "$PY" "$@" > "$LOGS/$name.log" 2>&1; then
    echo "ok   ($((SECONDS - t0)) s)  logs/$name.log"
  else
    echo "FAIL ($((SECONDS - t0)) s)  logs/$name.log"; FAILED+=("$name")
  fi
}

FULL=0
for arg in "$@"; do
  case "$arg" in
    --full) FULL=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

# Benchmark curves and effective-order recovery
step benchmark          examples/generate_benchmark.py
step order_noise_fig    examples/order_identification.py
step order_noise_table  examples/mk_order_noise.py

# Tempered benchmark with consistent history
step tempered_check     examples/mk_multicondition.py check recover surface profile forward
if [ "$FULL" = 1 ]; then
  step tempered_noise   examples/mk_multicondition.py noise
fi
if [ -f data/synthetic/memory_kernel/noise_study.npy ]; then
  step fig5             examples/mk_fig5.py
fi

# de Levie validation
step delevie            examples/delevie_validation.py

# Spectra, ambiguity, oxide control, optimizer runs
step optimizer_forward  examples/spectrum_forward_check.py
step optimizer_adam     examples/spectrum_convergence.py
step spectrum_controls  examples/mk_spectrum_controls.py
step oxide_control      examples/mk_oxide_control.py
step order_spectra      examples/identify_nonpowerlaw.py
step keystone           examples/keystone_construction.py
step range_checks       examples/mk_range_checks.py

# Dynamic range
step dynamic_range      examples/dynamic_range_study.py

# Real cells
if [ -d data/real ]; then
  step real_window      examples/real_window.py
  step cell_table       examples/mk_cell_table.py
else
  echo "data/real/ missing: skipping the real-cell steps"
fi

# Supplementary material
step mechanistic_check  examples/mechanistic_reference_check.py
step sei_convergence    examples/sei_solver_convergence.py
step l1_convergence     examples/mk_l1_convergence.py
step physical_models    examples/physical_data.py

echo
if [ ${#FAILED[@]} -gt 0 ]; then echo "failed: ${FAILED[*]}"; exit 1; fi
echo "all steps ok"
