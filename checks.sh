#!/bin/bash
# checks.sh — every fast check of sim/ (with sim/legacy/), vtr/ and the rtl/ gates, no VTR and no RTL simulation (about a minute).
# Each step logs to work/checks/<step>.log; one summary line per step; exit 1 if any step failed.
# Needs `python3` with numpy on PATH.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/work/tmp
LOGS=$PWD/work/checks
mkdir -p "$LOGS" "$TMPDIR"
fails=0
step() {   # step NAME CMD...: run, log, one summary line
  local name=$1; shift
  if "$@" > "$LOGS/$name.log" 2>&1; then
    printf '  %-18s PASS  %s\n' "$name" "$(tail -1 "$LOGS/$name.log" | cut -c1-90)"
  else
    printf '  %-18s FAIL  work/checks/%s.log\n' "$name" "$name"
    fails=$((fails + 1))
  fi
}
python3 -c "import numpy" 2>/dev/null || { echo "checks: python3 ($(command -v python3)) has no numpy"; exit 1; }
echo "[sim]   the Python simulator"
step sim_schedule      python3 sim/tests/testSchedule.py
step sim_core          python3 sim/tests/testCore.py
echo "[legacy] the RTL-exact model"
step legacy            python3 sim/legacy/f2_check.py --tag checks
echo "[vtr]   the arch XMLs"
step gen_arch          python3 vtr/gen_arch.py --check
echo "[rtl]   the twins, the lint, the head's parameters against the model"
step check_twins       python3 rtl/tools/check_twins.py
step lint_rtl          python3 rtl/tools/lint_rtl.py
step check_head_params python3 rtl/tools/check_head_params.py
if [ "$fails" -eq 0 ]; then echo "checks: ALL PASS"; else echo "checks: $fails step(s) FAILED"; exit 1; fi
