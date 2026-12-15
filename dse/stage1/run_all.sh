#!/bin/bash
# run_all.sh — the DSE pipeline of dse/stage1/README.md, from the priced rows to the pages, on the legacy simulator (the one
# the published results came from). The two new VTR tables (results/new/fc_vtr_results_new.csv,
# results/new/attn_vtr_results_new.csv) are inputs; the old design's tables in results/old/ are frozen and never read
# or written here. Stops at the first failing step. It rewrites the tracked files under dse/results/stage1/: a rehearsal goes
# to a scratch copy, DSE_RESULTS=/abs/path/to/copy bash dse/stage1/run_all.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."                                    # the repository root
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/work/tmp
mkdir -p "$TMPDIR"
# the Python that has matplotlib: MPL_PYTHON, else python3 if it has it
MPL=${MPL_PYTHON:-}
if [ -z "$MPL" ]; then
  if python3 -c "import matplotlib" 2>/dev/null; then MPL=python3
  else echo "run_all: no Python with matplotlib found; set MPL_PYTHON" >&2; exit 1; fi
fi
export DSE_RESULTS=${DSE_RESULTS:-$PWD/dse/results/stage1}      # the results folder (a scratch copy for a rehearsal)
python3 dse/stage1/fc_rows.py "$DSE_RESULTS/new/fc_priced_results_new.csv" --vtr "$DSE_RESULTS/new/fc_vtr_results_new.csv"
python3 dse/stage1/attn_rows.py "$DSE_RESULTS/new/attn_priced_results_new.csv" --vtr "$DSE_RESULTS/new/attn_vtr_results_new.csv"
python3 dse/stage1/check_energy.py                           # the two priced tables against an independent pricing of the ledger
python3 dse/stage1/rank.py
python3 dse/stage1/breakdown.py
python3 dse/stage1/config_table.py > "$TMPDIR/config_table.log"  # the config tables + every build's critical path (15 s)
"$MPL" dse/stage1/plot_dse.py
python3 dse/stage1/results_page.py
echo "run_all: done -> $DSE_RESULTS/"
