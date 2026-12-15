# dse/results/stage2

Stage 2's tables, plots and results page. The stage-2 plan (archived in `jojo-track/archive/legacy-records/files/dse/stage2/PLAN.md`) lists them step by step.

| File | Step | What it holds |
|---|---|---|
| `fpga_table.csv` | 1 | One row per FPGA file: its bands and where they start, its DPE tiles and real DPE share, the CLBs, DSPs, memory blocks and I/O pads left, and the share of each column type removed. Written by `dse/stage2/gen_arch.py`. |
| `benchmark_sizes.csv` | 2 | One row per benchmark: the CLBs, DSPs, memory blocks, I/O pads and clocks it takes on `original.xml`, and whether it fits every file. Written by `dse/stage2/run_flex.py size`. |
| `run_cost.md` | 2 | The time and peak memory of the one timed run, and the estimate for step 3 made from it. Written by `run_flex.py size`. |
| `flex_runs.csv` | 3 | One row per run (26 files × 4 benchmarks × 3 seeds = 312): status, Fmax, the benchmark's block counts, time and peak memory. Written by `run_flex.py sweep`. |
| `flexscore.csv` | 3 | One row per FPGA file with DPE tiles (25): each benchmark's mean Fmax, its ratio to the original and its seed spread, and $F$. Written by `run_flex.py sweep`. |
| `dse_stage2_summary.html` | 3 | A short page of the design, the plan and the results so far. Published as the artifact "DSE stage 2". |
