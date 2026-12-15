# dse — the design space exploration

| Path | What it holds |
|---|---|
| `stage1/` | Stage 1: which crossbar size is best for FC layers and one attention head. Scripts and write-up (`stage1/README.md`, `stage1/docs/experiment.md`). |
| `stage2/` | Stage 2: how much of one FPGA should be DPE tiles. The plan and its results through step 3 are archived in `jojo-track/archive/legacy-records/files/dse/stage2/PLAN.md`; the 26 FPGA files are in `stage2/arch/`, written by `stage2/gen_arch.py`. |
| `results/stage1/` | Stage 1's frozen tables, rankings, figures and pages. |
| `results/stage2/` | Stage 2's tables, plots and results page. |
| `space.py` | The crossbar sizes and workload shapes, defined once. Both stages use it, and so do `rtl/tools/` and `sim/legacy/`'s tests. |
| `vtr/` | The arch XMLs and the VTR flow. `rtl/tools/` and `sim/legacy/` read them. |
| `smoke.sh` | The one-minute check, with no VTR run: `sim/`'s tests, the RTL gates, the legacy tests, then stage 1's pricing against its frozen results. |
