# dse — the design space exploration

Not maintained at present: the scripts predate the move of the crossbar sizes to `core/space.py`, of the VTR flow to
`vtr/` and of the legacy simulator to `core/model/`, and the frozen results were removed; their imports and paths are
not updated.

| Path | What it holds |
|---|---|
| `stage1/` | Stage 1: which crossbar size is best for FC layers and one attention head. Scripts and write-up (`stage1/README.md`, `stage1/docs/experiment.md`). |
| `stage2/` | Stage 2: how much of one FPGA should be DPE tiles. The plan and its results through step 3 are archived in `jojo-track/archive/legacy-records/files/dse/stage2/PLAN.md`; the 26 FPGA files are in `stage2/arch/`, written by `stage2/gen_arch.py`. |
