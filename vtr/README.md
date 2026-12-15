# vtr — the FPGA architectures and the VTR flow

| file | what it is |
|---|---|
| `arch/nl_dpe_<R>x<C>_auto.xml` | one FPGA architecture per crossbar size of `vtr/space.py`: the `wc` tile holds the `dpe` hard block (its footprint and area from the block's cost model, `sim/nldpe.py`) |
| `space.py` | the crossbar sizes $R \times C$ and the workload shapes, defined once |
| `gen_arch.py` | writes the arch XMLs from the 128×64 template; `--check` gates them (rules, then planted faults) |
| `clock.sdc` | the clock constraint every run uses |
| `smoke.py` | one module or the head through VTR: `elab` (Parmys up to `opt -full`: the crossbar count, the memories' port shapes) and `flow` (run_vtr_flow.py: Parmys, ABC, VPR at one seed) |
| `vtr_dse.py` | the DSE builds (every head shape and FC shape × every crossbar size), three seeds each, under a memory gate; the tables `work/vtr/dse/{attn,fc}_vtr_results.csv` |
| `dse_resume.py`, `dse_watch.py` | resume an interrupted `vtr_dse.py` run; watch one and report its state |
| `run_vtr.py` | the helpers the scripts share: the run_vtr_flow.py command, the VPR log's Fmax and resource counts |

Every run writes under `work/vtr/`. A run needs `VTR_ROOT` (a built VTR checkout: `$VTR_ROOT/build/bin/yosys`,
`$VTR_ROOT/vtr_flow/scripts/run_vtr_flow.py`, `$VTR_ROOT/vpr/vpr`; VTR's own `.venv` Python when it has one), and the
DSE driver also needs `prlimit` and GNU `time`. A build takes minutes to hours.

```bash
python3 vtr/gen_arch.py --check                                         # seconds, no VTR
python3 vtr/smoke.py --module dimm --point qk_bert_tiny_128x64          # one module
python3 vtr/vtr_dse.py --elab-only                                      # the elaboration checks of every build
```
