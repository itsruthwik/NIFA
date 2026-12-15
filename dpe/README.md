# dpe — the NL-DPE block

The hard block itself: an $R \times C$ analog crossbar with an ACAM output stage (`dpe`), one bit plane per cycle.

| folder | holds |
|---|---|
| `rtl/` | `nldpe.v`, the behavior model for simulation; `nldpe_blackbox.v`, the hard block's port contract for VTR (no body: the arch XML's `dpe` model binds every bare instance) |
| `spec/` | `xbar.md`: the function, parameters, ports, the pass's timing, energy and area |
| `tb/` | the Verilator testbench of `nldpe.v`: `tb_dpe.cpp` (producer, monitor, checks), `golden.h` (the golden model: the values and the timing rule of a pass), `Makefile` (the gate), `mutants.txt` and `mutate.awk` (planted faults that must fail), `lint.vlt` (lint waivers) |

Elsewhere: the modules built on the block (GEMM, DIMM, softmax, the attention head) and the oracles in `rtl/`; the
simulators' own model of the block, with its cost and tile rule, `sim/nldpe.py` and `sim/nl_dpe.json`; the FPGA
architectures with the block in `vtr/` (`vtr/gen_arch.py` takes the tile from `sim/nldpe.py`).

```bash
make -C dpe/tb test    # lint, 12 cases, random runs, 5 mutants, coverage report (Verilator; work/dpe_tb/)
```
