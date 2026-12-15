# dpe — the NL-DPE block

The hard block itself: an $R \times C$ analog crossbar with an ACAM output stage (`dpe`), one bit plane per cycle.

| folder | holds |
|---|---|
| `rtl/` | `nldpe.v`, the behavior model for simulation; `nldpe_blackbox.v`, the hard block's port contract for VTR (no body: the arch XML's `dpe` model binds every bare instance) |
| `spec/` | `xbar.md`: the function, parameters, ports, the pass's timing, energy and area |
| `tb/` | `tb_dpe.v` and `run_dpe.py`: the behavior model against the block model (every pass event and drained plane, every mode, two sizes, P = 8 and 4), with planted faults that must fail |
| `utils/` | `nldpe.py`: the block model (function: the exact MAC, `trunc8`, the ACAM forms, a pass at its extent, the identity conversions; timing; cost of one pass and the VTR tile), on which the simulators, `vtr/gen_arch.py` and the oracles in `rtl/oracle/` build; `nl_dpe.json`: every number about the block, with its source |

Elsewhere: the modules built on the block (GEMM, DIMM, softmax, the attention head) and the oracles in `rtl/`; the
simulators that run on the block model, `sim/core.py` and `sim/legacy/` (the crossbar:
`sim/legacy/framework/crossbar.py`); the FPGA architectures with the block in `vtr/` (`vtr/gen_arch.py` takes the tile
from the model).

```bash
python3 dpe/utils/nldpe.py                            # the model's self-test
python3 dpe/tb/run_dpe.py                             # the RTL against the model (iverilog; work/dpe_tb/)
```
