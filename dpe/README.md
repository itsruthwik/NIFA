# dpe — the NL-DPE block

The hard block itself: an $R \times C$ analog crossbar with an ACAM output stage (`dpe`), one bit plane per cycle.

| folder | holds |
|---|---|
| `rtl/` | `nldpe.v`, the behavior model for simulation; `nldpe_blackbox.v`, the hard block's port contract for VTR (no body: the arch XML's `dpe` model binds every bare instance) |
| `spec/` | `xbar.md`: the function, parameters, ports, the pass's timing, energy and area |
| `tb/` | `golden.py`: the golden model (the values and the timing rule of a pass); `tb_dpe.v` and `run_dpe.py`: the behavior model against it (every pass event and drained plane, every mode, two sizes, P = 8 and 4), with planted faults that must fail |

Elsewhere: the modules built on the block (GEMM, DIMM, softmax, the attention head) and the oracles in `rtl/`; the
simulators' own model of the block, with its cost and tile rule, `sim/nldpe.py` and `sim/nl_dpe.json`; the FPGA
architectures with the block in `vtr/` (`vtr/gen_arch.py` takes the tile from `sim/nldpe.py`).

```bash
python3 dpe/tb/golden.py                              # the golden model's self-test
python3 dpe/tb/run_dpe.py                             # the RTL against the golden (iverilog; work/dpe_tb/)
```
