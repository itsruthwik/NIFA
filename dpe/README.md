# dpe — the NL-DPE block

The hard block itself: an $R \times C$ analog crossbar with an ACAM output stage (`dpe`), one bit plane per cycle.

| folder | holds |
|---|---|
| `rtl/` | `dpe_nldpe.v`, the behavior model for simulation; `dpe_blackbox.v`, the hard block's port contract for VTR (no body: the arch XML's `dpe` model binds every bare instance) |
| `spec/` | `xbar.md`: the function, parameters, ports, the pass's timing, energy and area |
| `tb/` | `gen_cases.py`: the crossbar's stimulus corpus (identity, random, extremes; every ACAM mode), each case certified against the oracle |
| `utils/` | `nldpe_ref.py`: the value oracle of one pass (the exact MAC, `trunc8`, the ACAM forms); the other oracles in `rtl/oracle/` build on it |

Elsewhere: the modules built on the block (GEMM, DIMM, softmax, the attention head) and the oracles in `rtl/`; the
block's RTL-exact model in `sim/legacy/` (the crossbar: `sim/legacy/framework/crossbar.py`); the FPGA architectures
with the block in `vtr/`.

```bash
python3 dpe/tb/gen_cases.py --out work/xbar/cases     # the crossbar corpus
python3 dpe/utils/nldpe_ref.py                        # the oracle's self-test
```
