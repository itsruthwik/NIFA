# core — the NL-DPE block

The hard block itself: an $R \times C$ analog crossbar with an ACAM output stage (`dpe`), one bit plane per cycle.

| folder | holds |
|---|---|
| `rtl/` | `dpe_nldpe.v`, the behavior model for simulation; `dpe_blackbox.v`, the hard block's port contract for VTR (no body: the arch XML's `dpe` model binds every bare instance) |
| `spec/` | `xbar.md`: the function, parameters, ports, the pass's timing, energy and area |
| `oracle/` | `nldpe_ref.py`, the numpy oracle of one pass; `nldpe_sim.py`, its v2 closed-form kernel, which certifies every generated case |
| `tb/` | `gen_cases.py`: the crossbar's stimulus corpus (identity, random, extremes; every ACAM mode), certified against the oracle |
| `model/` | the RTL-exact behavior model of the crossbar and of the modules built on it (`model/README.md`, `model/simulator.md`) |
| `space.py` | the crossbar sizes $R \times C$ and the workload shapes, defined once |

The modules built on the block (GEMM, DIMM, softmax, the attention head) are in `rtl/`.

```bash
python3 core/model/f2_check.py                       # the model's tests (30 s)
python3 core/tb/gen_cases.py --out work/xbar/cases   # the crossbar corpus
python3 core/oracle/nldpe_ref.py                     # the oracle's self-test
```
