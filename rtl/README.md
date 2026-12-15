# rtl — one attention head on NL-DPE crossbars, as general modules

The modules built on the NL-DPE crossbar; the crossbar itself (`dpe`) is in `core/`. Deferred: kept working, not
extended.

| module | file (in `sim/` and `vtr/`) | role | spec |
|---|---|---|---|
| crossbar | `core/rtl/dpe_nldpe.v` (behavioral) / `core/rtl/dpe_blackbox.v` (the hard block's port contract) | the `dpe` primitive: $R$ rows in, $C$ columns out, one bit plane per cycle, a pass of 18 cycles every 10 | `core/spec/xbar.md` |
| GEMM | `gemm_top.v` | $Y = \mathrm{trunc8}(XW)$ on $V \times H$ crossbar tiles; the projections and the FC layers | `spec/gemm.md` |
| tiled DIMM | `dimm_tile_top.v` | a matrix product in the log domain ($QK^\top$, $PV$), with the LOG converters | `spec/dimm.md` |
| online softmax | `softmax_online_top.v` | scores → $\log P$, $\log\alpha$, $\log l$ per key block | `spec/softmax.md` |
| accumulator | `softmax_online_acc.v` | the rescale-and-add of the output and the normalization | `spec/softmax_acc.md` |
| FIFO | `att_fifo.v` | the 1W1R FIFO the modules share | — |
| controller, head | `att_ctrl.v`, `att_head.v` | which tile jobs run and when; the wiring of the modules | `spec/top.md` |

`spec/architecture.md` is the head from these modules: the computation, the ports, the credits, the schedule.

**Twins.** `sim/<module>.v` and `vtr/<module>.v` are two hand-maintained files, never one source with `ifdef`s and
never a generated copy. The simulation twin instantiates the behavioral `dpe` and takes the crossbar weights from the
testbench at zero simulated time (`weight_in` / `weight_en`, never strobed cycle by cycle); the VTR twin instantiates
the bare `dpe` block. Every shared edit goes in both; `tools/check_twins.py` gates the pair (same modules, parameters
and ports; the twin-only differences recorded in `tools/twin_baseline/`). The synthesized netlist is the product: no
runtime products (`a*b`, `idx % N`, `x[i*W +: W]`) in a datapath, they become DSPs and set Fmax (`tools/lint_rtl.py`).

**Verification.** Per module: `tb/<module>/gen_cases.py` writes a corpus of cases (the values from `oracle/`, the
cycles from the block's model, `core/model/`) into `work/corpus/`, then `tb/<module>/run_*_rtl.py --stimuli DIR` simulates them
with iverilog (values and events, 64×64 crossbars). `rtl/tools/check_head_params.py` proves the head's RTL and the
model take the same parameters on every build of `core/space.py`. A VTR smoke of one module or the head:
`python3 vtr/smoke.py --module dimm --point qk_bert_tiny_128x64` (minutes to hours; the crossbar count must equal
the expected one).

```bash
python3 rtl/tools/check_twins.py; python3 rtl/tools/lint_rtl.py; python3 rtl/tools/check_head_params.py   # the gates, seconds
python3 rtl/tb/gemm/gen_cases.py --out work/corpus/gemm_rtl && python3 rtl/tb/gemm/run_gemm_gate2.py --stimuli work/corpus/gemm_rtl
```
