# sim/legacy — the RTL-exact model of the block

The behavior model of the NL-DPE crossbar and of the modules built on it (GEMM, DIMM, online softmax, accumulator,
controller, the attention head and the FC workloads): one model per RTL module, timed dataflow, values + cycles +
counts from one execution (`simulator.md`). The RTL testbenches in `rtl/tb/` take their expected events from it, and
`rtl/tools/check_head_params.py` and `vtr/vtr_dse.py` take the module parameters and the expected crossbars and memory
blocks from it. The lighter cost model for larger workloads is `sim/`.

## Layout

```text
sim/legacy/
  framework/ cycleMath (ceilDiv, clog2, isPowerOfTwo, readyAt) · errors · records (Window, Credit, PortSpec,
             PortEvent, Step, Counts, Resources, Report) · module (Module, Need, checkRules) · graph · engine ·
             stages (Serial, Buffer, Delay, Tree, Map, Fifo, Memory) · environment (Source, Sink) ·
             crossbar (Crossbar, CrossbarGroup: the `dpe` primitive on the block model dpe/utils/nldpe.py) ·
             trace (Time, label, segments, breakdown: every time carries the chain of waits that set it, so a run's
             last event holds its critical path; sim/legacy/simulator.md §3.1)
  models/    the module models: gemm (gemm_top) · dimmTile (dimm_tile_top) · softmaxOnline (softmax_online_top) ·
             softmaxAccumulator (softmax_online_acc) · attentionController (att_ctrl);
             the workloads that wire them: fc · attentionHead
  platform/  platform (Platform; sim/nl_dpe.json, azure_lily.json) · prices (energy = counts x prices) ·
             area (crossbars, memory blocks, VTR) · rows (a run priced into a DSE row) ·
             breakdown (latency by phase, energy by role, area by component)
  tests/     testCore, testTrace, testCrossbar, testGemm, testDimmTile, testSoftmaxOnline,
             testSoftmaxAccumulator, testAttentionHead, testArea · corpus (the v2 GEMM corpora helpers)
```

The RTL-facing files stay beside the RTL: `rtl/spec/<module>.md`, `rtl/{sim,vtr}/<module>.v` and
`rtl/tb/<module>/{cases,gen_cases}.py` (`rtl/tb/top/` for the head); the crossbar's are `dpe/spec/xbar.md` and
`dpe/rtl/`, and the block model the crossbar runs on is `dpe/utils/nldpe.py`. A case writer imports its model from
this package. The v2 witnesses (`rtl/oracle/nldpe_sim.py`, `rtl/oracle/gemm_sim.py`, the writer of testGemm's v2
corpus) sit next to the numpy oracles; they are never a model.

## Rules of the code

- **Names.** Python attributes, methods, functions, locals and file names are camelCase; classes are CapWords.
  Three things keep their hardware names: RTL parameters and localparams (`N_E`, `T_W`, `LOAD_CYC`, the fields of a
  module's `Params` / `Derived` dataclasses), the named latencies of the specs (`DEC_LAT`, `SER_LAT`), and the spec's
  event and process names used as dictionary keys (`load_start`, `t_go`, `"a_in"`). PortSpec keeps the letters of
  `architecture.md` §3 (`E, Q, W, L, CAP`). The DSE row columns (`e_pass_pj`, `T_cycles`) are the results' data
  format, not Python names.
- **A module** = a `Params` dataclass (RTL names, RTL defaults) + a `Derived` dataclass from `derive(p)` +
  `checkDomain(p)` (the RTL's elaboration guard as a table of rules) + `ports()` + `processes()` + `need()` + one
  method per process, listed in `STEP_METHODS`. Values live in a separate `*Math` class per module (`None` in
  timing-only mode), so a step reads as timing + emit.
- **Checks kept** (about a third of the old ones): the engine's wiring checks at graph build and its protocol checks
  at delivery (order, overlap, a unit before its credit, a credit before the last word), the RTL domain guards, and
  the port contracts of the specs (`ContractError`: a converter overrun, rows out of order, a full register).
  **Dropped:** type and shape guards on parameters, and checks that repeat what the engine already guarantees.
- **Independence.** The model stack (`framework`, `models`) imports no oracle, no v2 kernel and nothing from `platform/`
  (tested); `platform/` imports the models, never the other way round.

## Use it

The pattern is always: build a graph, `run` it, read the `Report`, price it. From the repository root;
`withValues=False` is timing only (cycles, events, counts; ~0.03 s per head).

```python
from sim.legacy.framework.engine import run
from sim.legacy.platform import area, prices
from sim.legacy.platform.platform import Platform
from sim.legacy.models.fc import fc, result
from sim.legacy.models.attentionHead import attentionHead, headParams

# an FC layer: M rows of X[K] through W[K, N] on R x C crossbars
p = Platform("nl_dpe", rows=256, cols=128)                          # prices and geometry (sim/nl_dpe.json, the block's)
rep = run(fc(512, 128, 256, 128, M=4, platform=p, withValues=False))
rep.cycles, rep.totalResources.nCrossbars                           # 50 cycles, 2 crossbars
prices.energy(rep.totalCounts, p)["e_total_pj"]                     # 336.51 pJ (e_pass_pj, e_adds_pj, ... apart)

# one attention head: n = 128 tokens, d_model = 128, d = 64, on 128 x 128 crossbars
hp = headParams(128, 128, 64, 128, 128)                             # the DSE's fixed mapping; keywords change it
g, parts = attentionHead(hp, withValues=False)                      # parts: gemm, qk, sm, pv, acc, ctrl, ...
rep = run(g)
T = parts["ctrl"].done - parts["ctrl"].tStart                       # 3222 cycles
rep.totalResources.nCrossbars                                       # 214
area.predictedMemBlocks(rep.resources.values(), 128, 128)           # 554 memory blocks
headParams(128, 128, 64, 128, 128, P_PROJ=2)                        # a what-if: 2 projection copies -> 2582 cycles
```

Report: `cycles`, `steps[instance]` (every step's times and named events), `events` (the port events in the testbench's
format: `rep.eventLines()`), `counts[instance]` and `totalCounts` (passes, CLB adds, memory bytes), `resources[instance]`
(crossbars, memories), `roles[instance]` (gemm / qk / sm / pv / acc / ctrl, for `platform/breakdown.py`).
With values on (`withValues=True`, weights and inputs given), the same run also computes the outputs
(`fc.result(sink, ...)`, the head's O8 windows); `rtl/tb/top/cases.py` `runCase` runs a head that way and compares every stream
with the oracle (GATE 1). Area and Fmax come from VTR (`vtr/vtr_dse.py`'s tables); `area.withVtr(cycles, R, C, row)`
turns cycles + a VTR row into area (mm²) and latency (ns).

**Who calls it:**

| script | call | uses |
|---|---|---|
| `vtr/vtr_dse.py` | `Build`: `headParams` + `attentionHead` per build | the expected crossbars (`wc`) and memory list for the elaboration check and the VPR check; `area.predictedMemBlocks` |
| `rtl/tools/check_head_params.py` | `headParams` + `attentionHead` | the model's module parameters == the RTL's, for every build of `vtr/space.py` |
| `rtl/tb/*/cases.py` | module graphs with `Source` / `Sink`, `run`, GATE 1 | the testbench files and `events.txt` that GATE 2 compares with the RTL |

## Tests

```text
python3 sim/legacy/f2_check.py                          every test below (30 s)
python3 sim/legacy/tests/test<Name>.py                  one of them
```

`tests/test*.py`: the v2 corpora and closed forms, GATE 1 against the oracles, the spec rules, timing-only, random step
orders, mutants.
