# sim — the simulator

A light cost model of workloads on crossbar fabrics: easy to extend to new operators and larger workloads, and within
10–15 % of the RTL's cycles rather than equal to them. The RTL-exact model of the block is `sim/legacy/`.

| file | what it is |
|---|---|
| `nldpe.py`, `nl_dpe.json` | the simulators' model of the NL-DPE block (`dpe/spec/xbar.md`): its values (the exact MAC, `trunc8`, the ACAM forms, a pass at its extent, the identity conversions), its timing (`pass_events`, `pass_cycles`), its cost (area and energy by component, a pass's energy and port traffic) and its VTR tile; `nl_dpe.json` holds the platform (fabric) and every number about the block, with its source. The RTL is checked against the testbench's own golden, `dpe/tb/golden.h`, not this file |
| `core.py` | `Core(config, rows, cols)`: one crossbar from a platform JSON (`nl_dpe.json`, the NL-DPE block, whose values, pass rule, prices and tile are `nldpe.py`'s; `azure_lily.json`, kept as data): its components, areas, per-event energies, the ACAM modes, `program` / `run` for values. `CorePass(core, used_rows)`: one pass, `pass_cycles` (load, fire, drain, a pass alone, interval) and `pass_energy_pj` (cells, ACAM, buffers, port traffic). `tile_shape`: the crossbar tile in CLB cells |
| `kernel.py` | the operators mapped onto the fabric. A kernel maps itself in `__init__` and says what one unit of its work costs: `latency` (one unit alone), `interval` (between two units back to back), `unit_energy_pj()` (by part), `crossbars`; `cycles(n)`, `energy_pj(n)` for n units. GEMM (a token through $V \times H$ tiles), DIMM (a job of $M \times N$ log-domain products over $K$), Softmax (a tile of $M \times B_{kv}$ scores, online over the blocks), Rescale (a block's rescale-and-add, plus the epilogue per run) |
| `schedule.py` | `Schedule([Stage(name, kernel, units, needs)])`: when each unit runs. A unit starts an `interval` after its stage's previous unit and once every unit it needs is far enough: `start(u) = max(start(u−1) + interval, dep.start + dep.first_out)`, `finish(u) = max(start(u) + latency, dep.finish + tail)`. A kernel without `first_out` / `tail` hands over whole units. `T`, `path` (the critical path per stage, summing to T), `busy`, `energy_pj` |
| `utils.py` | `ceilDiv`, `clog2` |
| `legacy/` | the RTL-exact model: one behavior model per RTL module, values + cycles + counts from one execution; the RTL testbenches take their expected events from it (`legacy/README.md`, `legacy/simulator.md`) |
| `tests/` | `testCore.py` (Core against the model's platform layer, `sim/legacy/platform/`, and the tile rule), `testSchedule.py` (the rule, the hand-off, credits, invariants on random workloads, errors) |

Every cycle count comes from three rules of `Kernel`, never from an RTL latency: `passes(xbar, n)` (n passes back to
back on one crossbar group: $10(n-1) + 18$ at $P = 8$ planes), `tree(inputs)` (one adder level per cycle), `stream(bytes,
width)` (one word per cycle through a port).

## Using it

From the repository root:

```python
from sim.core import Core
from sim.kernel import GEMM, DIMM, Softmax, Rescale
from sim.schedule import Schedule, Stage, Delay

core = Core("nl_dpe", rows=128, cols=64)
g = GEMM(core, 768, 64)                       # one token of a 768 -> 64 projection: 6 row tiles, 1 column tile
g.latency, g.interval, g.cycles(256), g.energy_pj(256)["total"], g.crossbars

q, log_q = GEMM(core, 768, 64), GEMM(core, 64, 64, "log")
s = Schedule([Stage("q", q, 256), Stage("log_q", log_q, 256, needs=lambda t: [("q", t)])])
s.T, s.path, s.busy, s.energy_pj
```

## Against the RTL-exact model

Known gaps: each DIMM job is about 20 cycles short of the RTL (which waits for the slices to go idle, then decodes and
starts); no kernel defines `first_out` / `tail` yet, so the hand-off is store-and-forward. Not in `sim/` yet: an area
model, the streamed hand-off per kernel, and the operators of a full encoder layer (LayerNorm, GELU, the residual add,
the output projection).
