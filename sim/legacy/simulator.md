# The block's model: one behavior model per module

Tags:
- **[derived]**: from the formulas here;
- **[estimate]**: not backed by a run.

The hardware is in `rtl/spec/architecture.md` and `dpe/spec/xbar.md`.

## 1 Overview

**What the simulator is for.**
1. **The RTL gates.** For every module and for the head, it produces each test case's expected values and expected
   port events. The case writer runs the model, checks its values against the oracle (GATE 1), and writes the files
   the testbench compares against (GATE 2).
2. **The DSE.** It produces cycles, energy and resources for the 432 attention candidates and the 48 FC rows, from the
   same models.
3. **Later, full models.** Heads, layers, FFN and LayerNorm are built by composing the same modules.

**Central rule** (user, 2026-10-14): **one behavior model per RTL module.** A model executes what its module does:
crossbar passes, CLB stages, memories, start decisions. Each step:
- computes the values it produces;
- computes the cycle at which they appear;
- adds its operations to the counts.

Values, cycle counts and energy all come out of the same execution. There is no separate cycle model.

**Two things stay separate on purpose:**
- **The oracle** (`oracle/`): the math only, in numpy, with no hardware structure. It is the independent witness of
  GATE 1 and never shares code with a model.
- **Closed forms**, such as $T(p) = T_{fill} + (p - 1)T_{steady}$, the DIMM tile total or the softmax stream floor.
  They are tests that the behavior must reproduce under back-to-back arrivals, and they explain results. They are
  never a second model.

**Requirements.**

| item | requirement |
|---|---|
| exactness | values bit-exact to the oracle; every port event equal to the RTL testbench's ($\Delta = 0$) on the 64×64 corpora |
| granularity | the module boundary of `architecture.md`: the same module names, parameters, ports and window events |
| speed | one attention head in about a second; the 432-candidate sweep in minutes; a full model in minutes [estimate] |
| extensibility | new modules and new workloads without changes to existing modules; a second crossbar type (Azure-Lily) later, through the platform layer (§4.7) |
| reuse | the certified integer crossbar math, the pass grammar, the platform files and the prices, copied with sha256 provenance |

**Design principle: timed dataflow.** Time travels with the data. Every window carries its values and the cycle of
its first word. A module's step reads the times of its inputs and computes the times of its outputs by the hardware's
rules: the pass grammar, register stages, start decisions. Nothing steps cycle by cycle, and there is no global clock
and no event queue.

Two alternatives are rejected:
- **A cycle-by-cycle simulator.** It is an RTL written a second time: slow, and a second RTL to maintain.
- **A closed-form cycle model beside a value model.** That is two code paths that drift apart, and closed totals
  cannot be connected port to port. A layer model built from them has to re-implement its modules.

## 2 Trust chain and co-design

```text
 spec (architecture.md, rtl/spec/<module>.md)
   -> oracle (numpy math)            -- GATE 1: model values == oracle, every stage, every case
   -> behavior model (this simulator) -- GATE 2: RTL values and every port event == model, every case
   -> RTL (sim twin; VTR twin checked against it by the structure gate)
```

Trust flows downward only, and the spec arbitrates. The model is the RTL's twin at the module boundary: it has the same
names, parameters, ports and events. That makes it both the RTL's reference and the DSE's engine.

**Co-design loop for a new module** (for example a LayerNorm):
1. Its spec fixes the port contract (the format of `architecture.md` §3).
2. Its oracle states the math.
3. Its model is written, with basis model-only. The DSE can already evaluate it.
4. Its RTL is written to the same ports.
5. GATE 2 pins the model's named latencies; the basis becomes rtl-pinned.

**For a changed module:** model and RTL change together. A latency changed on only one side fails GATE 2. A timing
that changes on purpose updates the module's closed-form test in the same step.

## 3 Interfaces

### 3.1 Time convention

- Time is counted in integer cycles of the design's clock (one clock domain). VTR's Fmax converts cycles to ns.
- Cycle 0 is the cycle `start` is high, as in the testbenches.
- A word's time is the cycle it is valid at its producer's output port.
- A window's time is the time of its first word. Word $c$ of the window is at time $+\,c$ (W1: windows are gapless).
  Since 2026-10-22 every data port is plane-framed (`architecture.md` §3.1): a window is 8 plane words, word $b$ =
  bit $b$ of every element, so a window takes 8 cycles whatever its size.
- A credit's time is the cycle the consumer's pulse is high.
- Every latency between a producer's output and a consumer's decision is a named constant of the module that has it
  (for example a registered hand-off). Nothing is implicit.
- **Traced times (2026-10-18).** A time in a model is a `Time` (`sim/legacy/framework/trace.py`): an `int` that remembers
  how it was reached, as a chain of (label, cycles) segments from an origin (a source's availability, the start).
  `max` keeps the winner's chain; `t + n` appends a segment labeled by the current context: the engine labels every
  step with its module's role, the crossbar labels its load, compute and drain, the models label the words of a port
  and the drain words a consumer takes (`stream`, `dpe_drain`); every other named latency is `logic`. Segments of one
  label merge. So the time of a run's last event carries the critical path that set it, and its segments' cycles add
  up to that time exactly (`experiment.md` §9.3). Values never change: a `Time` compares,
  prints and serializes as its int. A tie in a `max` keeps the first argument: one of two equally critical paths.
  The chains cost about three times the run time (a head 47 → 140 ms; F2 27 → 40 s); `trace.enable(False)` turns
  them off for a run that needs no breakdown.

### 3.2 Records

| record | fields | meaning |
|---|---|---|
| `Window` | `port`, `ch`, `unit`, `w`, `t`, `vals` | window `w` of unit `unit` on channel `ch`, first word at cycle `t`; `vals` = numpy array of its $W$ elements (`None` in timing-only mode) |
| `Credit` | `port`, `unit`, `t` | the consumer freed the buffer of `unit` at cycle `t` |
| `PortSpec` | `name`, `dir`, `discipline`, `E`, `Q`, `W`, `L`, `unit`, `CAP`, `planes` | a port of `architecture.md` §3.1–§3.3; `discipline` ∈ {push + credit, burst on ready, push, pulse}; a pulse port is a one-bit wire with one pulse per unit (a credit, `x_rdy`, `run_done`) and carries no windows. `planes` = 8: plane framing (`planePort`; `words` = 8, `lanes` = $\lceil E/8 \rceil$); 0: element framing ($\lceil W/Q \rceil$ words: the job ports). `planeWords(values, E, W)` encodes a window for the testbench files |
| `Step` | `process`, `unit`, `t_decide`, `t_start`, `t_done`, named events | one job: the times the testbench also logs |
| `Counts` | passes per (mode, rows, cols); CLB adds, compares, selects; memory reads and writes in bytes; FIFO words | the energy ledger, per module |
| `Resources` | crossbars per mode and extent; memories (words × bits, count) | per module |
| `Report` | cycles (last output word + 1); `Step` records; port events; `Counts`; `Resources`; energy; basis per module; values (optional) | one run of a workload |

The port events of a `Report` are written in the same line format as the testbenches' port monitors, so GATE 2 is a
plain comparison.

### 3.3 The module contract

**Declaration:**
1. **Name and parameters.**
   - `NAME` = the RTL module name; parameters keep their RTL names.
   - `derive(params)` returns the RTL's localparams, with the same formulas.
   - `guard(params)` rejects the same parameter sets as the RTL's elaboration guards.
2. **Ports.** One `PortSpec` per RTL port.
3. **Processes.** A process is an in-order job sequence of the module; its steps are the jobs. For example, the DIMM
   has an A-loader process (one step per input row or window), a B-loader process, and a tile-job process. A step
   declares what it needs:
   - windows of an input port, by count;
   - credits, by unit index;
   - progress of another process of the same module.
4. **Carried state**, and the rule that resets it.
5. **Basis**: rtl-pinned or model-only.
6. **Resources.**

**Behavior.** `step(process)` executes one job:
1. read the inputs (values and times);
2. compute the outputs (values and times) by the module's hardware rules;
3. emit the windows and the credits;
4. record the step's events;
5. add the counts.

**Invariants** (each one is tested, §7):
- **I1 pure:** a step depends only on its inputs, the credits it read and the module's state.
- **I2 in order:** a process steps its units in order, and a port's windows leave in order.
- **I3 causal:** an output's time is at least the time of every input it depends on plus the named latency. A credit
  is returned after the unit's last read.
- **I4 value-independent timing:** turning values off changes no time and no count.
- **I5 one source:** every latency the RTL has is a named constant in its module's model and spec, and nowhere else
  in the simulator.

## 4 Architecture

### 4.1 Structure

```text
 workloads:  attention_head(shape, config, mapping) -> Graph;  fc(K, N, config) -> Graph;  (later: encoder, model)
                 |
 Graph:      modules + edges (output port -> input port, CAP) + external ports; a Graph is itself a module
                 |
 modules:    gemm_top, dimm_tile_top, softmax_online_top, softmax_online_acc, att_ctrl, source, sink
             (sim/legacy/models/, sim/legacy/framework/environment.py)
                 |  built from
 primitives: Crossbar, CrossbarGroup (values + pass timing, sim/legacy/framework/crossbar.py)   stages: Delay, Tree, Map, Fifo, Memory
                 |
 engine:     runs ready steps until every process is done  ->  Report (cycles, events, values, counts, resources, basis)
                 |
 platform:   configs, prices (energy), area model (crossbars exact + CLB / memory fitted from VTR)  ->  DSE rows
```

### 4.2 The crossbar primitive (`Crossbar`, `CrossbarGroup`)

`Crossbar` models one `dpe` (`sim/legacy/framework/crossbar.py`, on the block model `sim/nldpe.py`; the charter
is `dpe/spec/xbar.md`). Its configuration:
`R, C, P`, the weights (or identity), the output-stage mode and the extent (rows, columns; `architecture.md` §1). On
NL-DPE the output stage is the ACAM, with the modes REGULAR, EXP and LOG; a mode the platform's output stage does not
have is rejected. One call, `run(x, tReady)`, does all of this:
- **Values:** an int8 MAC to int32, then the ACAM form of the mode ($\mathrm{trunc8}$, $\mathrm{EXP}$ or
  $\mathrm{LOG}$). This is the certified integer math (the block model's).
- **Timing:** the bit-plane pass rule (user, 2026-10-21/22), one pass at a time, on the crossbar's own state:

  ```text
  load_start    = max(t_ready, acam_prev + RDY_LAT)          a burst of P planes, LSB first, one per cycle
  compute_start = load_start + FIRE_LAT                      each plane fires the cycle after it arrives
  msb_fire      = compute_start + P - 1
  acam_done     = max(msb_fire + ACAM_LAT, out_free)         out_free = drain_end_prev + 1: never binds
  drain_start   = acam_done + DRAIN_LAT                      P drain planes of C bits
  drain_end     = acam_done + P
  ```

  So a pass alone takes $2P + 2$ = 18 cycles and back-to-back passes start every $P + 2$ = 10, on every array and at
  any extent: the extent sets the values and the energy only. `P` comes from the platform (8 on NL-DPE). Until
  2026-10-22 the crossbar had a pre-bit-plane port each way: LOAD $= \lceil 8\,rows/40 \rceil$ and OUTPUT
  $= \lceil 8C/40 \rceil$ words, the certified pass grammar of `pass_engine`.

- **Result:** the output window (values, time `drain_start`) and the pass events, plus one pass added to the counts.

`CrossbarGroup(n)` models $n$ crossbars run in lock-step from one leader, as the RTL does: a DIMM wave, an accumulator
group, a GEMM's tiles. It has one timing state and the values of all $n$ crossbars computed in one numpy operation.
The DIMM's slices are lock-step by design (`architecture.md` §4.4), so the model runs one timing state for the whole
farm. The slices appear only in the resources.

### 4.3 Stages (inside modules only)

| stage | values | time |
|---|---|---|
| `ready(*t)` | — | a decision: the first cycle at which every condition holds (the latest time; `None` = no condition) |
| `Delay(k)` | unchanged | $+k$ |
| `Tree(levels)` | exact integer sum of the inputs | $+$ levels (registered) |
| `Map(fn, k)` | `fn` per element: narrowing, sign, clamp, compaction | $+k$ |
| `Serial()` | — | one unit at a time: a unit ready at $t$, busy $n$ cycles, starts at $\max(t$, the end of the previous unit$)$ (a word writer, a reader) |
| `Buffer(entries)` | — | entries in rotation: unit $u$ may enter only after unit $u -$ `entries` released its entry; an early unit is a producer overrun (an error) |
| `Fifo(depth)` | unchanged | a word is read at $\max$(its write time + 1, the reader's decision) |
| `Memory(slots)` | the words of each slot | a slot is valid at its last write + 1; a read returns one cycle after its address |

The $k$ of each use is a named constant of its module (I5); a plain fixed latency is just $t +$ `NAME_LAT` in the
module. Stages never connect two modules: modules meet only at their ports (`architecture.md` §1). A module model is
the wiring of its spec's blocks: each block is one stage or crossbar object, created once, and each step calls them in
order (for example `sim/legacy/models/dimmTile.py`: converters, writers, staging buffers, slots, the farm). `Repack`,
the softmax's 5-byte packer, was dropped with the bit-plane pass (2026-10-22).

### 4.4 Module models

| module | processes (one step = ) | what a step computes | built from | must reproduce |
|---|---|---|---|---|
| GEMM `gemm_top` | rows (one row) | the $V \times H$ tiles as a `CrossbarGroup` (REGULAR); the bit-serial mod-256 tree; output planes timed by the pass rule plus the tree and output register | v2 `gemm_sim` (values), the `gemm_top` structure | `rtl/spec/gemm.md`'s closed form ($10M + 8 + L_W$); the 48 FC snapshot rows (energy, area) |
| tiled DIMM `dimm_tile_top` | A loader (one input row or window), B loader (one input row), tile (one job) | loaders: LOG converters (`Crossbar`, LOG), distribution, staging, slot writes. Tile: the decision; the start latency; per wave one `CrossbarGroup` pass of the farm on $\mathrm{EXP}(\mathrm{trunc8}(L_A + L_B))$; signs; the per-plane trees and the root; narrowing; the output planes | v2 `dimm_tile_sim` (values) | `rtl/spec/dimm.md` §5's closed form for back-to-back jobs |
| online softmax `softmax_online_top` | input stage (one tile), block (one key block), run end (one run) | FIFOs and the corner-turn; store; row max; per EXP lane the feed and its bursts; row sums; the carry passes; the $\log\alpha$ window; the $\log l$ window | v2 `softmax_online_sim` (values) | `rtl/spec/softmax.md` §5's core recurrence |
| accumulator `softmax_online_acc` | block (one tile: its rescale and LOG jobs, wave by wave), run end (one run: the epilogue jobs) | the LOG and EXP groups (a `CrossbarGroup` each) under the job rules; the E9 windows | v2 `ocarry_sim` (values) | `acc_spec.md` §5's job rules |
| controller `att_ctrl` | admission (one token), job lists (one job), runs (one run) | the rules of `architecture.md` §4.7 | new | — |
| source, sink | X source (one burst on `x_rdy`), $O_8$ sink (takes every word) | the head's environment | new | — |

Each model starts from the certified v2 kernel named in the table for its values. Until 2026-10-22 it also
reproduced that kernel's RTL-pinned timing (the pre-bit-plane pass). Since the bit-plane pass, "must reproduce" is the
module spec's closed form, written by hand in the model's test; the RTL pass pins the latencies again by GATE 2.

### 4.5 Graphs and workloads

- `Graph(name, modules, edges, ports, credits)`: the edges are the RTL's wires.
  - A **data edge** connects an output port to one or more input ports (fan-out). Written `(a, b, ch)`, it puts the
    producer's channel $c$ on the consumer's channel $c + ch$, so several producers can feed one multi-channel port
    (the GEMM copies into a DIMM port). Every consumer channel has exactly one producer.
  - A **credit edge** `(giver, taker)` routes the credits a port gives (a credited input, or a pulse output) to the
    port that takes them (a credited output, or a pulse input). By default a credited consumer credits its only
    producer, so a one-to-one edge needs no credit edge. A credit edge is needed when the RTL wires the credit to a
    controller (the DIMMs' staging credits go to `att_ctrl`), or when the producer has several consumers.
  - A push producer may feed a credited consumer whose credits are routed to a controller: the controller then holds
    the credit loop (`att_ctrl` admits a token only when the staging has room).
  - A pulse output may stay open: its pulses are dropped and not logged (the accumulator's `run_done` in its own test
    graph).
  - The graph's external ports make it usable as a module.
- **Flattening:** the engine runs the flattened graph, with hierarchical names such as `head.qk.a_loader`. Composition
  therefore costs nothing at run time.
- **Workload builders** (`sim/legacy/models/fc.py`, `attentionHead.py`):
  - `attention_head(shape, config, mapping)`: the graph of `architecture.md` §4.1, with the same instances and
    connections as `att_head` (checked by the structure gate);
  - `fc(K, N, config)`: one GEMM with a row source and a sink;
  - later, `encoder_layer` (heads + FFN + LayerNorm + residual add) and `model` (layers in sequence or pipelined),
    each a graph of graphs.
- **Schedules are controllers.** How heads share one engine, or how layers pipeline, is a controller module like
  `att_ctrl`, never code inside a module.

### 4.6 The engine

1. Flatten the graph. Create one window queue per edge channel and one credit queue per edge. Give each producer its
   `CAP`.
2. Repeat: pick any process whose next step is ready, and run that step. A step is ready when:
   - its input windows are queued;
   - its credits are queued;
   - the processes it depends on have progressed far enough.
3. Stop when every process has finished its units. If no process is ready before that, raise a deadlock error that
   lists what each waiting process needs.
4. Build the `Report`.

**Determinism:** the result does not depend on which ready process runs first. A step reads only finished data (I1),
so any order gives the same values, times and counts. A test runs every workload with random pick orders.
`architecture.md` §5.3 guarantees that some process is always ready.

### 4.7 Platform: energy, area, Fmax

- **Platform** (`sim/legacy/platform/`; user, 2026-10-14). A platform is one crossbar type. Its config gives the crossbar's
  `P` and output stage, the prices and the crossbar area (the config's port width now enters only the prices: since
  2026-10-22 the crossbar's timing has no `BUF`). NL-DPE is the only platform implemented. The layer stays open for a
  second type (Azure-Lily) later:
  - no model hard-codes an NL-DPE value: `Crossbar` reads `P` and its output stage from the platform, and prices
    and area come from the platform files;
  - the DIMM, the online softmax and its accumulator are built on EXP and LOG passes, so they are NL-DPE modules. An
    Azure-Lily head would be a different graph, with its own modules for those steps;
  - nothing for Azure-Lily is built now: no module models, workloads or tests. Its config comes along with the
    platform copy only because the copied self-tests load both configs.
- **Energy** = $\sum$ counts × prices, from the platform files and `cost.py`:
  - crossbar passes: the whole array fires (the cells, the ACAM on every column, the output buffer and the drain);
    only the rows in use are read, so the input-buffer bytes and the input port words follow `ROWS_USED` (P29;
    user 2026-10-17, before that every pass was priced as the full array on both sides);
  - CLB adds and compares;
  - memory bytes per access;
  - FIFO traffic.

  Weight programming is reported separately as setup, never in the per-inference energy. The counting rules are those
  of `v2/sim/spec/simulator.md` §4. FIFO traffic is counted as memory bytes (each word written once and read once),
  and the DIMM counts one pairing add per product and one compare per narrowed output, as v2's attention ledger did
  (2026-10-15). CLB selects are counted but not priced, as in v2.
- **Area:**
  - crossbars are exact: count × the tile footprint `area.footprint(R, C)`. Since 2026-10-22 this is the
    row-parallel rule of `experiment.md` §5.1: the height from the pins, the width from the logic plus COFFE's local
    crossbar; the rule and its constants are the block model's (`sim/nldpe.py` `tile_shape`,
    `sim/nl_dpe.json`). Until then it was the arch XML's tile, which the v2 regression tests keep as
    `rule="legacy"` (a frozen table, `platform/legacy_tile.json`, so it survives the XML swap);
  - memory blocks are predicted (`area.predicted_mem_blocks`, 2026-10-15): every module lists its memories (words ×
    bits), each takes its cheapest dual-port mode of the arch's 20 Kb block (1024 × 20 or 2048 × 10: ⌈bits / 20⌉
    blocks up to 1024 words), and copies that share every address and write enable (`Resources.mem_shared`: the
    accumulator's per-crossbar slot memories) pack by their summed width. At the head smoke point the inventory equals
    the RTL's 70 inferred memories and the prediction equals VPR's packed count (376);
  - CLB comes from VTR per row.
- **Fmax** comes from VTR per row; latency in ns = cycles × 1000 / Fmax.

### 4.8 Layout

```text
sim/legacy/            this model (its README.md is the map and the rules of the code):
  framework/             cycleMath, errors, records, module, graph, engine, stages, environment (Source, Sink),
                         crossbar (Crossbar, CrossbarGroup: the dpe primitive), trace
  models/                gemm, dimmTile, softmaxOnline, softmaxAccumulator, attentionController (the module
                         models); fc, attentionHead (the workloads that wire them)
  platform/              platform (+ azure_lily.json; sim/nl_dpe.json), prices, area; rows (a run priced into a DSE
                         row), breakdown (latency by phase, energy by role, area by component)
  tests/                 the module tests (f2_check.py runs them)
dpe/rtl/, dpe/spec/    the crossbar: nldpe.v, nldpe_blackbox.v; xbar.md
rtl/                   the modules built on it (rtl/README.md): spec/<module>.md; sim/ and vtr/, the twins;
                       tb/<module>/ with cases.py (the case writer: stimulus -> model run -> GATE 1 against the
                       oracle -> the testbench's expected files, with the weights as $readmemh files the testbench
                       preloads; R8), gen_cases.py and run_*_rtl.py; oracle/ (the numpy oracles); tools/ (the gates)
vtr/                   arch/, clock.sdc, the runner, the DSE driver, the watcher
```

## 5 Policies

| policy | rule |
|---|---|
| domain | A model's guard is its RTL's guard. It runs outside that guard only with `model_only=True`, and every result then carries basis model-only. |
| named latencies | Every RTL latency is a named constant in its module's model and spec (I5). GATE 2 fails when one side changes alone. |
| pinned against | Each model records the sha256 of the RTL sources its last GATE 2 passed on. A changed RTL marks the model stale until the gate passes again. |
| basis | A `Report` carries the basis of each module. A workload result is model-only if any module or any arrival pattern in it is. |
| timing-only | `values=False` runs the same steps without the arithmetic; times and counts stay identical (I4). |
| independence | The oracle imports no model code and the model imports no module oracle (`rtl/oracle/`). Only the case writer uses both. The block's values are the simulators' block model's (`sim/nldpe.py`); the RTL is checked against the testbench's own golden (`dpe/tb/golden.h`; `make -C dpe/tb test`). |
| no glue | Modules connect only through ports. A transform a connection needs belongs to a module. |

## 6 Scaling

- **Work grows with steps, not with cycles.** A step is one token row, one wave of a lock-step group, one loader group
  or one key block.
- **Example**, ViT-B/16 at 128×64, reference candidate [estimate]: about 5,000 steps, each a few numpy operations,
  i.e. well under a second:
  - 512 QK waves and 512 PV waves;
  - 256 tokens × 3 GEMMs, plus their converters;
  - about 1,000 softmax passes;
  - about 1,000 accumulator waves.
- **The 432-candidate sweep** takes minutes [estimate]. A 12-layer, 12-head model is about 150 heads, i.e. minutes
  [estimate]. Sweeps can run timing-only.
- **Memory:** events are kept as arrays (time, unit, window, channel). Values are kept only when asked for.

## 7 Validation plan

| gate or test | checks |
|---|---|
| structure | every model against both RTL twins: name, parameters, derived values at a set of builds, guards, ports. The head workload against `att_head`'s instances and connections. |
| GATE 1 (in each case writer) | the model's values at every stage == the oracle's, bit-exact |
| GATE 2 (the RTL gates of `architecture.md` §7) | the RTL's values and every port event == the model's ($\Delta = 0$) |
| counts | the testbench's crossbar pass counters per mode == the model's counts |
| closed forms | back-to-back runs reproduce the crossbar's closed form (`dpe/spec/xbar.md` §5), `gemm_sim.cycle_model`, `tile_cycle_model`, `softmax_online_cycle_model` and `ocarry_cycle_model` wherever the datapath is unchanged |
| determinism | random pick orders give identical Reports |
| timing-only | values off: identical events and counts |
| composition | a graph run as a module == the same graph flattened |
| mutants | a latency +1, a dropped credit, a wrong extent: each must fail at least one check above |
