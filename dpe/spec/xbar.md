# `dpe` — the NL-DPE crossbar, row-parallel interface

The block's model (`dpe/utils/nldpe.py`, its numbers in `dpe/utils/nl_dpe.json`) and both RTL files implement it:
`dpe/rtl/dpe_nldpe.v`, the behavior model, and `dpe/rtl/dpe_blackbox.v`, the VTR port contract.

This spec replaces v2's interface and timing (`git show v2-final:v2/sim/spec/dpe_nldpe.md` §4–§5). It keeps v2's
numeric contract unchanged (§2 and §6 there): int8 stationary weights, int8 inputs, an exact integer MAC into an
int32 accumulator, and the integer output-stage forms with the `trunc8` low-byte rule.

## 1 Function

One pass computes, for the input vector $x$ (int8, $R$ rows) and the weights $W$ (int8, $R \times C$):

$$
y = x\,W \ \text{(int32, exact)}, \qquad \text{out} = \mathrm{form}(y) \ \text{(one byte per column)}
$$

- **Forms:** REGULAR $\mathrm{trunc8}(y)$, ACTIVATION $\mathrm{trunc8}(\max(y, 0))$,
  EXP $\mathrm{trunc8}(1 + y + \lfloor y^2/2 \rfloor)$, LOG $\mathrm{trunc8}(y - 1)$.
- **Extent:** rows $\ge$ `ROWS_USED` read as zero. Columns $\ge$ `COLS_USED` drain as zero bytes; the first
  `COLS_USED` bytes are the pass's window.
- **Two rows per column:** the DIMM (`rtl/spec/dimm.md` §4, 2026-10-23) preloads the identity stacked twice where
  $R \ge 2I$ (rows $r$ and $I + r$ to column $r$, `ROWS_USED` = $2I$), so the pass's row sum adds its two log
  operands before EXP; the EXP form has period 256 in $y$, so the byte equals the one from the truncated sum.
- **Values:** unchanged from v2. Only the interface and the timing are new.

## 2 Parameters

| parameter | model name | meaning |
|---|---|---|
| `KERNEL_WIDTH` | $R$ | rows |
| `NUM_COLS` | $C$ | columns |
| `PRECISION` | $P$ | bits per input and output element, 8 (`nl_dpe.json` `P`) |
| `ROWS_USED`, `COLS_USED` | | the pass extent (P29), $1 \le$ `ROWS_USED` $\le R$, $1 \le$ `COLS_USED` $\le C$ |

`DPE_BUF_WIDTH` (40) is removed: the data ports are $R$ and $C$ bits wide.

## 3 Ports

| port | width | dir | meaning |
|---|---|---|---|
| `data_in` | $R$ | in | during a burst, bit $r$ = bit $b$ of $x_r$, plane $b$ in the burst's cycle $b$ ($b = 0 \ldots P - 1$, LSB first) |
| `w_buf_en` | 1 | in | the plane strobe: high in each of a burst's $P$ cycles |
| `MSB_SA_Ready` | 1 | out | a burst may start in this cycle |
| `data_out` | $C$ | out | during the drain, bit $c$ = bit $b$ of output byte $c$, plane $b$ in the drain's cycle $b$ |
| `reg_full` | 1 | out | high in each of the drain's $P$ cycles (the drain's word valid) |
| `dpe_done` | 1 | out | pulse one cycle after the drain's last plane |
| `shift_add_done` | 1 | out | pulse one cycle after the MSB plane fires |
| `nl_dpe_control` | 2 | in | the output form (REGULAR 0, ACTIVATION 1, EXP 2, LOG 3), latched with the weights |
| `shift_add_control`, `shift_add_bypass`, `load_output_reg` | 1 each | in | reserved, unused (v2) |
| `load_input_reg` | 1 | in | the weight strobe, simulation twin only; tied 0 in every VTR twin |
| `shift_add_bypass_ctrl` | 1 | out | tied 0 (v2) |
| `clk`, `reset` | 1 each | in | |

So a crossbar has $R + 7$ input pins and $C + 5$ output pins besides the clock and reset (`nl_dpe.json`
`control_pins`, `status_pins`; `nldpe.pins`). These are the pins of the
row-parallel tile (`local/dse/stage1/docs/experiment.md` §5.1).

**Weights** are preloaded, never strobed (`PLAN.md` R8). The testbench writes every `weights[r·C + c]` and `mode_q`
through the hierarchy after each reset. The strobe path (`load_input_reg`, weight byte on `data_in[7:0]`) exists only
in the simulation twin.

## 4 The pass

**Burst rule.**
- A burst is $P$ consecutive cycles with `w_buf_en` high. Its first cycle has `MSB_SA_Ready` high.
- Planes arrive LSB first, one per cycle, without gaps.
- A strobe while `MSB_SA_Ready` is low and no burst is in progress, a gap inside a burst, or a ninth strobe is a
  producer error. The behavior model sets a sticky simulation-only `err` flag, and the testbenches check it.

**Timing rule.** For a burst ready at $t_{rdy}$ (event names as in the simulator):

```text
load_start    = max(t_rdy, acam_prev + 1)        (the first pass: max(t_rdy, 0))
load_end      = load_start + P - 1               (the last plane arrives)
compute_start = load_start + 1                   (each plane fires the cycle after it arrives)
msb_fire      = compute_start + P - 1            (= load_start + P)
acam          = max(msb_fire + 1, drain_end_prev + 1)
drain_start   = acam + 1
drain_end     = acam + P
next ready    = acam + 1                         (MSB_SA_Ready rises)
```

- **No add cycle:** each plane's partial sum is accumulated as it fires (LSB first, the MSB subtracted), and the
  ACAM fires the cycle after the MSB plane.
- **One accumulator, one output register:** the next burst may start only after the ACAM has freed the accumulator
  (`acam + 1`). The ACAM waits for the output register's previous drain.
- **The output register never binds.** `load_start` $\ge$ `acam_prev + 1` gives
  `acam` = `msb_fire + 1` = `load_start + P + 1` on every pass, while the previous drain ended at `acam_prev + P`.
  The `max` stays in the rule and in the model, and a model test asserts that it never binds.
- **The extent does not change the time.** Every pass loads $P$ planes and drains $P$ planes. `ROWS_USED` and
  `COLS_USED` change only the values (and the energy, which charges the input buffer per row used, §6).

With $P = 8$, one pass alone takes 18 cycles, and passes start every 10 cycles back to back:

```text
cycle   0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15 16 17 18 19 20 ...
load    b0 b1 b2 b3 b4 b5 b6 b7       b0'b1'b2'b3'b4'b5'b6'b7'
fire       b0 b1 b2 b3 b4 b5 b6 b7       b0'b1'b2'b3'b4'b5'b6'b7'
acam                             A                             A'
drain                               d0 d1 d2 d3 d4 d5 d6 d7       d0'...
ready   1  1  1  1  1  1  1  1  0  0  1 (the second burst starts at 10)
```

For $M$ passes back to back from cycle 0, the last drain plane is at $10(M - 1) + 17$, so $T(M) = 10M + 8$.

**Status semantics.**
- `MSB_SA_Ready`: high from reset, and during a burst. Low from `load_start + P` until `acam`. High again from
  `acam + 1`. A producer that counts its own strobes (`att_ctrl`, `rtl/spec/top.md` §10 item 1) needs no change.
- `reg_full`: high exactly in `drain_start` … `drain_end`. Every module uses it as the drain's word valid.
- `dpe_done`: a pulse at `drain_end + 1`.
- `shift_add_done`: a pulse at `msb_fire + 1`.

## 5 The model

`dpe/utils/nldpe.py`, pure functions:
- **function:** `pass_values` (the exact MAC, `trunc8` and the forms of `dpe/utils/nldpe_ref.py`, at the pass's
  extent; `extent` is the RTL's guard);
- **timing:** `pass_events`, the rule of §4 with the named latencies `FIRE_LAT`, `ACAM_LAT`, `DRAIN_LAT`, `RDY_LAT`;
  `pass_cycles`, one pass in cycles;
- **cost:** §6.

The simulators run on it: `sim/legacy/framework/crossbar.py` (`Crossbar`, `CrossbarGroup`: n crossbars in lock-step,
the traced times and the counts) and `sim/core.py` (`Core`, `CorePass`).

The model's closed form, used by its tests, is:
- passes back to back: `load_start`$_m$ = $\max(t_m, \text{load\_start}_{m-1} + P + 2)$;
- every event at a fixed offset from `load_start`: `compute_start` +1, `msb_fire` +$P$, `acam` +$P$+1,
  `drain_start` +$P$+2, `drain_end` +$2P$+1.

## 6 Energy and area

Every number is in `dpe/utils/nl_dpe.json` with its source; the rules are `nldpe.py`'s.

- **Energy per pass** (`pass_energy_pj`): v2's prices. The whole array fires: the cells once per input plane, the
  ACAM on every column, the output buffer per column; the input buffer is charged per row used (P29), each buffer
  byte at its accesses per byte. **The port traffic** (`port_energy_pj`, 2026-10-23, user): the port is $R$ bits in
  and $C$ bits out per cycle, so a pass moves $P$ planes of the rows in use in and $P$ planes of every column out,
  priced per bit (`port`: the block-RAM access price per bit of its 40-bit port, so the term is continuous with the
  pre-bit-plane 40-bit words without their rounding).
- **Area** (`area_um2`, `logic_area_um2`): the cells, the ACAM with its XOR, the input buffer (one plane, $R$ bits)
  and the output buffer ($C$ outputs of $P$ bits); no DAC.
- **The tile** (`tile_shape`; `local/dse/stage1/docs/experiment.md` §5.1): the height from the $R + 7$ / $C + 5$ pins,
  `pins_per_tile_row` per tile row; the width from the logic plus COFFE's local input crossbar (`local_crossbar_um2`,
  for $R$ = 64, 128, 256, 512 only), in grid cells of `mwta_per_cell` MWTA.

## 7 Gates

- **The model:** its self-test (`python3 dpe/utils/nldpe.py`): the values against the bit-serial sum written out at
  every extent and form, §5's closed form, the 9 DSE tiles and two passes by hand.
- **The RTL:** `dpe/tb/run_dpe.py` runs `dpe/tb/tb_dpe.v` (iverilog) against the model: every pass event, the status
  pulses and every drained plane, at 64×64 and 16×40 (`P` = 8) and 64×64 (`P` = 4), in every mode, at full and
  partial extents, back to back and offered late; planted faults in a copy of the RTL must fail.
- **The simulators:** `sim/legacy/tests/testCrossbar.py` and `testTrace.py` (the closed form hand-written, the
  never-binding output register, the extent leaving the time unchanged, the traced phases); `sim/tests/testCore.py`.
- **GATE 2:** the modules' 64×64 corpora exercise every crossbar.
- **VTR:** the head smoke at 128×64 with `vtr/arch/` (the crossbar count, Fmax, CLB, memory).
