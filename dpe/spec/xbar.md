# `dpe` — NL-DPE crossbar hard block: hardware specification

`dpe` is an analog crossbar with an ACAM output stage (NL-DPE), an FPGA hard block placed in VTR architectures. It
takes one input vector as P bit planes (one plane per cycle, all rows in parallel), and returns one output byte per
column as P bit planes (one plane per cycle, all columns in parallel).

The block has three views that this document defines together; they agree cycle for cycle:

| view | file | role |
|---|---|---|
| behavior model (RTL, simulation) | `dpe/rtl/nldpe.v` | module `dpe`; the reference for cycle behavior |
| port contract (RTL, VTR) | `dpe/rtl/nldpe_blackbox.v` | module `dpe`, `(* blackbox *)`, ports only |
| golden model (C++) | `dpe/tb/golden.h` | values and timing rule; the reference the RTL is checked against |
| simulator's block model (Python) | `sim/nldpe.py`, `sim/nl_dpe.json` | the simulators' values and timing; cost, tile rule |

Notation: R = `KERNEL_WIDTH` rows, C = `NUM_COLS` columns, P = `PRECISION` bits per element.

## 1 Overview

```text
 data_in[R-1:0] --> plane_q --> bit-serial shift-add --> ACAM ---> obuf ---> data_out[C-1:0]
  (plane b,         (1 plane,    accumulator acc[C]       (mode_q   (C x P    (plane b, LSB first,
   cycle b)          fire_v,     32-bit, R x C weights     form,     bits)     reg_full high)
 w_buf_en --------> fire_b)      s_b = sum_r plane_b[r] W  trunc8)
                                 acc += s_b << b, MSB subtracted
 control: ld_cnt (burst), acam_fire, draining/drain_b  -->  MSB_SA_Ready, shift_add_done, reg_full, dpe_done
```

- One pass = one burst of P input planes, then P output planes. Each input plane is registered (`plane_q`), and fires
  into the accumulator the cycle after it arrives. The ACAM fires the cycle after the MSB plane and loads the output
  register `obuf`; `obuf` drains one plane per cycle.
- There is one accumulator and one output register. The next burst may start in the cycle after the ACAM fires.
- Clock domain: single clock `clk`, rising edge. Every state element is in this domain.
- Reset: `reset` is synchronous and active high. It clears the control state (`ld_cnt`, `fire_v`, `fire_b`, `err`,
  `acam_fire`, `shift_add_done`, `draining`, `drain_b`, `reg_full`, `dpe_done`, `shift_add_bypass_ctrl`), sets
  `MSB_SA_Ready` to 1, and clears `wr_ptr` and `mode_q` (mode 0, REGULAR). It does not clear `weights`, `plane_q`, `acc`
  or `obuf`; weights and mode are loaded after reset (§4.5).
- `data_out` is combinational from `draining`, `drain_b` and `obuf`: it is all zeros outside the drain. All other
  outputs are registered.

## 2 Parameters

| parameter | model name | legal range | default | meaning |
|---|---|---|---|---|
| `KERNEL_WIDTH` | R | >= 1; the model's int32 exactness needs R <= 131071 (`nldpe.MAX_ROWS`) | 256 | rows = input bits per plane |
| `NUM_COLS` | C | >= 1 | 256 | columns = output bytes per pass |
| `PRECISION` | P | 2 <= P <= 8 (see below) | 8 | bits per input and output element = planes per burst and per drain |
| `ROWS_USED` | | 1..R | R | rows that contribute; rows >= `ROWS_USED` read as zero |
| `COLS_USED` | | 1..C | C | columns that drain data; columns >= `COLS_USED` drain as zero |

- **Extent guard:** at elaboration (`initial`), if `ROWS_USED` < 1, > R, or `COLS_USED` < 1, > C, the model prints
  `ERROR dpe: pass extent ...` and calls `$finish`. The model function `nldpe.extent` raises `ValueError` on the same
  condition.
- **P:** the plane index `fire_b`/`drain_b` is `$clog2(P)` bits wide, so P >= 2 (P = 1 gives a zero-width index). P = 8
  and P = 4 are verified (§7). For P < 8 the weights and inputs are P-bit two's complement (the MSB plane has weight
  -2^(P-1)); the ACAM form is computed as at P = 8 and the low P bits are drained. P > 8 is not supported: the
  output register takes the 8-bit form, and no case exercises it.
- `nldpe_blackbox.v` has only `KERNEL_WIDTH` and `NUM_COLS`: `PRECISION` (8 in the architecture),
  `ROWS_USED` and `COLS_USED` exist only in the behavior model. In VTR the pin widths come from the architecture XML.

## 3 Interface

### 3.1 Ports

| port | dir | width | description |
|---|---|---|---|
| `clk` | in | 1 | clock |
| `reset` | in | 1 | synchronous, active high |
| `data_in` | in | R | input plane. In a burst's cycle b (b = 0..P-1), bit r = bit b of x_r. Also carries the weight byte on the weight strobe (low P bits), simulation only |
| `w_buf_en` | in | 1 | plane strobe: high in each of the burst's P cycles |
| `nl_dpe_control` | in | 2 | ACAM mode (REGULAR 0, ACTIVATION 1, EXP 2, LOG 3). In the behavior model it is latched into `mode_q` on the weight strobe only |
| `load_input_reg` | in | 1 | weight strobe, simulation only; shall be tied 0 in every VTR design |
| `shift_add_control` | in | 1 | reserved, unused |
| `shift_add_bypass` | in | 1 | reserved, unused |
| `load_output_reg` | in | 1 | reserved, unused |
| `MSB_SA_Ready` | out | 1 | a burst may start in this cycle (§5.4) |
| `data_out` | out | C | in the drain's cycle b, bit c = bit b of output byte c; zero outside the drain |
| `reg_full` | out | 1 | high in each of the drain's P cycles (the drain's word is valid) |
| `dpe_done` | out | 1 | one-cycle pulse, the cycle after the drain's last plane |
| `shift_add_done` | out | 1 | one-cycle pulse, the cycle after the MSB plane fires (the same cycle as `acam_fire`) |
| `shift_add_bypass_ctrl` | out | 1 | reserved, tied 0 |

Not ports: `err` (sticky error flag, §5.5), `weights`, `mode_q` (preloaded through the hierarchy by testbenches; the
names are fixed), `acam_fire`, `fire_v`, `fire_b` (internal, used by `tb_dpe.cpp`).

### 3.2 Pins and the VTR tile

Besides `clk` and `reset`: R + 7 input pins (R data, 2 mode, 5 single-bit controls) and C + 5 output pins (C data,
5 status). `sim/nldpe.py` `pins(R, C)` returns `(R + 7, C + 5)`; the 7 and 5 are `sim/nl_dpe.json`
`compute_tile.tile.control_pins` and `tile.status_pins`.

The architecture XML (`vtr/arch/nl_dpe_<R>x<C>_auto.xml`, written by `vtr/gen_arch.py`) holds the block as
`<model name="dpe">` and as tile `wc` (pb_type `wc` > `wc_slice` > `nl_dpe`, `blif_model=".subckt dpe"`). Tile pins and
their bits in `wc_slice.in` / `wc_slice.out`:

| tile pin | width | `wc_slice` bits | block port |
|---|---|---|---|
| `I` | R | `in[R-1:0]` | `data_in` |
| `IC` | 7 | `in[R+1:R]`, `in[R+2]`, `in[R+3]`, `in[R+4]`, `in[R+5]`, `in[R+6]` | `nl_dpe_control`, `shift_add_control`, `w_buf_en`, `shift_add_bypass`, `load_output_reg`, `load_input_reg` |
| `O` | C + 5 | `out[C-1:0]`, `out[C]`, `out[C+1]`, `out[C+2]`, `out[C+3]`, `out[C+4]` | `data_out`, `MSB_SA_Ready`, `dpe_done`, `reg_full`, `shift_add_done`, `shift_add_bypass_ctrl` |
| `reset` | 1 | | `reset` (non-clock global) |
| `clk` | 1 | | `clk` |

`I` and `IC` are `equivalent="none"` (no swappable pins). In the XML model every input is listed as a combinational
source of every output, and the `nl_dpe` pb_type carries `delay_constant` 2.14 ns, `T_setup` 18.91 ps and
`T_clock_to_Q` 60.32 ps; these are the architecture's timing numbers, not RTL properties.

## 4 Function

### 4.1 Data format

- Elements are signed int8 (P = 8), two's complement. Weights `W` are int8, R x C, stationary.
- A burst carries x as P bit planes, LSB first: plane b is the R-bit word whose bit r is bit b of x_r. The MSB plane
  (b = P-1) carries the sign.

### 4.2 Arithmetic

Per column c, with s_b[c] = sum over r < `ROWS_USED` of (plane_b[r] ? W[r][c] : 0):

```text
y[c] = sum_{b=0..P-2} (s_b[c] << b)  -  (s_{P-1}[c] << (P-1))        (exact integer, 32-bit accumulator)
```

This equals x·W exactly (`nldpe.compute_y`); there is no rounding and no order dependence. In the RTL plane 0 loads
`acc[c]`, planes 1..P-2 add, plane P-1 subtracts. |y| <= R·2^14, so the int32 accumulator is exact for R <= 131071.
`weights[r*C + c]` is W[r][c] (row-major).

### 4.3 ACAM output stage

The ACAM acts on all C columns in one cycle, on `acc` and the `mode_q` selected form, then keeps the low byte:

| `nl_dpe_control` | mode | form f(y) | output byte |
|---|---|---|---|
| 0 | REGULAR | y | `trunc8(y)` |
| 1 | ACTIVATION | max(y, 0) | `trunc8(max(y, 0))` |
| 2 | EXP | 1 + y + floor(y^2 / 2) | `trunc8(1 + y + floor(y^2/2))` |
| 3 | LOG | y - 1 | `trunc8(y - 1)` |

`trunc8(z)`: clamp z to [-2^31, 2^31-1], then keep the low 8 bits (two's-complement wrap, no 8-bit saturation). The
EXP intermediate is evaluated at 64 bits before the clamp (`e64` in the RTL); the clamp is active in practice only for
EXP (for the other forms |f(y)| < 2^31 whenever R <= 131071). EXP has period 256 in y for the byte, so the byte of a
sum of two log operands equals the byte computed from the truncated sum. Model: `nldpe.acam_transform(y, mode)` (`mode`
is the code in the first column; the names are `nldpe.MODES`); RTL: `y8` (combinational) selected by `mode_q`.

An invalid mode cannot occur (2 bits); the RTL default branch drives 0.

### 4.4 Extent (P29)

- Rows >= `ROWS_USED` read as zero: `plane_q[r]` is loaded 0 for r >= `ROWS_USED`.
- Columns >= `COLS_USED` drain as zero: `obuf[c]` is loaded 0 for c >= `COLS_USED`. The pass's window is the first
  `COLS_USED` bytes.
- The extent changes values (and the energy of the input buffer, §6), not the timing: every pass loads P planes and
  drains P planes.
- Use: a DIMM preloads the identity stacked twice where R >= 2I (rows r and I + r to column r, `ROWS_USED` = 2I; see
  `rtl/spec/dimm.md` §4), so the row sum adds two log operands before EXP.

### 4.5 Weights and mode

Weights and mode are preloaded. In simulation the testbench writes every `weights[r*C + c]` and `mode_q` through the
hierarchy after reset (reset clears `mode_q`). The strobe path exists in the behavior model only: while `load_input_reg`
is high, each cycle writes `data_in[P-1:0]` to `weights[wr_ptr]`, advances `wr_ptr` (row-major, wrapping at R·C - 1),
and latches `nl_dpe_control` into `mode_q`. Weight strobes shall not overlap a pass. In VTR `load_input_reg` is tied 0.

## 5 Timing

### 5.1 Burst protocol and producer obligations

1. A burst is P consecutive cycles with `w_buf_en` high, plane 0 (LSB) first, without gaps.
2. The first cycle of a burst shall have `MSB_SA_Ready` high.
3. `data_in` is sampled in each strobed cycle; outside the strobe its value is ignored.
4. The producer shall not start another burst until `MSB_SA_Ready` is high again. A strobe in the cycle right after
   the burst's last plane begins a new burst while `MSB_SA_Ready` is low.
5. The consumer takes the drain word in the P cycles with `reg_full` high; there is no back-pressure, the drain
   always runs P cycles.

### 5.2 Cycle-exact timing, P = 8

Let `ls` = `load_start` = the cycle of plane 0 (cycle 0 below). Signals are as seen in each cycle.

One pass alone:

```text
cycle           0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
w_buf_en/data   b0  b1  b2  b3  b4  b5  b6  b7
fire_v/fire_b       b0  b1  b2  b3  b4  b5  b6  b7              (compute_start 1, msb_fire 8)
acam_fire                                           A           (= shift_add_done)
reg_full                                                d0  d1  d2  d3  d4  d5  d6  d7   (drain 10..17)
data_out                                                p0  p1  p2  p3  p4  p5  p6  p7
dpe_done                                                                                 D  (18)
MSB_SA_Ready     1   1   1   1   1   1   1   1   0   0   1   1  ...                      (low 8, 9)
```

Two passes back to back (the second burst starts at cycle 10, the first cycle `MSB_SA_Ready` is high again):

```text
cycle           0..7   8   9  10..17  18  19  20..27  28  29
w_buf_en        b0-b7            b0'-b7'                          (second burst 10..17)
fire_v                 b7       b0'..    b7'                      (msb_fire 8 and 18)
acam_fire               .   A                   A'                (9 and 19)
reg_full                      d0-d7                  d0'-d7'      (10..17 and 20..27)
dpe_done                                D                  D'     (18 and 28)
MSB_SA_Ready     1      0   0   1        0   0   1                (low 8-9 and 18-19)
```

One pass alone takes 2P + 2 cycles (18 at P = 8: the last drain plane at `ls` + 17, `dpe_done` at `ls` + 18). A new pass starts every P + 2 = 10 cycles. M passes back to back from cycle 0 occupy
cycles 0 .. (P+2)(M-1) + 2P + 1, that is (P + 2)M + P cycles (10M + 8 at P = 8).

### 5.3 Event equations (any P, any extent)

Names are the model's (`nldpe.pass_events`); the RTL signal in brackets.

```text
load_start    = max(t_ready, ready_at)                  ; plane 0 on data_in; ready_at = previous acam + 1 (0 first)
load_end      = load_start + P - 1                      ; plane P-1 on data_in
compute_start = load_start + 1                          ; plane 0 fires        [fire_v, fire_b = 0]
msb_fire      = compute_start + P - 1 = load_start + P  ; MSB plane fires      [fire_v, fire_b = P-1]
acam          = max(msb_fire + 1, out_free)             ; model acam_done      [acam_fire high]
              = load_start + P + 1                      ; out_free never binds (below)
drain_start   = acam + 1                                ; first plane on data_out, reg_full rises
drain_end     = acam + P                                ; last plane on data_out
next ready    = acam + 1                                ; MSB_SA_Ready high again; ready_at of the next pass
out_free      = drain_end + 1                           ; output register free (model state)
dpe_done      = drain_end + 1       shift_add_done = msb_fire + 1 = acam
MSB_SA_Ready  : low from load_start + P (= msb_fire) through acam, high from acam + 1
```

Back to back: `load_start`_m = max(`t`_m, `load_start`_(m-1) + P + 2). Every event sits at a fixed offset from
`load_start`: `compute_start` +1, `msb_fire` +P, `acam` +P+1, `drain_start` +P+2, `drain_end` +2P+1, `dpe_done` +2P+2.

The output register never binds: a burst starts at or after the previous `acam` + 1, so `acam` = `load_start` + P + 1 is
at least P + 2 cycles after the previous `acam`, while the previous drain ended at `acam_prev` + P. A drain still
running at an ACAM can occur only after a protocol violation and sets `err`. The `max` stays in the model as a guard.

Latency and throughput: first input plane to first output plane P + 2 cycles (`drain_start` = `ls` + P + 2); to the last
output plane 2P + 1 cycles; initiation interval P + 2.

### 5.4 Status signals

| signal | semantics |
|---|---|
| `MSB_SA_Ready` | 1 from reset. High during a burst (planes 0..P-1 arrive while it is high). Low in `ls` + P and `ls` + P + 1 (the cycles of `msb_fire` and `acam_fire`), high again from `ls` + P + 2. |
| `reg_full` | high exactly in `drain_start` .. `drain_end` (P cycles); the drain's word valid |
| `dpe_done` | one-cycle pulse at `drain_end` + 1 |
| `shift_add_done` | one-cycle pulse at `msb_fire` + 1 (the cycle of `acam_fire`) |
| `shift_add_bypass_ctrl` | 0 |

### 5.5 Error flag

`err` is a simulation-only sticky flag (cleared by `reset` only), not a port. It is set by:

1. a burst's first strobe (`ld_cnt` = 0) while `MSB_SA_Ready` is low;
2. `w_buf_en` low in a cycle after plane 0 and before plane P-1 of a burst (a gap);
3. `acam_fire` while `draining` (the output register would bind).

A ninth strobe (at P = 8) immediately after a burst is a new burst's first strobe and is caught by 1. After `err` the
numeric results are not defined. `tb_dpe.cpp` fails a case when `dut.err` is set.

## 6 Physical and FPGA integration

All numbers are in `sim/nl_dpe.json` (`compute_tile`), with sources; the rules are in `sim/nldpe.py` (`nldpe.*`
below).

**Area** (`nldpe.area_um2`, `logic_area_um2`) = units x area per unit, by component (`nldpe.units`):

| component | units | per unit (`nl_dpe.json` `components`) |
|---|---|---|
| crossbar | R·C cells | `area_um2_per_cell` |
| input buffer | R bits (one plane) | `area_um2_per_bit` |
| output buffer | C·P bits | `area_um2_per_bit` |
| ACAM | C columns | `area_um2_per_col` |

There is no DAC. The block that a tile holds is the logic plus COFFE's local input crossbar for R + 7 inputs
(`nldpe.local_crossbar_um2`, defined for R = 64, 128, 256, 512 only), converted at `tile.um2_per_mwta`
(`nldpe.block_area_mwta`).

**Tile** (`nldpe.tile_fit`, `tile_shape`; one grid cell = `tile.mwta_per_cell` MWTA):

```text
height H = ceil( max(R + 7, C + 5) / pins_per_tile_row )
width  W = ceil( block_area_mwta / (H * mwta_per_cell) )
```

`vtr/gen_arch.py` writes `height`, `width` and `area` = `round(block_area_mwta)` into the `wc` tile and the pin counts
into the `wc` pb_type; `--check` verifies the XML against this rule. Worked example, 128x64 (P = 8): pins 135 in /
69 out, H = ceil(135/60) = 3; logic = crossbar 1441.75 + input buffer 22.14 + output buffer 88.55 + ACAM 10382.48
= 11934.9 um^2 plus 679.79 um^2 local crossbar = 372 511 MWTA (the `area` attribute), W = ceil(372511 / (3 x
66117)) = 2: a 2 x 3 tile (`vtr/arch/nl_dpe_128x64_auto.xml`).

**Energy per pass** (`nldpe.pass_energy_pj`, `port_energy_pj`; `rows_used` = `ROWS_USED`):

| term | rule |
|---|---|
| crossbar | P x `energy_pj_per_cell` x R·C (the whole array fires once per input plane) |
| input buffer | `accesses_per_byte` x `ROWS_USED` x `energy_pj_per_byte` (rows in use only) |
| output buffer | `accesses_per_byte` x C x `energy_pj_per_byte` |
| ACAM | C x `energy_pj_per_col` (every column, once) |
| port | (`ROWS_USED` x P + C x P) bits x `port.energy_pj_per_bit` |

The extent changes only the input-buffer and port-in terms. At 128x64, P = 8, full extent: crossbar 1.31, input buffer
1.90, output buffer 0.63, ACAM 10.94, port 1.90 pJ (total 16.68 pJ).

## 7 Verification

- **RTL against the golden:** `make -C dpe/tb test` (Verilator, `dpe/tb/Makefile`; builds and logs under `work/dpe_tb`;
  knobs `RANDOM_PASSES`, `SEED`, `VERILATOR`; exits nonzero on any failure). The testbench `dpe/tb/tb_dpe.cpp` holds the
  golden model, `dpe/tb/golden.h`: the exact MAC, `trunc8`, the four ACAM forms and the extent (§4), and the event
  timing of §5.3 plus `busy` = `MSB_SA_Ready` fall = `load_start` + P, `ready` = rise, `shift_add_done`, `dpe_done`.
  It drives a producer honoring `MSB_SA_Ready`, preloads `weights` and `mode_q` through the hierarchy, and compares
  every event (`load_start`, `compute_start`, `load_end`, `msb_fire`, `acam_done`, `drain_start`, `drain_end`, `busy`,
  `ready`, `shift_add_done`, `dpe_done`) in the cycle it happens, every drained plane, the `err` flag (clear) and a
  watchdog. The gate has four parts:
  - 12 cases: 64x64 and 16x40 at P = 8 (the latter at `ROWS_USED` 11, `COLS_USED` 25) and 64x64 at P = 4
    (`ROWS_USED` 50), each in all four modes, six passes (three back to back, a late one, one that waits, one long
    after), rows beyond `ROWS_USED` nonzero, int8 extremes and an all-zero pass; each case runs under two seeds of
    random initial register values (the Verilator model is 2-state);
  - 12 seeded random runs (the same sizes and modes, random offers around the back-to-back boundary, `RANDOM_PASSES`
    passes each);
  - 5 planted faults (`dpe/tb/mutants.txt`, applied to a copy of the RTL: LOG form, `ROWS_USED` mask, `COLS_USED`
    mask, `MSB_SA_Ready` fall one plane early, rise at `dpe_done`), each of which must fail its case;
  - `verilator -Wall` lint on the three sizes, with the waivers of `dpe/tb/lint.vlt`.
  A line-coverage report of `nldpe.v` per size follows (not a gate). Not exercised: the extent guard's rejection, the
  weight strobe (simulation twin only), and `err` for a gap inside a burst; the producer never violates the protocol.
- **Simulator's model self-test:** `/usr/bin/python3 sim/nldpe.py`: the same value and timing checks, the identity
  conversions, the nine DSE tile shapes, hand-computed energies, pins and the refusals.
- **Simulators on the model:** `sim/core.py` (`Core`, `CorePass`; tests `sim/tests/testCore.py`) and
  `sim/legacy/framework/crossbar.py` (`Crossbar`, `CrossbarGroup`; tests `sim/legacy/tests/testCrossbar.py`,
  `testTrace.py`) take the values, timing, cost and tile from `sim/nldpe.py`; `rtl/oracle/` builds the module oracles
  on its value functions (`identity_pass`, `convert_stream`, `convert_packed`). `sim/nldpe.py` is the simulators' own
  model: it is not the golden, and only the golden is checked against the RTL.
- **Modules and VTR:** `rtl/tools/rtl_gate2.py` runs the modules' 64x64 corpora on the crossbar; `rtl/tools/check_twins.py`
  checks that the VTR twins' `dpe` ports equal `nldpe.v`'s; `vtr/smoke.py` runs the head through VTR with the
  generated architectures.

## 8 References

| file | role |
|---|---|
| `dpe/rtl/nldpe.v` | behavior model of `dpe`, the cycle reference |
| `dpe/rtl/nldpe_blackbox.v` | VTR port contract |
| `dpe/tb/golden.h` | golden model: values, event timing |
| `dpe/tb/tb_dpe.cpp`, `dpe/tb/Makefile`, `dpe/tb/mutants.txt` (+ `mutate.awk`), `dpe/tb/lint.vlt` | Verilator testbench, its build and gate, the planted faults, the lint waivers |
| `sim/nldpe.py`, `sim/nl_dpe.json` | the simulators' block model: values, timing, cost, tile; every number with its source |
| `vtr/gen_arch.py`, `vtr/arch/nl_dpe_<R>x<C>_auto.xml` | the `wc` tile and the `dpe` model in each architecture |
| `sim/core.py`, `sim/legacy/framework/crossbar.py` | simulators that run on `sim/nldpe.py` |
| `rtl/oracle/` | numpy oracles of the modules built on the block |
| `rtl/spec/dimm.md` | the DIMM module using the stacked identity |
