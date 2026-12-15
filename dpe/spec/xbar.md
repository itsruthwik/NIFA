# `dpe` — NL-DPE crossbar hard block

`dpe` is an FPGA hard block: an R x C crossbar of int8 weights with an ACAM output stage. A pass takes an input
vector x (R elements) as P bit planes, one plane per cycle, and returns one P-bit value per column as P bit planes,
one plane per cycle. The value is the ACAM form of the dot product of x with that column.

| file | what |
|---|---|
| `dpe/rtl/nldpe.v` | behavioral model (module `dpe`), for simulation |
| `dpe/rtl/nldpe_blackbox.v` | port list only (module `dpe`, `(* blackbox *)`), for VTR |
| `dpe/tb/` | Verilator testbench (§7) |

`nldpe.v` is a representative model of the block, not its design: its ports, values and cycle timing (§3–§5) are
the block's, and its internals only produce them.

## 1 Block diagram

```text
data_in[R] --> plane_q --> shift-add accumulator acc[C] --> ACAM --> obuf[C][P] --> data_out[C]
w_buf_en        (1 plane)   (32-bit, R x C weights)          (mode)    (P planes)     reg_full
control: MSB_SA_Ready, shift_add_done, dpe_done
```

- Single clock `clk`, rising edge. `reset` is synchronous and active high.
- Reset clears the control state and sets `MSB_SA_Ready`. It does not clear the weights, the accumulator or `obuf`.
- `data_out` is zero outside the drain. All other outputs are registered.

## 2 Parameters

| parameter | symbol | range | default | meaning |
|---|---|---|---|---|
| `KERNEL_WIDTH` | R | >= P | 256 | rows: bits per input plane |
| `NUM_COLS` | C | >= 1 | 256 | columns: bits per output plane |
| `PRECISION` | P | 2..8 | 8 | bits per element; planes per input burst and per drain |
| `ROWS_USED` | | 1..R | R | rows >= `ROWS_USED` read as zero |
| `COLS_USED` | | 1..C | C | columns >= `COLS_USED` output zero |

A `ROWS_USED` or `COLS_USED` out of range stops the simulation at elaboration (`ERROR dpe: pass extent ...`). `ROWS_USED` and `COLS_USED` change
values only, never timing. The black box has only `KERNEL_WIDTH` and `NUM_COLS`; in VTR, P is 8.

## 3 Interface

### 3.1 Ports

| port | dir | width | description |
|---|---|---|---|
| `clk` | in | 1 | clock |
| `reset` | in | 1 | synchronous reset, active high |
| `data_in` | in | R | input plane: in burst cycle b, bit r is bit b of x_r. Weight data on the weight strobe |
| `w_buf_en` | in | 1 | high in each of a burst's P cycles |
| `nl_dpe_control` | in | 2 | ACAM mode (§4.3), latched with the weights on the weight strobe |
| `load_input_reg` | in | 1 | weight strobe (§4.5); tie 0 in VTR designs |
| `shift_add_control` | in | 1 | reserved, unused |
| `shift_add_bypass` | in | 1 | reserved, unused |
| `load_output_reg` | in | 1 | reserved, unused |
| `MSB_SA_Ready` | out | 1 | a burst may start in this cycle |
| `data_out` | out | C | output plane: in drain cycle b, bit c is bit b of column c's output; zero otherwise |
| `reg_full` | out | 1 | high in each of the drain's P cycles |
| `shift_add_done` | out | 1 | one-cycle pulse in the ACAM cycle |
| `dpe_done` | out | 1 | one-cycle pulse the cycle after the last output plane |
| `shift_add_bypass_ctrl` | out | 1 | reserved, 0 |

### 3.2 VTR tile pins

The architecture XML (`vtr/arch/nl_dpe_<R>x<C>_auto.xml`, from `vtr/gen_arch.py`) declares the block as
`<model name="dpe">` in tile `wc`:

| tile pin | width | block ports, in order |
|---|---|---|
| `I` | R | `data_in` |
| `IC` | 7 | `nl_dpe_control[1:0]`, `shift_add_control`, `w_buf_en`, `shift_add_bypass`, `load_output_reg`, `load_input_reg` |
| `O` | C + 5 | `data_out[C-1:0]`, `MSB_SA_Ready`, `dpe_done`, `reg_full`, `shift_add_done`, `shift_add_bypass_ctrl` |
| `clk`, `reset` | 1 each | `clk`, `reset` |

The block's area, energy and tile size are modeled in `sim/nldpe.py` with the numbers in `sim/nl_dpe.json`.

## 4 Function

### 4.1 Data

Weights W[r][c] and inputs x_r are P-bit two's complement. A burst sends x LSB first: plane b holds bit b of every
x_r. The MSB plane (b = P-1) carries the sign, with weight -2^(P-1).

### 4.2 Dot product

For each column c, with s_b[c] the sum of W[r][c] over the rows r < `ROWS_USED` whose bit is set in plane b:

```text
y[c] = sum_{b < P-1} (s_b[c] << b)  -  (s_{P-1}[c] << (P-1))  =  sum_{r < ROWS_USED} x_r * W[r][c]
```

The accumulator is 32 bits per column. |y| <= R * 2^14, so y is exact for R <= 131071.

### 4.3 ACAM

In the cycle after the MSB plane, the ACAM computes the mode's form of y for every column, clamps it to
[-2^31, 2^31 - 1] and keeps the low P bits (a two's-complement wrap, not a saturation):

| `nl_dpe_control` | mode | form |
|---|---|---|
| 0 | REGULAR | y |
| 1 | ACTIVATION | max(y, 0) |
| 2 | EXP | 1 + y + floor(y^2 / 2) |
| 3 | LOG | y - 1 |

Only EXP can leave the int32 range; the RTL computes it at 64 bits before the clamp.

### 4.4 Extent

Rows >= `ROWS_USED` read as zero. Columns >= `COLS_USED` output zero. Example: a DIMM loads the identity stacked
twice (rows r and I + r map to column r, `ROWS_USED` = 2I) so that each column adds two inputs before EXP
(`rtl/spec/dimm.md` §4).

### 4.5 Loading weights and mode

While `load_input_reg` is high, each cycle writes `data_in[P-1:0]` to the next weight in row-major order (W[r][c] at
index r*C + c, wrapping after R*C weights) and latches `nl_dpe_control` as the mode. Reset sets the mode to REGULAR
and the write index to 0. Do not load weights during a pass. A testbench may instead write `weights` and `mode_q`
through the hierarchy after reset.

## 5 Timing

### 5.1 Protocol

1. A burst is P consecutive cycles with `w_buf_en` high, plane 0 first.
2. A burst may start only in a cycle with `MSB_SA_Ready` high.
3. The output is valid in the P cycles with `reg_full` high. There is no back-pressure.

### 5.2 One pass, P = 8

Cycle 0 is the cycle of plane 0 (`load_start`).

```text
cycle            0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18
w_buf_en        b0  b1  b2  b3  b4  b5  b6  b7
plane fires         b0  b1  b2  b3  b4  b5  b6  b7
ACAM                                                 A                                       (shift_add_done)
reg_full                                                d0  d1  d2  d3  d4  d5  d6  d7
dpe_done                                                                                 D
MSB_SA_Ready     1   1   1   1   1   1   1   1   0   0   1   1   1   1   1   1   1   1   1
```

### 5.3 Cycle offsets from `load_start`, any P

| event | cycle |
|---|---|
| plane b on `data_in` | b |
| `MSB_SA_Ready` low | P and P + 1 |
| ACAM, `shift_add_done` | P + 1 |
| output plane b, `reg_full` high | P + 2 + b |
| `dpe_done` | 2P + 2 |
| earliest next burst | P + 2 |

A pass alone takes 2P + 2 cycles from its first input plane to `dpe_done`. Back to back, a new pass starts every P + 2
cycles, and its drain never overlaps the previous one.

## 6 Error flag (simulation only)

`err` is an internal sticky flag, cleared only by reset. It is set when a burst starts while `MSB_SA_Ready` is low,
when `w_buf_en` drops inside a burst, or when the ACAM fires while the previous drain is still running. After `err`
the outputs are undefined.

## 7 Verification

`make -C dpe/tb test` builds `nldpe.v` with Verilator in three configurations: 64x64 at P = 8,
16x40 at P = 8 with `ROWS_USED` 11 and `COLS_USED` 25, and 64x64 at P = 4 with `ROWS_USED` 50. It runs each in all
four modes with 500 random passes (`PASSES`, `SEED`): random weights and inputs, pass 0 at the extremes, pass 1 all
zero, and random gaps between passes, many of them back to back. Registers start at random values.

`tb_dpe.cpp` starts each burst at the earliest cycle the protocol allows and builds the expected outputs of every
cycle from the offsets of §5.3 and the values of §4. It compares `MSB_SA_Ready`, `reg_full`,
`data_out`, `shift_add_done` and `dpe_done` in every cycle, and requires `err` to be clear at the end.
