#!/usr/bin/env python3
"""nldpe.py: a model of the NL-DPE block `dpe` (dpe/spec/xbar.md), at P = 8.

The block is an R x C crossbar of int8 weights with an ACAM output stage. A pass takes an int8 input vector x (R
elements) as 8 bit planes, one per cycle, and drains one int8 value per column as 8 bit planes. This file models:

  values  the exact dot product of x with each column, then the ACAM form of the mode, kept as the low byte (spec §4)
  timing  the cycle of every event of a pass, and the next cycle a burst may start (spec §5)
  cost    area by component, and the energy of one pass with its port traffic
  tile    the block's VTR tile: its pins, its area in MWTA, its width and height in grid cells

The numbers are in nldpe.json beside this file, with their sources. Needs numpy.

Self-test: python3 dpe/old.nldpe.py
"""

import json
import math
from pathlib import Path

import numpy as np

DATA = json.loads(Path(__file__).with_name("nldpe.json").read_text(encoding="utf-8"))

P = 8                                                   # bits per element: planes per burst and per drain
MODES = ("REGULAR", "ACTIVATION", "EXP", "LOG")         # index = nl_dpe_control
MAX_ROWS = 2 ** 17 - 1                                  # |y| <= R * 2^14 fits int32 exactly up to here


# ---------------------------------------------------------------------------------------------------------------------
# Values (spec §4)
# ---------------------------------------------------------------------------------------------------------------------

def trunc8(z):
    """Clamp to int32, then keep the low byte as int8: a two's-complement wrap, not a saturation."""
    z = np.clip(np.asarray(z, dtype=np.int64), -2 ** 31, 2 ** 31 - 1)
    return (z & 0xFF).astype(np.uint8).view(np.int8)


def acam(y, mode):
    """The ACAM's output byte for the dot products y in one of MODES."""
    y = np.asarray(y, dtype=np.int64)
    forms = {"REGULAR": lambda: y, "ACTIVATION": lambda: np.maximum(y, 0),
             "EXP": lambda: 1 + y + y * y // 2,          # y * y >= 0, so // 2 is floor(y^2 / 2)
             "LOG": lambda: y - 1}
    if mode not in forms:
        raise ValueError(f"unknown ACAM mode {mode!r}, expected one of {MODES}")
    return trunc8(forms[mode]())


def extent(R, C, rows_used=None, cols_used=None):
    """(rows_used, cols_used), the full array if None; outside 1..R or 1..C is the RTL's elaboration error."""
    rows_used = R if rows_used is None else rows_used
    cols_used = C if cols_used is None else cols_used
    if not (1 <= rows_used <= R and 1 <= cols_used <= C):
        raise ValueError(f"pass extent rows={rows_used}, cols={cols_used} outside 1..{R} / 1..{C}")
    return rows_used, cols_used


def pass_values(W, x, mode, rows_used=None, cols_used=None):
    """One pass: weights W int8 [R, C], input x int8 [R]. Returns y, the exact dot products (int64 [C]), and the
    output bytes (int8 [C]). Rows past rows_used read as 0; columns past cols_used output 0."""
    W, x = np.asarray(W, dtype=np.int64), np.asarray(x, dtype=np.int64)
    if W.ndim != 2 or x.shape != (W.shape[0],):
        raise ValueError(f"W must be [R, C] and x [R], got {W.shape} and {x.shape}")
    R, C = W.shape
    rows_used, cols_used = extent(R, C, rows_used, cols_used)
    if R > MAX_ROWS:
        raise ValueError(f"R = {R}: the 32-bit accumulator is exact only up to {MAX_ROWS} rows")
    for name, a in (("W", W), ("x", x)):
        if a.min(initial=0) < -128 or a.max(initial=0) > 127:
            raise ValueError(f"{name} must be int8")
    y = x[:rows_used] @ W[:rows_used]
    out = acam(y, mode)
    out[cols_used:] = 0
    return y, out


# ---------------------------------------------------------------------------------------------------------------------
# Timing (spec §5), in cycles
# ---------------------------------------------------------------------------------------------------------------------

FIRE_LAT = 1    # a plane is accumulated the cycle after it arrives
ACAM_LAT = 1    # the ACAM fires the cycle after the MSB plane is accumulated
DRAIN_LAT = 1   # the first output plane leaves the cycle after the ACAM
RDY_LAT = 1     # MSB_SA_Ready rises the cycle after the ACAM: the next burst may start


def pass_events(t_ready, ready_at=0):
    """A pass offered at cycle t_ready to a block whose next burst may start at ready_at (0 before its first pass).
    Returns (events, next ready_at). The output register never limits a pass: the next ACAM is P + 2 cycles later, after
    the previous drain has ended (spec §5.3)."""
    load_start = max(t_ready, ready_at)
    msb_fire = load_start + (P - 1) + FIRE_LAT
    acam_cycle = msb_fire + ACAM_LAT
    drain_start = acam_cycle + DRAIN_LAT
    events = dict(load_start=load_start, load_end=load_start + P - 1, msb_fire=msb_fire, acam=acam_cycle,
                  drain_start=drain_start, drain_end=drain_start + P - 1, dpe_done=drain_start + P)
    return events, acam_cycle + RDY_LAT


def pass_cycles():
    """One pass: its input and output planes, a pass alone (load_start to dpe_done), the interval back to back."""
    e, ready = pass_events(0)
    return dict(load=P, drain=P, per_pass=e["dpe_done"], interval=ready)


# ---------------------------------------------------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------------------------------------------------

def units(R, C):
    """Each component's count: R x C cells, R input-buffer bits (one plane), C x P output-buffer bits, C ACAM
    columns."""
    return dict(crossbar=R * C, input_buffer=R, output_buffer=C * P, acam=C)


def area_um2(R, C):
    """Each component's area in um^2."""
    per_unit = dict(crossbar=DATA["crossbar"]["area_um2_per_cell"],
                    input_buffer=DATA["input_buffer"]["area_um2_per_bit"],
                    output_buffer=DATA["output_buffer"]["area_um2_per_bit"],
                    acam=DATA["acam"]["area_um2_per_col"])
    return {k: n * per_unit[k] for k, n in units(R, C).items()}


def pass_energy_pj(R, C, rows_used=None):
    """One pass's energy in pJ by component, the port traffic and the total. The whole array fires: the cells on each of
    the P planes, the ACAM and the output buffer on every column. The input buffer and the input port carry only the
    rows in use; the output port carries every column."""
    rows_used, _ = extent(R, C, rows_used)
    energy = dict(
        crossbar=P * R * C * DATA["crossbar"]["energy_pj_per_cell"],
        input_buffer=DATA["input_buffer"]["accesses_per_byte"] * rows_used * DATA["input_buffer"]["energy_pj_per_byte"],
        output_buffer=DATA["output_buffer"]["accesses_per_byte"] * C * DATA["output_buffer"]["energy_pj_per_byte"],
        acam=C * DATA["acam"]["energy_pj_per_col"],
        port=(rows_used + C) * P * DATA["port"]["energy_pj_per_bit"])
    energy["total"] = sum(energy.values())
    return energy


# ---------------------------------------------------------------------------------------------------------------------
# VTR tile (spec §3.2)
# ---------------------------------------------------------------------------------------------------------------------

TILE = DATA["tile"]


def pins(R, C):
    """(in, out) pins besides clock and reset: R data + the control pins, C data + the status pins (spec §3.2)."""
    return R + TILE["control_pins"], C + TILE["status_pins"]


def block_area_mwta(R, C):
    """The block's logic plus COFFE's local input crossbar (which depends on R only), in MWTA."""
    local = TILE["local_crossbar_um2"].get(str(R))
    if local is None:
        raise ValueError(f"no COFFE local crossbar for R = {R} (nldpe.json has R = "
                         f"{', '.join(TILE['local_crossbar_um2'])})")
    return (sum(area_um2(R, C).values()) + local) / TILE["um2_per_mwta"]


def tile_shape(R, C):
    """(width, height) of the block's tile in grid cells. A tile row carries pins_per_tile_row pins, so the height holds
    the larger pin side; the width holds the block's area in whole columns of that height."""
    h = -(-max(pins(R, C)) // TILE["pins_per_tile_row"])
    return math.ceil(block_area_mwta(R, C) / (h * TILE["mwta_per_cell"])), h


def tile_area_mwta(R, C):
    w, h = tile_shape(R, C)
    return w * h * TILE["mwta_per_cell"]


# ---------------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------------
def _raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


def _test_values():
    # the ACAM forms on hand vectors: the low byte wraps (no saturation at 8 bits), EXP clamps to int32 first
    assert trunc8(np.array([130, -130, 3, -3, 2 ** 31, -2 ** 31])).tolist() == [-126, 126, 3, -3, -1, 0]
    assert acam(np.array([130, -130, 3, -3]), "REGULAR").tolist() == [-126, 126, 3, -3]
    assert acam(np.array([-3, 0, 2, 300]), "ACTIVATION").tolist() == [0, 0, 2, 44]
    assert acam(np.array([0, 1, -1, 2048, 1 << 24]), "EXP").tolist() == [1, 2, 0, 1, -1]
    assert acam(np.array([1, 3, -1, 2, -128]), "LOG").tolist() == [0, 2, -2, 1, 127]
    assert _raises(lambda: acam(np.zeros(1), "TANH"))

    # a pass equals the bit-serial sum of the spec written out: plane b weighted 2^b, the MSB plane subtracted; rows
    # past rows_used read 0, columns past cols_used output 0
    def bit_serial(W, x):
        bits = x.astype(np.int64) & 0xFF
        s = [((bits >> b) & 1) @ W.astype(np.int64) for b in range(P)]
        return sum(s[b] << b for b in range(P - 1)) - (s[P - 1] << (P - 1))

    forms = {"REGULAR": lambda v: v, "ACTIVATION": lambda v: max(v, 0), "EXP": lambda v: 1 + v + v * v // 2,
             "LOG": lambda v: v - 1}
    rng = np.random.default_rng(1)
    for R, C in ((8, 8), (16, 5), (5, 16)):
        W = rng.integers(-128, 128, size=(R, C))
        W[0, 0], W[-1, -1] = -128, 127
        x = rng.integers(-128, 128, size=R)
        x[0] = -128
        for rows, cols in ((R, C), (1, 1), (R // 2, C - 1)):
            xr = x.copy()
            xr[rows:] = 0
            for mode, f in forms.items():
                y, out = pass_values(W, x, mode, rows, cols)
                assert y.tolist() == bit_serial(W, xr).tolist(), (R, C, rows, mode)
                want = [((max(min(f(int(v)), 2 ** 31 - 1), -2 ** 31) + 128) & 0xFF) - 128 for v in y]
                assert out.tolist() == want[:cols] + [0] * (C - cols), (R, C, rows, cols, mode)
    # EXP's int32 clamp inside a pass: 4 rows of -128 x -128 give y = 2^16 and 1 + y + y^2 / 2 > 2^31 - 1, byte 0xFF
    y, out = pass_values(np.full((4, 1), -128), np.full(4, -128), "EXP")
    assert y.tolist() == [2 ** 16] and out.tolist() == [-1]
    # refusals: the extent, int8 ranges, the input length
    for bad in ((0, None), (9, None), (None, 0), (None, 9)):
        assert _raises(lambda: extent(8, 8, *bad)), bad
    assert _raises(lambda: pass_values(np.full((2, 2), 128), np.zeros(2), "REGULAR"))
    assert _raises(lambda: pass_values(np.zeros((2, 2)), np.full(2, -129), "REGULAR"))
    assert _raises(lambda: pass_values(np.zeros((2, 2)), np.zeros(3), "REGULAR"))


def _test_timing():
    # spec §5.3: every event at its offset from load_start; a burst starts at max(offer, previous start + P + 2)
    ready, starts = 0, []
    for t in (0, 0, 0, 3 * (P + 2) + 5, 0):
        e, ready = pass_events(t, ready)
        ls = max(t, starts[-1] + P + 2) if starts else t
        assert e == dict(load_start=ls, load_end=ls + P - 1, msb_fire=ls + P, acam=ls + P + 1,
                         drain_start=ls + P + 2, drain_end=ls + 2 * P + 1, dpe_done=ls + 2 * P + 2), e
        assert ready == ls + P + 2
        starts.append(ls)
    assert starts == [0, 10, 20, 35, 45]
    assert pass_cycles() == dict(load=8, drain=8, per_pass=18, interval=10)


def _test_cost():
    # the 9 DSE tiles by hand (local/dse/stage1/docs/experiment.md §5.1)
    tiles = {(64, 64): (3, 2), (128, 64): (2, 3), (128, 128): (4, 3), (256, 64): (2, 5), (256, 128): (3, 5),
             (256, 256): (5, 5), (512, 64): (2, 9), (512, 128): (2, 9), (512, 256): (4, 9)}
    for (R, C), wh in tiles.items():
        assert tile_shape(R, C) == wh, (R, C, tile_shape(R, C))
        assert tile_area_mwta(R, C) == wh[0] * wh[1] * 66117
    # the height at a pin boundary, set by the outputs when C + 5 > R + 7: 120 pins fill 2 rows, 121 need 3
    assert tile_shape(64, 115)[1] == 2 and tile_shape(64, 116)[1] == 3
    # 512 x 128 written out: cells, ACAM columns, R + 8C buffer bits at 1.38359375 um^2 per byte, COFFE's local crossbar
    block = 512 * 128 * 0.175994873046875 + 128 * 162.226171875 + (512 + 1024) * 1.38359375 / 8 + 7269.61884854
    assert math.isclose(block_area_mwta(512, 128), block / 0.033864, rel_tol=1e-12)
    assert units(128, 64) == dict(crossbar=128 * 64, input_buffer=128, output_buffer=64 * 8, acam=64)
    assert pins(128, 64) == (135, 69)
    # two passes by hand: the totals with the port traffic, and the port alone
    for R, C, rows, port, total in ((256, 256, 256, 5.0688, 65.6398), (1024, 64, 64, 1.2672, 24.26995)):
        e = pass_energy_pj(R, C, rows)
        assert math.isclose(e["port"], port, rel_tol=1e-12), (R, C)
        assert math.isclose(e["total"], total, rel_tol=1e-12), (R, C)
        assert math.isclose(sum(v for k, v in e.items() if k != "total"), total, rel_tol=1e-12)
    # refusals: R outside COFFE's table, rows_used out of range
    for f in (lambda: tile_shape(1024, 64), lambda: tile_shape(100, 64), lambda: pass_energy_pj(8, 8, 9)):
        assert _raises(f)


if __name__ == "__main__":
    _test_values()
    _test_timing()
    _test_cost()
    print("nldpe self-test: ALL PASS")
