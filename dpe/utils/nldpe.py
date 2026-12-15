#!/usr/bin/env python3
"""nldpe.py — the NL-DPE block `dpe` as one model: its function, its timing and its cost (dpe/spec/xbar.md).

Pure functions, no simulator state; every number about the block is in nl_dpe.json beside this file. The simulators
(sim/core.py, sim/legacy/) and the VTR flow (vtr/gen_arch.py) read the block from here; dpe/tb/ checks
dpe/rtl/dpe_nldpe.v against it.

Function (spec §1): the exact MAC, trunc8 and the four ACAM forms are nldpe_ref.py's (the value oracle, which the
oracles in rtl/oracle/ also read); here they are applied at a pass's extent: rows >= rows_used read as zero, the
drained window is the first cols_used output bytes.

Timing (spec §4): one burst of P planes, LSB first; each plane fires the cycle after it arrives; the ACAM fires the
cycle after the MSB plane; P drain planes follow; the next burst may start the cycle after the ACAM. A pass alone takes
2P + 2 cycles, back-to-back passes start every P + 2, at any size and extent.

Cost (spec §6): the per-component area and energy of one R x C block, the energy of one pass, its port traffic, and
the block's VTR tile (the row-parallel rule).

Self-test: python3 dpe/utils/nldpe.py
"""
from __future__ import annotations

import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np

if __package__ in (None, ""):                       # run as a script: imports are package paths from the root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dpe.utils.nldpe_ref import (MODE_ACTIVATION, MODE_EXP, MODE_LOG, MODE_REGULAR,  # noqa: E402
                                 acam_transform, compute_y, trunc8)

DATA = json.loads(Path(__file__).with_name("nl_dpe.json").read_text(encoding="utf-8"))
P = DATA["P"]                                       # PRECISION: bits per input and output element
COMPONENTS = DATA["components"]
TILE = DATA["tile"]

# ---------------------------------------------------------------------------------------------------------------------
# Function
# ---------------------------------------------------------------------------------------------------------------------
MODES = {"REGULAR": MODE_REGULAR, "ACTIVATION": MODE_ACTIVATION, "EXP": MODE_EXP, "LOG": MODE_LOG}  # nl_dpe_control
NL_DPE_MODES = tuple(MODES)
PLATFORM_MODES = {"identity": "REGULAR", "relu": "ACTIVATION", "exp": "EXP", "log": "LOG"}  # the simulators' names
MAX_ROWS = 2 ** 17 - 1                              # |y| <= R 2^14 <= 2^31 - 1: compute_y's int32 is exact


def extent(R: int, C: int, rows_used: int | None = None, cols_used: int | None = None) -> tuple:
    """(rows_used, cols_used), the full array if None; the RTL's elaboration guard: 1 <= rows <= R, 1 <= cols <= C."""
    rows_used = R if rows_used is None else rows_used
    cols_used = C if cols_used is None else cols_used
    if not (1 <= rows_used <= R and 1 <= cols_used <= C):
        raise ValueError(f"pass extent rows={rows_used}, cols={cols_used} outside 1..{R} / 1..{C}")
    return rows_used, cols_used


def pass_values(W, x, mode: str, rows_used: int | None = None, cols_used: int | None = None) -> tuple:
    """One pass of n crossbars: W int8 [n, R, C], x int8 [n, R], an ACAM mode name. Returns y int32 [n, C], the output
    bytes uint8 [n, C] (every column), and the drained window int8 [n, cols_used]. Inputs outside int8 raise."""
    W, x = np.asarray(W), np.asarray(x)
    n, R, C = W.shape
    rows_used, cols_used = extent(R, C, rows_used, cols_used)
    if R > MAX_ROWS:
        raise ValueError(f"R = {R} rows: the int32 output is exact only up to {MAX_ROWS} rows")
    if x.shape != (n, R):
        raise ValueError(f"x must be [{n}, {R}], got {x.shape}")
    for name, a in (("weights", W), ("x", x)):
        if a.min(initial=0) < -128 or a.max(initial=0) > 127:
            raise ValueError(f"{name} must be int8")
    xs = x.astype(np.int64)
    xs[:, rows_used:] = 0                                               # P29: rows past the extent read as zero
    y = np.stack([compute_y(W[i], xs[i][None])[0] for i in range(n)]) if n else np.zeros((0, C), np.int32)
    out = acam_transform(y, MODES[mode]).view(np.uint8)
    return y, out, out[:, :cols_used].view(np.int8)


# ---------------------------------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------------------------------
FIRE_LAT = 1        # a plane fires the cycle after it arrives
ACAM_LAT = 1        # the ACAM fires the cycle after the MSB plane (no add cycle)
DRAIN_LAT = 1       # the first drain plane leaves the cycle after the ACAM
RDY_LAT = 1         # MSB_SA_Ready rises the cycle after the ACAM: the next burst may start


def pass_events(t_ready, ready_at, out_free, P: int = P, phase=None) -> tuple:
    """One pass offered at t_ready on a crossbar whose next burst may start at ready_at (0 before its first pass) and
    whose output register is free from out_free (0 before its first pass). Returns (events, ready_at, out_free): the
    pass's events (spec §4 names) and the crossbar's state after it.

    Written with + and max only, so a traced time (sim/legacy/framework/trace.py `Time`) keeps its chain. phase(name)
    is an optional context the caller opens around each phase (dpe_load, dpe_compute, dpe_drain). The latencies are
    read at call time."""
    phase = phase or (lambda name: nullcontext())
    load_start = max(t_ready, ready_at)
    with phase("dpe_load"):                                   # plane 0 arrives
        compute_start = load_start + FIRE_LAT
    with phase("dpe_compute"):                                # the P planes fire, then the ACAM
        msb_fire = compute_start + P - 1
        acam_done = max(msb_fire + ACAM_LAT, out_free)        # never binds under the burst rule (spec §4)
        next_ready = acam_done + RDY_LAT
    with phase("dpe_drain"):
        drain_start = acam_done + DRAIN_LAT
        drain_end = acam_done + P
        next_out_free = drain_end + 1
    events = dict(load_start=load_start, load_end=load_start + P - 1, compute_start=compute_start, msb_fire=msb_fire,
                  acam_done=acam_done, drain_start=drain_start, drain_end=drain_end)
    return events, next_ready, next_out_free


def pass_cycles(P: int = P) -> dict:
    """One pass in cycles: its load and drain planes, its fires, a pass alone (load_start .. drain_end), and the
    interval between back-to-back passes."""
    e, ready, _ = pass_events(0, 0, 0, P)
    return dict(load=e["load_end"] - e["load_start"] + 1, fire=e["msb_fire"] - e["compute_start"] + 1,
                drain=e["drain_end"] - e["drain_start"] + 1, per_pass=e["drain_end"] + 1, interval=ready)


# ---------------------------------------------------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------------------------------------------------
def units(R: int, C: int, P: int = P) -> dict:
    """Each component's count: R x C cells, R input-buffer bits (one plane), C x P output-buffer bits, C ACAM
    columns."""
    return dict(crossbar=R * C, input_buffer=R, output_buffer=C * P, acam=C)


def area_um2(R: int, C: int, P: int = P) -> dict:
    """Each component's area: its units x its area per unit."""
    per_unit = dict(crossbar="area_um2_per_cell", input_buffer="area_um2_per_bit", output_buffer="area_um2_per_bit",
                    acam="area_um2_per_col")
    return {k: n * COMPONENTS[k][per_unit[k]] for k, n in units(R, C, P).items()}


def logic_area_um2(R: int, C: int, P: int = P) -> float:
    return sum(area_um2(R, C, P).values())


def event_energy_pj(R: int, C: int) -> dict:
    """The energy of one event of each component: one fire of all R x C cells, one buffer byte, one ACAM fire on all
    C columns."""
    return dict(crossbar=COMPONENTS["crossbar"]["energy_pj_per_cell"] * (R * C),
                input_buffer=COMPONENTS["input_buffer"]["energy_pj_per_byte"],
                output_buffer=COMPONENTS["output_buffer"]["energy_pj_per_byte"],
                acam=COMPONENTS["acam"]["energy_pj_per_col"] * C)


def pass_energy_pj(R: int, C: int, rows_used: int | None = None, P: int = P) -> dict:
    """One pass's energy by component: the whole array fires (P fires of the cells, the ACAM on every column, the
    output buffer per column); the input buffer follows the rows in use (P29)."""
    rows_used, _ = extent(R, C, rows_used)
    events = dict(crossbar=P, input_buffer=COMPONENTS["input_buffer"]["accesses_per_byte"] * rows_used,
                  output_buffer=COMPONENTS["output_buffer"]["accesses_per_byte"] * C, acam=1)
    return {k: events[k] * pj for k, pj in event_energy_pj(R, C).items()}


def port_bits(R: int, C: int, rows_used: int | None = None, P: int = P) -> tuple:
    """(in, out) bits one pass moves through the port: P planes of the rows in use in, P planes of every column out."""
    rows_used, _ = extent(R, C, rows_used)
    return rows_used * P, C * P


def port_energy_pj(R: int, C: int, rows_used: int | None = None, P: int = P) -> float:
    return sum(port_bits(R, C, rows_used, P)) * DATA["port"]["energy_pj_per_bit"]


def pins(R: int, C: int) -> tuple:
    """(in, out) pins of the tile besides the clock and reset: R data + control in, C data + status out (spec §3)."""
    return R + TILE["control_pins"], C + TILE["status_pins"]


def local_crossbar_um2(R: int) -> float:
    """COFFE's local input crossbar for R + 7 inputs (it depends on R only)."""
    if str(R) not in TILE["local_crossbar_um2"]:
        raise ValueError(f"no COFFE local crossbar for R = {R} (nl_dpe.json has R = "
                         f"{', '.join(TILE['local_crossbar_um2'])})")
    return TILE["local_crossbar_um2"][str(R)]


def block_area_mwta(R: int, C: int, P: int = P) -> float:
    """The block a tile holds: its logic plus its local input crossbar, in MWTA (the arch XML tile's area)."""
    return (logic_area_um2(R, C, P) + local_crossbar_um2(R)) / TILE["um2_per_mwta"]


def tile_fit(pins_in: int, pins_out: int, area_mwta: float) -> tuple:
    """(width, height) in grid cells of a block with these pins and this area: a tile row carries pins_per_tile_row
    pins, so the height holds the larger pin side; the width holds the area in whole columns of that height."""
    if min(pins_in, pins_out) < 1 or not 0 < area_mwta < math.inf:
        raise ValueError(f"a tile needs pins and area (pins {pins_in} in, {pins_out} out, area {area_mwta} MWTA)")
    h = -(-max(pins_in, pins_out) // TILE["pins_per_tile_row"])
    return math.ceil(area_mwta / (h * TILE["mwta_per_cell"])), h


def tile_shape(R: int, C: int, P: int = P) -> tuple:
    """(width, height) of an R x C block's VTR tile in grid cells (the row-parallel rule)."""
    return tile_fit(*pins(R, C), block_area_mwta(R, C, P))


def tile_area_mwta(R: int, C: int, P: int = P) -> int:
    w, h = tile_shape(R, C, P)
    return w * h * TILE["mwta_per_cell"]


# ---------------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------------
def _self_test() -> None:
    rng = np.random.default_rng(1)

    # function: the pass equals the bit-serial sum written out (spec §1, plane b weighted 2^b, the MSB subtracted), at
    # every extent; the window is the first cols_used bytes; rows past the extent are ignored
    def bit_serial(W, x, P=8):
        bits = x.astype(np.int64) & 0xFF
        s = [((bits >> b) & 1) @ W.astype(np.int64) for b in range(P)]
        return sum(s[b] << b for b in range(P - 1)) - (s[P - 1] << (P - 1))

    forms = {"REGULAR": lambda y: y, "ACTIVATION": lambda y: max(y, 0), "EXP": lambda y: 1 + y + y * y // 2,
             "LOG": lambda y: y - 1}
    for R, C in ((8, 8), (16, 5), (5, 16)):
        W = rng.integers(-128, 128, size=(2, R, C))
        W[0, 0, 0], W[1, -1, -1] = -128, 127
        x = rng.integers(-128, 128, size=(2, R))
        for rows, cols in ((R, C), (1, 1), (R // 2, C - 1)):
            for mode, f in forms.items():
                y, out, window = pass_values(W, x, mode, rows, cols)
                xr = x.copy()
                xr[:, rows:] = 0
                for i in range(2):
                    assert np.array_equal(y[i], bit_serial(W[i], xr[i])), (R, C, rows, mode)
                    want = [(max(min(f(int(v)), 2 ** 31 - 1), -2 ** 31)) & 0xFF for v in y[i]]
                    assert list(out[i]) == want, (R, C, rows, mode)
                assert window.dtype == np.int8 and np.array_equal(window.view(np.uint8), out[:, :cols])
    # the int32 clamp of EXP: 4 rows of -128 x -128 give y = 2^16, 1 + y + y^2 / 2 > 2^31 - 1, so the byte is 0xFF
    y, out, _ = pass_values(np.full((1, 4, 1), -128), np.full((1, 4), -128), "EXP")
    assert y[0, 0] == 2 ** 16 and out[0, 0] == 0xFF
    for bad in ((0, None), (9, None), (None, 0), (None, 9)):
        try:
            extent(8, 8, *bad)
            raise AssertionError(f"extent {bad} accepted")
        except ValueError:
            pass
    for W, x in ((np.full((1, 2, 2), 128), np.zeros((1, 2))), (np.zeros((1, 2, 2)), np.full((1, 2), -129)),
                 (np.zeros((1, 2, 2)), np.zeros((1, 3)))):
        try:
            pass_values(W, x, "REGULAR")
            raise AssertionError("bad input accepted")
        except ValueError:
            pass

    # timing: spec §4's closed form, every event at its offset from load_start; back to back every P + 2, alone
    # 2P + 2; a gap delays the burst; the output register never binds
    for Pb in (8, 4, 2):
        ready, free, start = 0, 0, []
        for t in (0, 0, 0, 3 * (Pb + 2) + 5, 0):
            e, ready, free = pass_events(t, ready, free, Pb)
            ls = e["load_start"]
            assert ls == (max(t, 0) if not start else max(t, start[-1] + Pb + 2)), (Pb, t, ls)
            assert e == dict(load_start=ls, load_end=ls + Pb - 1, compute_start=ls + 1, msb_fire=ls + Pb,
                             acam_done=ls + Pb + 1, drain_start=ls + Pb + 2, drain_end=ls + 2 * Pb + 1), e
            assert ready == ls + Pb + 2 and free == ls + 2 * Pb + 2
            start.append(ls)
        assert pass_cycles(Pb) == dict(load=Pb, fire=Pb, drain=Pb, per_pass=2 * Pb + 2, interval=Pb + 2)
    assert pass_cycles() == dict(load=8, fire=8, drain=8, per_pass=18, interval=10)

    # cost: the 9 DSE tiles by hand (local/dse/stage1/docs/experiment.md §5.1: H from the R + 7 pins; W from the cells,
    # the ACAM, R + 8C buffer bits and COFFE's local crossbar); three passes by hand; the pins; the refusals
    tiles = {(64, 64): (3, 2), (128, 64): (2, 3), (128, 128): (4, 3), (256, 64): (2, 5), (256, 128): (3, 5),
             (256, 256): (5, 5), (512, 64): (2, 9), (512, 128): (2, 9), (512, 256): (4, 9)}
    for (R, C), wh in tiles.items():
        assert tile_shape(R, C) == wh and tile_area_mwta(R, C) == wh[0] * wh[1] * 66117, (R, C, tile_shape(R, C))
    block = 512 * 128 * 0.175994873046875 + 128 * 162.226171875 + (512 + 1024) * 1.38359375 / 8 + 7269.61884854
    assert math.isclose(block_area_mwta(512, 128), block / 0.033864, rel_tol=1e-12)
    assert 1.97 < block / 0.033864 / (9 * 66117) < 1.98                  # 512 x 128: 1.977 columns of 9 rows
    for R, C, rows, port, total in ((256, 256, 256, 5.0688, 65.6398), (1024, 64, 64, 1.2672, 24.26995)):
        e = pass_energy_pj(R, C, rows)
        assert math.isclose(port_energy_pj(R, C, rows), port, rel_tol=1e-12), (R, C)
        assert math.isclose(sum(e.values()) + port_energy_pj(R, C, rows), total, rel_tol=1e-12), (R, C)
    assert pins(128, 64) == (135, 69)
    for f in (lambda: tile_shape(1024, 64), lambda: tile_shape(100, 64), lambda: pass_energy_pj(8, 8, 9),
              lambda: tile_fit(0, 5, 1.0), lambda: tile_fit(5, 5, math.nan)):
        try:
            f()
            raise AssertionError("accepted")
        except ValueError:
            pass
    print("nldpe self-test: ALL PASS")


if __name__ == "__main__":
    _self_test()
