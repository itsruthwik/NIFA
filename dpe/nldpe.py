#!/usr/bin/env python3
"""nldpe.py: a timing and cost model of the NL-DPE block `dpe` (dpe/spec/xbar.md), at P = 8.

The block is an R x C crossbar of int8 weights with an ACAM output stage. A pass takes an int8 input vector (R
elements) as 8 bit planes, one per cycle, and drains one int8 value per column (the ACAM form of the column's dot
product, in one of MODES) as 8 bit planes. This file does not compute those values; it models what a pass costs:

  timing  the cycle of every event of a pass, and the next cycle a burst may start (spec §5)
  cost    area by component, and the energy of one pass with its port traffic
  tile    the block's VTR tile: its pins, its area in MWTA, its width and height in grid cells

The numbers are in nldpe.json beside this file, with their sources. Standard library only.

Run: python3 dpe/nldpe.py --rows 256 --cols 128 [--rows-used N] [--cols-used N] [--mode EXP] [--passes N]
"""

import argparse
import json
import math
from pathlib import Path

DATA = json.loads(Path(__file__).with_name("nldpe.json").read_text(encoding="utf-8"))
TILE = DATA["tile"]

P = 8                                                   # bits per element: planes per burst and per drain
MODES = ("REGULAR", "ACTIVATION", "EXP", "LOG")         # the ACAM forms, index = nl_dpe_control; same cost in each


def extent(R, C, rows_used=None, cols_used=None):
    """(rows_used, cols_used), the full array if None; outside 1..R or 1..C is the RTL's elaboration error."""
    rows_used = R if rows_used is None else rows_used
    cols_used = C if cols_used is None else cols_used
    if not (1 <= rows_used <= R and 1 <= cols_used <= C):
        raise ValueError(f"pass extent rows={rows_used}, cols={cols_used} outside 1..{R} / 1..{C}")
    return rows_used, cols_used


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
def pins(R, C):
    """(in, out) pins besides clock and reset: R data + the control pins, C data + the status pins."""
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
# Command line
# ---------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Timing, energy, area and VTR tile of an R x C NL-DPE block.")
    ap.add_argument("--rows", type=int, required=True, help="R, crossbar rows")
    ap.add_argument("--cols", type=int, required=True, help="C, crossbar columns")
    ap.add_argument("--rows-used", type=int, help="rows in use per pass (default R)")
    ap.add_argument("--cols-used", type=int, help="columns in use per pass (default C)")
    ap.add_argument("--mode", choices=MODES, default="REGULAR", metavar="MODE",
                    help=f"ACAM operation, one of {', '.join(MODES)} (default REGULAR; the same cost in every mode)")
    ap.add_argument("--passes", type=int, default=1, help="passes run back to back (default 1)")
    a = ap.parse_args()
    R, C = a.rows, a.cols
    try:
        rows_used, cols_used = extent(R, C, a.rows_used, a.cols_used)
    except ValueError as e:
        ap.error(str(e))
    if a.passes < 1:
        ap.error("--passes must be >= 1")

    ready = 0
    for _ in range(a.passes):
        last, ready = pass_events(0, ready)
    cycles = pass_cycles()
    energy = pass_energy_pj(R, C, rows_used)
    area = area_um2(R, C)

    print(f"NL-DPE {R} x {C}, P = {P}, mode {a.mode}, rows used {rows_used}, cols used {cols_used}, "
          f"{a.passes} pass(es)")
    print("\nTiming (cycles)")
    print(f"  one pass alone       {cycles['per_pass']}")
    print(f"  interval             {cycles['interval']}")
    print(f"  {a.passes} pass(es) total     {last['dpe_done']}  (first input plane to the last dpe_done)")
    print("\nEnergy per pass (pJ)")
    for k, v in energy.items():
        print(f"  {k:<14} {v:10.4f}")
    print(f"  {a.passes} pass(es) total {energy['total'] * a.passes:10.4f}")
    print("\nArea (um^2)")
    for k, v in area.items():
        print(f"  {k:<14} {v:10.1f}")
    print(f"  {'total':<14} {sum(area.values()):10.1f}")
    print("\nVTR tile")
    print(f"  pins in / out  {pins(R, C)[0]} / {pins(R, C)[1]}")
    try:
        w, h = tile_shape(R, C)
        print(f"  block area     {block_area_mwta(R, C):.0f} MWTA")
        print(f"  tile           {w} x {h} grid cells, {tile_area_mwta(R, C)} MWTA")
    except ValueError as e:
        print(f"  not available: {e}")


if __name__ == "__main__":
    main()
