#!/usr/bin/env python3
"""testArea.py — the crossbar tile: the block model's (dpe/utils/nldpe.py) and area.py's rules on it
(local/dse/stage1/docs/experiment.md §5.1, user 2026-10-22).

  shape      nldpe.tile_fit at its edges: pins exactly on a multiple of 60 (H = k, not k + 1) and one over (k + 1);
             an area of exactly k columns (W = k) and one MWTA over (k + 1); the larger pin side sets H (the outputs when
             C > R); a 1-pin, 1-MWTA block is 1 x 1; no pins, no area, a negative, NaN or infinite area is refused
  logic      nldpe.logic_area_um2 on the 9 arrays equals the rule of 2026-10-27 written out from nl_dpe/area_power.py's
             constants (the cells, the ACAM and its XOR, R + 8C buffer bits at 0.0003542 mm^2 per 256 entries of 8
             bits, no DAC; 1e-9 relative), and COFFE's logic_um2 (coffe_flow_22nm/sweep_summary_full.csv, quoted below,
             area_power.py's formula until 2026-10-27) less its two max(R, C) buffers and 4C DACs plus the new
             buffers (to its 0.1 um^2); one more column adds a cell column, an ACAM column and 8 buffer bits, one more
             row a cell row and 1 buffer bit
  xbar       nldpe.local_crossbar_um2 equals the CSV's total_um2 for R = 64, 128, 256, 512; any other R is refused
  pins       the tile's 7 control and 5 status pins are the dpe block's ports besides data, clock and reset (the arch
             XML's nl_dpe pb_type and its wc tile: I = R data pins and IC = 7 control pins in, O = C + 5 out)
  footprint  the 9 row-parallel tiles worked out by hand, and again from the quoted CSV with integer pin arithmetic;
             C > R (the outputs set H); the 12 legacy tiles (v2's arch XMLs); an unknown rule or array is refused;
             areaWcMwta and withVtr price count x W x H x 66,117 MWTA under both rules
Run: python3 sim/legacy/tests/testArea.py
"""
from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root: imports are package paths
from dpe.utils import nldpe  # noqa: E402
from sim.legacy.platform import area  # noqa: E402

CELL = 66117                                  # MWTA per grid cell (the CLB tile, 2239 um^2, routing included)
UM2_PER_MWTA = 0.033864
# coffe_flow_22nm/sweep_summary_full.csv (commit 0a750e4): R, C, logic_um2 (rounded to 0.1), total_um2 (the local
# input crossbar for R + 7 inputs)
COFFE = ((64, 64, 11300.0, 221.171477274), (128, 64, 12198.0, 679.785877064), (128, 128, 24041.8, 679.785877064),
         (256, 64, 13993.9, 2080.0886326), (256, 128, 27279.5, 2080.0886326), (256, 256, 53850.5, 2080.0886326),
         (512, 64, 17585.8, 7269.61884854), (512, 128, 33754.8, 7269.61884854), (512, 256, 66092.9, 7269.61884854))
# (W, H) by hand: H = ceil(max(R + 7, C + 5) / 60); W = ceil((logic + crossbar) / (H x 2239 um^2)), the logic of
# 2026-10-27 (until then 512x128 was 41,025 / 20,151 = 2.04 -> 3)
#   64x64    71 pins -> 2;  11,424 / 4,478  = 2.55 -> 3      256x256  263 -> 5;  55,543 / 11,195 = 4.961 -> 5
#   128x64  135 -> 3;  12,615 / 6,717  = 1.88 -> 2      512x64   519 -> 9;  23,596 / 20,151 = 1.17 -> 2
#   128x128 135 -> 3;  24,528 / 6,717  = 3.65 -> 4      512x128  519 -> 9;  39,834 / 20,151 = 1.977 -> 2
#   256x64  263 -> 5;  15,479 / 11,195 = 1.38 -> 2      512x256  519 -> 9;  72,310 / 20,151 = 3.59 -> 4
#   256x128 263 -> 5;  28,833 / 11,195 = 2.58 -> 3
ROW_PARALLEL = {(64, 64): (3, 2), (128, 64): (2, 3), (128, 128): (4, 3), (256, 64): (2, 5), (256, 128): (3, 5),
                (256, 256): (5, 5), (512, 64): (2, 9), (512, 128): (2, 9), (512, 256): (4, 9)}
# v2's arch XMLs (removed 2026-10-23; the table is legacy_tile.json), as (W, H)
LEGACY = {(128, 64): (1, 5), (128, 128): (1, 11), (128, 256): (3, 7), (256, 64): (2, 3), (256, 128): (3, 4),
          (256, 256): (4, 6), (512, 64): (2, 4), (512, 128): (3, 5), (512, 256): (5, 6), (1024, 64): (1, 11),
          (1024, 128): (3, 7), (1024, 256): (5, 8)}


def refused(f) -> bool:
    try:
        f()
    except (ValueError, OverflowError):
        return True
    return False


def testShape() -> int:
    n = 0
    for k in (1, 2, 9):                                        # pins on a multiple of 60, and one over
        assert nldpe.tile_fit(60 * k, 1, 1.0) == (1, k); n += 1
        assert nldpe.tile_fit(60 * k + 1, 1, 1.0) == (1, k + 1); n += 1
        assert nldpe.tile_fit(1, 60 * k, 1.0) == (1, k); n += 1           # the output side alone
    for h, k in ((1, 1), (1, 2), (3, 4), (9, 2)):              # an area of exactly k columns of height h, and 1 MWTA over
        pins = 60 * h
        assert nldpe.tile_fit(pins, 5, float(k * h * CELL)) == (k, h); n += 1
        assert nldpe.tile_fit(pins, 5, float(k * h * CELL + 1)) == (k + 1, h); n += 1
    assert nldpe.tile_fit(71, 133, 1.0) == (1, 3); n += 1     # C > R: the outputs set H
    assert nldpe.tile_fit(133, 71, 1.0) == (1, 3); n += 1
    assert nldpe.tile_fit(1, 1, 1.0) == (1, 1); n += 1
    for bad in ((0, 5, 1.0), (5, 0, 1.0), (-1, 5, 1.0), (5, 5, 0.0), (5, 5, -1.0), (5, 5, math.nan), (5, 5, math.inf)):
        assert refused(lambda: nldpe.tile_fit(*bad)), bad; n += 1
    return n


def areaPowerUm2(R: int, C: int) -> float:
    """nl_dpe/area_power.py's DPE logic area, written out (mm^2 there, um^2 here): the rule until 2026-10-27, and
    COFFE's logic_um2."""
    mm2 = (0.011534 * (R / 256) * (C / 256) + 0.041431 / 256 * C + 2 * 0.0003542 / 256 * max(R, C)
           + 0.0000782 * 4 * C / 1024 + 7 * C / (7 * 256) * 0.0000989)
    return mm2 * 1e6


def logicRuleUm2(R: int, C: int) -> float:
    """The logic of 2026-10-27 from area_power.py's constants: the cells, the ACAM and its XOR, R input-buffer bits and
    8C output-buffer bits at 0.0003542 mm^2 per 256 entries of 8 bits; no DAC."""
    mm2 = (0.011534 * (R / 256) * (C / 256) + 0.041431 / 256 * C + 7 * C / (7 * 256) * 0.0000989
           + 0.0003542 / 256 * (R + 8 * C) / 8)
    return mm2 * 1e6


def testLogic() -> int:
    n = 0
    entry = 354.2 / 256                                         # um^2 per 8-bit buffer entry
    for R, C, logic, _ in COFFE:
        got = nldpe.logic_area_um2(R, C)
        assert abs(got / logicRuleUm2(R, C) - 1) < 1e-9, (R, C, got, logicRuleUm2(R, C)); n += 1
        # COFFE's logic_um2 holds the old rule: less its buffers and DACs, plus the new buffers, it is the new logic
        moved = logic - 2 * max(R, C) * entry - 4 * C * 78.2 / 1024 + (R + 8 * C) * entry / 8
        assert abs(got - moved) <= 0.05 + 1e-6, (R, C, got, moved); n += 1
        assert got < areaPowerUm2(R, C), (R, C)                  # the new buffers are smaller on every DSE array
        n += 1
    # one more column: a cell column, an ACAM column with its XOR, 8 output-buffer bits (no DAC column, and the
    # buffers no longer follow the larger side); one more row: a cell row and 1 input-buffer bit
    cellCol, cellRow = 11534 * 64 / 256 / 256, 11534 * 64 / 256 / 256
    step = nldpe.logic_area_um2(64, 65) - nldpe.logic_area_um2(64, 64)
    assert abs(step - (cellCol + (41431 + 98.9) / 256 + 8 * entry / 8)) < 1e-9, step; n += 1
    step = nldpe.logic_area_um2(65, 64) - nldpe.logic_area_um2(64, 64)
    assert abs(step - (cellRow + entry / 8)) < 1e-9, step; n += 1
    return n


def testCrossbar() -> int:
    n = 0
    for R, _, _, xbar in COFFE:
        assert nldpe.local_crossbar_um2(R) == xbar, (R, nldpe.local_crossbar_um2(R), xbar); n += 1
    for R in (0, 32, 65, 1024):
        assert refused(lambda: nldpe.local_crossbar_um2(R)), R; n += 1
    return n


def testPins() -> int:
    root = ET.parse(ROOT / "vtr" / "arch" / "nl_dpe_128x64_auto.xml").getroot()
    dpe = next(pb for pb in root.iter("pb_type") if pb.get("name") == "nl_dpe")
    ins = {x.get("name"): int(x.get("num_pins")) for x in dpe.findall("input")}
    outs = {x.get("name"): int(x.get("num_pins")) for x in dpe.findall("output")}
    control = sum(v for k, v in ins.items() if k not in ("data_in", "reset"))
    status = sum(v for k, v in outs.items() if k != "data_out")
    assert (control, status) == (nldpe.TILE["control_pins"], nldpe.TILE["status_pins"]) == (7, 5), (control, status)
    tile = next(x for x in root.iter("tile") if x.get("name") == "wc")
    sub = tile.find("sub_tile")
    pins = {x.get("name"): int(x.get("num_pins")) for x in sub if x.tag in ("input", "output")}
    assert (pins["I"], pins["IC"], pins["O"]) == (ins["data_in"], control, outs["data_out"] + status) == (128, 7, 69), pins
    tile_wh = (int(tile.get("width")), int(tile.get("height")))
    assert tile_wh == area.footprint(ins["data_in"], outs["data_out"]), tile_wh    # the XML's tile is the rule's
    return 3


def testFootprint() -> int:
    n = 0
    for (R, C, _, xbar) in COFFE:
        assert area.footprint(R, C) == ROW_PARALLEL[(R, C)], (R, C, area.footprint(R, C)); n += 1
        h = -(-max(R + 7, C + 5) // 60)                         # the same rule written out, pins in integers
        logic = logicRuleUm2(R, C)
        w = math.ceil((logic + xbar) / UM2_PER_MWTA / (h * CELL))
        assert (w, h) == ROW_PARALLEL[(R, C)], (R, C, w, h); n += 1
        used = (logic + xbar) / UM2_PER_MWTA / (w * h * CELL)
        assert used <= 1 and (w == 1 or (logic + xbar) / UM2_PER_MWTA > (w - 1) * h * CELL), (R, C, used); n += 1
    # C > R: 261 output pins set H = 5; 44,779 um^2 of logic + 221 of crossbar = 4.02 columns of 11,195 -> W = 5
    assert area.footprint(64, 256) == (5, 5); n += 1
    for (R, C), wh in LEGACY.items():
        assert area.footprint(R, C, rule="legacy") == wh, (R, C); n += 1
    for bad in (lambda: area.footprint(64, 64, rule="legacy"), lambda: area.footprint(128, 64, rule="xml"),
                lambda: area.footprint(1024, 64), lambda: area.footprint(96, 64)):
        assert refused(bad); n += 1
    m = dict(fmax_mhz=100.0, clb=1000, memory=10, wc=7)
    for rule, table in (("row_parallel", ROW_PARALLEL), ("legacy", LEGACY)):
        w, h = table[(256, 128)]
        assert area.areaWcMwta(7, 256, 128, rule) == 7 * w * h * CELL; n += 1
        assert area.areaWcMwta(0, 256, 128, rule) == 0; n += 1
        got = area.withVtr(5000, 256, 128, m, rule)
        assert got["area_total_mwta"] == (1000 + 7 * w * h + 2 * 10) * CELL and got["latency_ns"] == 50000.0; n += 1
    return n


def main() -> int:
    print(f"  shape     PASS  {testShape()} checks (pins and area on their boundaries, C > R, refused inputs)")
    print(f"  logic     PASS  {testLogic()} checks (the 2026-10-27 rule written out and COFFE's logic moved to it on "
          "the 9 arrays; a column and a row step)")
    print(f"  xbar      PASS  {testCrossbar()} checks (COFFE's local crossbar per R, other R refused)")
    print(f"  pins      PASS  {testPins()} checks (7 control + 5 status pins = the dpe block's other ports)")
    print(f"  footprint PASS  {testFootprint()} checks (9 row-parallel tiles by hand and from the CSV, 12 legacy, pricing)")
    print("testArea: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
