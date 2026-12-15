"""area.py — area and Fmax pricing (sim/legacy/simulator.md §4.7, local/dse/stage1/docs/experiment.md §5).

Crossbars are exact: count x the crossbar tile's footprint. The footprint is the block model's row-parallel tile
(dpe/utils/nldpe.py `tile_shape`), or rule="legacy", the tile of v2's arch XMLs (a frozen table, legacy_tile.json),
which the v2 regression tests keep. CLB and memory come from VTR per row; the memory blocks are also predicted from
each module's memory list (the arch XML's memory modes). One grid cell = 66,117 MWTA (dpe/utils/nl_dpe.json); a
memory tile is 1 x 2 cells. Latency in ns = cycles x 1000 / Fmax.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from dpe.utils import nldpe
from sim.legacy.framework.cycleMath import ceilDiv

ROOT = Path(__file__).resolve().parents[3]
ARCH_DIR = ROOT / "vtr" / "arch"      # the row-parallel XMLs (vtr/gen_arch.py)
LEGACY_TILE = json.loads((Path(__file__).resolve().parent / "legacy_tile.json").read_text(encoding="utf-8"))
MEM_TILE_CELLS = 2
_DP_RE = re.compile(r'<mode name="mem_(\d+)x(\d+)_dp">')


def footprint(R: int, C: int, rule: str = "row_parallel") -> tuple:
    """(width, height) of an R x C crossbar's tile in grid cells: the block's row-parallel tile, or rule="legacy", the
    tile of v2's arch XMLs."""
    if rule == "legacy":
        key = f"{R}x{C}"
        if key not in LEGACY_TILE["footprint"]:
            raise ValueError(f"no legacy tile for {key}")
        w, h = LEGACY_TILE["footprint"][key]
        return w, h
    if rule != "row_parallel":
        raise ValueError(f"unknown tile rule {rule!r} (row_parallel, legacy)")
    return nldpe.tile_shape(R, C)


def areaWcMwta(nCrossbars: int, R: int, C: int, rule: str = "row_parallel") -> int:
    w, h = footprint(R, C, rule)
    return nCrossbars * w * h * nldpe.TILE["mwta_per_cell"]


def memModes(R: int, C: int) -> tuple:
    """(words, bits) of the memory block's dual-port modes in the arch XML; a 1W1R memory maps onto one of them."""
    path = ARCH_DIR / f"nl_dpe_{R}x{C}_auto.xml"
    modes = tuple((int(a), int(b)) for a, b in _DP_RE.findall(path.read_text(encoding="utf-8")))
    if not modes:
        raise ValueError(f"no dual-port memory mode in {path}")
    return modes


def memBlocks(words: int, bits: int, modes: tuple) -> int:
    """Blocks of one memory in its cheapest dual-port mode, whole blocks deep and wide."""
    return min(ceilDiv(words, depth) * ceilDiv(bits, width) for depth, width in modes)


def predictedMemBlocks(resources, R: int, C: int) -> int:
    """The memory blocks VTR places for these Resources (an iterable): each memory in its cheapest dual-port mode, and
    a group of copies with the same addresses and write enables (Resources.memShared) packed by its summed width.
    Checked against VPR's packed netlist at the head smoke point (BERT-Tiny 128x128: 70 memories, 376 blocks; the
    pre-bit-plane RTL, 2026-10-15). The bit-plane model predicts 593 blocks there (2026-10-22), not yet checked by VPR."""
    modes, n = memModes(R, C), 0
    for r in resources:
        for (words, bits), k in r.memories.items():
            copies = r.memShared.get((words, bits), 1)
            if k % copies:
                raise ValueError(f"{k} memories of {words} x {bits} do not split into groups of {copies}")
            n += (k // copies) * memBlocks(words, bits * copies, modes)
    return n


def vtrTable(path: Path) -> dict:
    """{(config, family, M, K, N): averaged VTR metrics} from a vtr_results.csv (ok = 1, averaged lines only)."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("ok") != "1" or "seed" in r:
                continue
            out[(r["config"], r["family"], int(r["M"]), int(r["K"]), int(r["N"]))] = dict(
                fmax_mhz=float(r["fmax_mhz"]), clb=int(r["clb"]), memory=int(r["memory"]), wc=int(r["wc"]),
                seeds=len([x for x in r["seeds"].split(";") if x]), top=r["top"], run_dir=r["run_dir"],
                **{k: int(r[k]) for k in ("N_E", "N_EP", "N_OC", "P_PROJ") if r.get(k)})   # the row's mapping
    return out


def withVtr(cycles: int, R: int, C: int, m: dict, rule: str = "row_parallel") -> dict:
    """Area and latency of a row from its VTR metrics: area = CLB + wc tiles + memory tiles; latency = cycles / Fmax."""
    w, h = footprint(R, C, rule)
    cell = nldpe.TILE["mwta_per_cell"]
    return dict(fmax_mhz=round(m["fmax_mhz"], 3), clb_count=m["clb"], mem_blocks=m["memory"], wc_vtr=m["wc"],
                area_mem_mwta=m["memory"] * MEM_TILE_CELLS * cell,
                area_total_mwta=(m["clb"] + m["wc"] * w * h + MEM_TILE_CELLS * m["memory"]) * cell,
                latency_ns=round(cycles * 1000.0 / m["fmax_mhz"], 3))
