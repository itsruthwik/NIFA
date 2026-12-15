#!/usr/bin/env python3
"""workload_page.py — the page "DSE workload analysis": the old and the new DSE side by side (user, 2026-11-02).

The user's layout: an overview (each DSE's crossbar sizes as R = {...}, C = {...}; the workload shapes, FC and
attention, as tables; each DPE's port), then one section per family, FC and attention, each with
  1. the DSE Pareto front, latency vs area: subplot (a) of the results page's per-family figure (plot_dse.py's row of
     three panels drawn as on the page, only panel (a)'s region saved: the same code, title, axes size, labels and
     legend), old on the left, new on the right;
  2. the breakdown, old left, new right. FC: fc_breakdown.py's area and latency split in two comparison tables, one
     variable at a time, 128x64 vs 128x128 and 256x128 vs 256x64 (user, 2026-11-02). Attention: the area split (DPE,
     CLB, BRAM) of the largest and the smallest head (space.py CASE_STUDY) at 128x64, 256x128, 512x256; then their
     query tiles, n / min(n, I), worked at each size, and their latency in cycles, fill + query tiles x cycles per
     query tile + drain (user, 2026-11-02; experiment.md §4.4; attn_phases.py). Beside each area split, the build's
     resource count: VPR's crossbar tiles (DPE), CLBs and memory blocks (BRAM) (user, 2026-11-04);
  3. attention only (user, 2026-11-02): the throughput analysis, old left, new right: each design's throughput per
     crossbar, W = I / (ceil(I/5) + 8) old and I / 10 new, worked at I = 64, 128, 256, then per doubling of I the
     throughput, cycles, area and Fmax of the largest and the smallest head from that DSE's builds at 128x64,
     256x128, 512x256 (the QK^T, softmax and PV crossbar counts are the same at every size);
and the final results, old left, new right (user, 2026-11-02; experiment.md §5): per family the ADP, the geometric
mean of area x latency over its workloads in mm^2 x us, and the configs ranked by sqrt(ADP of FC x ADP of attention),
unnormalized (its order is the results page's g).
No other figure. Data: each design's own priced tables (results/old/, results/new/; dse/stage1/data.py) and attention phases
(results/attn_phases_<design>.json, attn_phases.py, checked against the priced tables); the
scores are rank.py `la_scores`, so each side is that DSE as it was ranked (the self-test compares them with the
recorded latency_area.json of each, results/adp/ and git 5287081).
Writes results/workload/dse_workload_analysis.html and {fc,attention}_front_{old,new}.png.
Usage (needs matplotlib): python3 dse/stage1/workload_page.py [--self-test]
"""
from __future__ import annotations

import csv
import html
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dse.stage1 import data, rank  # noqa: E402
from dse.stage1 import attn_phases as ap  # noqa: E402
from dse.stage1 import fc_breakdown as fb  # noqa: E402
from dse.stage1.results_page import CSS  # noqa: E402
from dse.space import CASE_STUDY, FC_SHAPES, SHAPES  # noqa: E402

OUT = data.RESULTS / "workload"
PAGE = OUT / "dse_workload_analysis.html"
TITLE = "DSE workload analysis"
DESIGNS = ("old", "new")                                       # left, right
FAMILIES = {"fc": "FC", "attention": "attention head"}         # plot_dse.latency_area's panel names
LEGEND_LOC = {"fc": "upper right", "attention": "lower right"}  # and its legend places
PAGE_FIG_IN = (20.4, 7.0)              # plot_dse.latency_area's per-family figure (panel widths 1.08 : 1 : 1)
DPI = 160                              # plot_dse's
CASE = tuple(reversed(CASE_STUDY))     # the largest head, then the smallest (user, 2026-10-19: the case-study pair)
DOUBLING = ("128x64", "256x128", "512x256")   # I = 64 -> 128 -> 256 at R = 2C, configs of both DSEs
FC_PAIRS = (("128x64", "128x128"), ("256x128", "256x64"))   # one variable at a time: C at R = 128, 256 (user's order)
US_PER_NS = 1e-3                                             # ADP in mm^2 x us
FONTS = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:"
         "wght@500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap")
EXTRA_CSS = """
/* the pairs: old on the left, new on the right; they stack on narrow screens */
.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); gap: 20px; align-items: start; }
.side { display: grid; gap: 8px; min-width: 0; }
h3 { font-family: var(--display); font-weight: 600; font-size: 17px; margin: 0; text-wrap: balance; }
h4 { font-family: var(--display); font-weight: 600; font-size: 15px; margin: 0; color: var(--accent); }
ul.overview { margin: 0; padding-left: 20px; display: grid; gap: 14px; }
ul.overview li { padding-left: 4px; }
ul.overview .pair { margin-top: 10px; }
table.shapes { width: auto; min-width: min(100%, 320px); }
table.shapes th:nth-child(n+2), table.shapes td:nth-child(n+2) { text-align: right; }
table.bd th.group { text-align: center; }
table.bd tr.parts th { text-align: right; }
table.bd th.group, table.bd tr.parts th:nth-child(1), table.bd tr.parts th:nth-child(4),
table.bd tr.parts th:nth-child(7), table.bd td:nth-child(3), table.bd td:nth-child(6),
table.bd td:nth-child(9) { border-left: 1px solid var(--rule); }
.eq { font-family: var(--mono); font-size: 15px; font-weight: 500; }
ul.analysis { margin: 0; padding-left: 20px; display: grid; gap: 6px; }
h5 { font-family: var(--display); font-weight: 600; font-size: 14px; margin: 6px 0 0; }
table.dbl th:nth-child(n+2), table.dbl td:nth-child(n+2) { text-align: right; }
table.fin { width: auto; min-width: min(100%, 380px); }
table.fin th:nth-child(n+3), table.fin td:nth-child(n+3) { text-align: right; }
table.lat th.group { text-align: center; }
table.lat tr.parts th, table.lat thead tr:first-child th:last-child, table.lat td:nth-child(n+3) { text-align: right; }
table.lat th.group, table.lat tr.parts th:nth-child(1), table.lat td:nth-child(3),
table.lat thead tr:first-child th:last-child, table.lat td:nth-child(6) { border-left: 1px solid var(--rule); }
table.lat tr.parts th:nth-child(2) { white-space: normal; width: 9em; }
table.qt { width: auto; min-width: min(100%, 320px); }
table.qt th.group { text-align: center; }
table.qt tr.parts th, table.qt td:nth-child(n+2) { text-align: right; }
"""


def priced(table: str, design: str) -> list:
    with open(data.tablePath(table, design), newline="") as f:
        return list(csv.DictReader(f))


def points(family: str, design: str) -> list:
    """rank.py's points of a family (as fc_points / attention_points build them) from a design's priced table."""
    if family == "fc":
        return [dict(workload=data.fcWorkload(r), config=r["config"], E=float(r["e_total_pj"]),
                     D=float(r["latency_ns"]), A=int(r["area_total_mwta"]) * data.MM2_PER_MWTA)
                for r in priced("fc_priced", design)]
    if family == "attention":
        return [dict(workload=r["shape"], config=r["config"], E=float(r["e_total_pj"]), D=float(r["latency_ns"]),
                     A=float(r["area_total_mm2"])) for r in priced("attn_priced", design)]
    raise ValueError(f"no family {family!r}")


def frontRows(family: str, design: str) -> list:
    """Each config's (G_A, G_D) and its place on the Pareto front: rank.py la_scores on the design's own table."""
    return rank.la_scores(points(family, design))["configs"]


def sizes(configs) -> str:
    """The crossbar sizes as R = {...}, C = {...}: every (R, C) pair, or the pairs with C <= R."""
    rc = {tuple(int(x) for x in c.split("x")) for c in configs}
    if not rc:
        raise ValueError("no configs")
    Rs, Cs = sorted({r for r, _ in rc}), sorted({c for _, c in rc})
    text = f"R = {{{', '.join(map(str, Rs))}}}, C = {{{', '.join(map(str, Cs))}}}"
    full = {(r, c) for r in Rs for c in Cs}
    if rc == full:
        return text
    if rc == {(r, c) for r, c in full if c <= r}:
        return text + ", C ≤ R"
    raise ValueError(f"the configs {sorted(rc)} are neither every (R, C) pair nor the pairs with C <= R")


def pngSize(path: Path) -> tuple:
    head = path.read_bytes()[:24]
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"{path}: not a PNG")
    return struct.unpack(">II", head[16:24])


def drawFront(family: str, design: str, path: Path) -> None:
    """Subplot (a) of the results page's figure, for a design's data: plot_dse's row of three panels as
    plot_dse.latency_area draws it (20.4 x 7.0 in, widths 1.08 : 1 : 1, the page's own (b) and (c) panels, which set
    the row's layout), and only panel (a)'s region saved. So both designs' panels have the page's axes size, labels
    and legend placement."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from dse.stage1 import plot_dse
    la = json.loads((data.RESULTS / "adp" / "latency_area.json").read_text())      # the page's data, for (b) and (c)
    bd = json.loads((data.RESULTS / "breakdown.json").read_text())
    n = len({p["workload"] for p in points(family, design)})
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=PAGE_FIG_IN, constrained_layout=True,
                                     gridspec_kw=dict(width_ratios=[1.08, 1, 1]))
    plot_dse.la_panel(ax, frontRows(family, design), f"(a) {FAMILIES[family]}: latency vs area  ({n} workloads)")
    pn = len(la[family]["workloads"])
    pageFront = {c["config"] for c in la[family]["configs"] if c["front"]}
    how = f"shares: geometric means over the {pn} shapes"
    nb = pn * len(bd[family])
    plot_dse.split_panel(bx, {c: v["area_split"] for c, v in bd[family].items()}, pageFront,
                         f"(b) {FAMILIES[family]}: area per config, × the lowest config\n(G_A ratio, split by part; {how})",
                         plot_dse.AREA_SPLIT, "area, × the lowest config", plot_dse.x_lowest(la, family, "G_A"),
                         plot_dse.absent_of(bd[family], "area_split", nb))
    plot_dse.split_panel(cx, {c: v["energy_split"] for c, v in bd[family].items()}, pageFront,
                         f"(c) {FAMILIES[family]}: energy per config, × the lowest config\n(G_E ratio, split by part; "
                         f"{how})", plot_dse.ENERGY_SPLIT, "energy, × the lowest config",
                         plot_dse.x_lowest(la, family, "G_E"), plot_dse.absent_of(bd[family], "energy_split", nb))
    plot_dse.place_labels(fig, ax)
    hs = [Line2D([], [], color="#d62728", lw=1.4, marker="o", ms=7, label="Pareto front"),     # plot_dse's handles
          Line2D([], [], color="#7f7f7f", lw=0, marker="o", ms=6, label="dominated")]
    plot_dse.clear_legend(fig, ax, LEGEND_LOC[family], handles=hs + getattr(ax, "_extra", []), fontsize=8.5,
                          framealpha=.92)
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(path, dpi=DPI, bbox_inches=box.padded(0.08))
    plt.close(fig)


def shapesTables() -> str:
    fc = "".join(f"<tr><td>{K}×{N}</td><td>{M}</td><td>{K}</td><td>{N}</td></tr>" for M, K, N in FC_SHAPES)
    at = "".join(f"<tr><td>{html.escape(s)}</td><td>{n}</td><td>{dm}</td><td>{d}</td></tr>" for s, n, dm, d in SHAPES)
    return ('<div class="pair">'
            '<div class="side"><h4>FC</h4><div class="tablewrap"><table class="shapes"><thead><tr><th>GEMV K×N</th>'
            f'<th>M</th><th>K</th><th>N</th></tr></thead><tbody>{fc}</tbody></table></div></div>'
            '<div class="side"><h4>Attention</h4><div class="tablewrap"><table class="shapes"><thead><tr><th>head</th>'
            f'<th>n</th><th>d<sub>model</sub></th><th>d</th></tr></thead><tbody>{at}</tbody></table></div></div>'
            '</div>')


def resourceCounts(row: dict, parts: dict, name: str) -> dict:
    """A build's resource count from its priced row: VPR's crossbar tiles (DPE), CLBs and memory blocks (BRAM), which
    fc_breakdown.areaParts checks against the VTR table. Checked against the build's area by part in grid cells: the
    CLB cells are the CLBs, the BRAM cells BRAM_CELLS per memory block, the DPE cells a whole number per tile."""
    n = dict(DPE=int(row["wc_vtr"]), CLB=int(row["clb_count"]), BRAM=int(row["mem_blocks"]))
    if n["DPE"] < 1 or parts["DPE"] % n["DPE"] or n["CLB"] != parts["CLB"] or fb.BRAM_CELLS * n["BRAM"] != parts["BRAM"]:
        raise ValueError(f"{name}: the counts {n} do not match the area by part {parts}")
    return n


def breakdownTable(builds: list, configs, rows: dict) -> str:
    """fc_breakdown.py's table of a design's checked builds (fb.checkBuilds) at the given configs, in their order, the
    group titles spanning their columns; each build's resource count (its priced row in rows, keyed (config, K, N))
    between the area and the latency split."""
    by = {(b["config"], b["K"], b["N"]): b for b in builds}
    na = len(fb.AREA_PARTS)
    head = ('<thead><tr><th rowspan="2">R×C</th><th rowspan="2">GEMV K×N</th>'
            '<th colspan="3" class="group">Area breakdown (%)</th><th colspan="3" class="group">Resource count</th>'
            '<th colspan="4" class="group">Latency breakdown (%)</th></tr><tr class="parts">'
            + "".join(f"<th>{p}</th>" for p in fb.AREA_PARTS * 2 + fb.LAT_PARTS) + "</tr></thead>")
    body = []
    for cfg in configs:
        for i, (_, K, N) in enumerate(FC_SHAPES):
            if (cfg, K, N) not in by or (cfg, K, N) not in rows:
                raise ValueError(f"no FC build {K}x{N} at {cfg}")
            b = by[(cfg, K, N)]
            n = resourceCounts(rows[(cfg, K, N)], b["area"], f"{cfg} {K}x{N}")
            cells = fb.cells(b)
            cells = cells[:na] + [f"{n[k]:,}" for k in fb.AREA_PARTS] + cells[na:]
            body.append(f"<tr><td>{cfg.replace('x', '×') if i == 0 else ''}</td><td>{K}×{N}</td>"
                        + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return f'<div class="tablewrap"><table class="bd">{head}<tbody>{"".join(body)}</tbody></table></div>'


def fcBreakdownSide(design: str) -> str:
    """One side of the FC breakdown: a comparison table per pair of FC_PAIRS, titled "A vs. B"."""
    pricedRows, vtrRows, paths = fb.load(design)
    builds = fb.checkBuilds(pricedRows, vtrRows, paths, design)
    rows = {(r["config"], int(r["K"]), int(r["N"])): r for r in pricedRows}
    return "".join(f"<h5>{a.replace('x', '×')} vs. {b.replace('x', '×')}</h5>{breakdownTable(builds, (a, b), rows)}"
                   for a, b in FC_PAIRS)


def attnArea(pricedRows: list, vtrRows: list, label: str) -> dict:
    """{(head, config): area in grid cells by part (DPE, CLB, BRAM)} at CASE x DOUBLING, from a design's attention
    priced and VTR rows; each build checked against its priced total and VPR's counts (fc_breakdown.areaParts)."""
    pr = {(r["shape"], r["config"]): r for r in pricedRows}
    vt = {(r["shape"], r["config"]): r for r in vtrRows}
    if len(pr) != len(pricedRows) or len(vt) != len(vtrRows):
        raise ValueError(f"{label}: a build is twice in the attention tables")
    out = {}
    for h in CASE:
        for c in DOUBLING:
            if (h, c) not in pr or (h, c) not in vt:
                raise ValueError(f"{label}: no attention build {h} at {c}")
            out[(h, c)] = fb.areaParts(pr[(h, c)], vt[(h, c)], f"{label} {h} {c}")
    return out


def attnAreaTable(design: str) -> str:
    """A design's attention area split in % and resource count: the largest head, then the smallest, at I = 64, 128,
    256."""
    pr = priced("attn_priced", design)
    parts = attnArea(pr, priced("attn_vtr", design), design)
    rows = {(r["shape"], r["config"]): r for r in pr}
    head = ('<thead><tr><th rowspan="2">head</th><th rowspan="2">R×C</th>'
            '<th colspan="3" class="group">Area breakdown (%)</th><th colspan="3" class="group">Resource count</th></tr>'
            '<tr class="parts">' + "".join(f"<th>{p}</th>" for p in fb.AREA_PARTS * 2) + "</tr></thead>")
    body = []
    for h in CASE:
        for i, c in enumerate(DOUBLING):
            s = fb.shares(parts[(h, c)])
            n = resourceCounts(rows[(h, c)], parts[(h, c)], f"{design} {h} {c}")
            body.append(f"<tr><td>{html.escape(h) if i == 0 else ''}</td><td>{c.replace('x', '×')}</td>"
                        + "".join(f"<td>{fb.fmt(s[k])}</td>" for k in fb.AREA_PARTS)
                        + "".join(f"<td>{n[k]:,}</td>" for k in fb.AREA_PARTS) + "</tr>")
    return f'<div class="tablewrap"><table class="bd">{head}<tbody>{"".join(body)}</tbody></table></div>'


def attnPhases(design: str, rows: dict | None = None) -> dict:
    """{(head, config): the phases row} at CASE x DOUBLING, from the design's phases file (attn_phases.load: every
    build checked against the priced table) or the given rows."""
    rows = ap.load(design) if rows is None else rows
    out = {}
    for h in CASE:
        for c in DOUBLING:
            if (h, c) not in rows:
                raise ValueError(f"{design}: no phases for {h} at {c}")
            out[(h, c)] = rows[(h, c)]
    return out


def perTile(r: dict) -> int:
    """Cycles per query tile: the query tiles' cycles over their number, rounded half up."""
    if r["queryTiles"] < 1:
        raise ValueError(f"query tiles {r['queryTiles']} must be >= 1")
    return (2 * r["queryTilesCycles"] + r["queryTiles"]) // (2 * r["queryTiles"])


def attnLatencyTable(design: str, rows: dict | None = None) -> str:
    """A design's attention latency in cycles, fill + query tiles x cycles per query tile + drain = T (experiment.md
    §4.4): the largest head, then the smallest, at I = 64, 128, 256."""
    ph = attnPhases(design, rows)
    head = ('<thead><tr><th rowspan="2">head</th><th rowspan="2">R×C</th>'
            '<th colspan="3" class="group">Latency breakdown (cycles)</th><th rowspan="2">T</th></tr>'
            '<tr class="parts"><th>fill</th><th>query tiles × cycles per query tile</th><th>drain</th></tr></thead>')
    body = []
    for h in CASE:
        for i, c in enumerate(DOUBLING):
            r = ph[(h, c)]
            body.append(f"<tr><td>{html.escape(h) if i == 0 else ''}</td><td>{c.replace('x', '×')}</td>"
                        f"<td>{r['fill']:,}</td><td>{r['queryTiles']} × {perTile(r):,}</td><td>{r['drain']:,}</td>"
                        f"<td>{r['T']:,}</td></tr>")
    return f'<div class="tablewrap"><table class="lat">{head}<tbody>{"".join(body)}</tbody></table></div>'


def queryTileSection() -> str:
    """The query tiles, above the attention latency tables (user, 2026-11-02: "how to calcualte the query tiles from
    given workload shape and I, and how will the query tiles scaled with I. I dont need to mention the keys"): query
    tiles = n / min(n, I) for the largest and the smallest head at each DOUBLING config, worked; then the three phases
    (experiment.md §4.4). The tiling is the same in both designs (checked)."""
    ph = {d: attnPhases(d) for d in DESIGNS}
    for k, r in ph["new"].items():
        if tuple(ph["old"][k][f] for f in ("S", "queryTiles", "keyBlocks")) != (r["S"], r["queryTiles"], r["keyBlocks"]):
            raise ValueError(f"{k[0]} at {k[1]}: the old and the new design tile it differently")
    heads = "".join(f"<th>{html.escape(h)} (n = {ph['new'][(h, DOUBLING[0])]['n']})</th>" for h in CASE)
    rows = "".join(f"<tr><td>{c.replace('x', '×')}</td><td>{ph['new'][(CASE[0], c)]['I']}</td>"
                   + "".join(f"<td>{r['n']} / {r['S']} = {r['queryTiles']}</td>" for r in (ph["new"][(h, c)] for h in CASE))
                   + "</tr>" for c in DOUBLING)
    table = ('<div class="tablewrap"><table class="qt"><thead><tr><th rowspan="2">R×C</th><th rowspan="2">I</th>'
             f'<th colspan="{len(CASE)}" class="group">query tiles = n / min(n, I)</th></tr><tr class="parts">{heads}'
             f"</tr></thead><tbody>{rows}</tbody></table></div>")
    return ("<h5>Query tiles</h5>"
            "<p>A head computes its n queries I at a time (all n at once if n &lt; I), one query tile each: query tiles "
            "= n / min(n, I). Doubling I halves the query tiles, down to 1 once I ≥ n.</p>"
            f"{table}"
            '<p class="eq">T = fill + query tiles × cycles per query tile + drain</p>'
            '<ul class="analysis"><li>fill: until the first query tile\'s tokens are projected.</li>'
            "<li>cycles per query tile: the query tiles run one after another, each for this many cycles through "
            "QK<sup>T</sup>, softmax, PV and rescale.</li>"
            "<li>drain: the last query tile finishing softmax, PV and rescale, then the output.</li></ul>")


def pair(items: list) -> str:
    """Old on the left, new on the right: (label, inner HTML) per side."""
    return '<div class="pair">' + "".join(f'<div class="side"><h4>{lab}</h4>{inner}</div>' for lab, inner in items) + "</div>"


def figureHtml(family: str, design: str, size: tuple) -> str:
    w, h = size
    alt = f"{FAMILIES[family]}: latency vs area of the {design} DSE, the Pareto front in red"
    return (f'<div class="mat"><img src="{family}_front_{design}.png" alt="{html.escape(alt)}" width="{w}" '
            f'height="{h}"></div>')


def throughputW(design: str, I: int) -> float:
    """Throughput (W): the values one crossbar converts per cycle, passes back to back (an attention pass converts I
    values). Old: the I inputs through the 40-bit port (5 per cycle), then 8 bit-slices; new: a pass every 10 cycles."""
    if I < 1:
        raise ValueError(f"I must be >= 1, got {I}")
    if design == "old":
        return I / (math.ceil(I / 5) + 8)
    if design == "new":
        return I / 10
    raise ValueError(f"no design {design!r}")


def throughputSide(design: str) -> str:
    """One side of the throughput analysis: the equation, how it is built, its values at I = 64, 128, 256."""
    Is = [int(c.split("x")[1]) for c in DOUBLING]
    if design == "old":
        eq = "W = I / (⌈I/5⌉ + 8)"
        how = ("The 40-bit port carries 40 / 8 = 5 values per cycle, so loading I input values takes ⌈I/5⌉ cycles; "
               "then the 8 bit-slices fire, so a pass takes ⌈I/5⌉ + 8 cycles.")
        vals = "; ".join(f"I = {I}: {I} / ({math.ceil(I / 5)} + 8) = {throughputW(design, I):.1f}" for I in Is)
        trend = ("Flat: doubling I doubles the load time, so throughput rises only slightly and never exceeds 5 "
                 "(the port's limit).")
    else:
        eq = "W = I / 10"
        how = ("The I inputs come in as 8 bit-planes of I bits, one plane per cycle, and each plane fires as it "
               "arrives; a pass starts every 10 cycles whatever I is (8 planes, the ACAM, and one more cycle).")
        vals = "; ".join(f"I = {I}: {I} / 10 = {throughputW(design, I):.1f}" for I in Is)
        trend = "Doubles with I: the pass time stays at 10 cycles while each pass converts twice as many values."
    return (f'<p class="eq">{eq}</p><ul class="analysis"><li>{how}</li><li>{vals} values per cycle.</li>'
            f"<li>{trend}</li></ul>")


def doublingTable(design: str, head: str) -> str:
    """Per doubling of I, a head's throughput, cycles, area and Fmax in a design's builds at DOUBLING."""
    rows = {(r["shape"], r["config"]): r for r in priced("attn_priced", design)}
    v = [rows[(head, c)] for c in DOUBLING]
    Is = [min(int(r["R"]), int(r["C"])) for r in v]
    series = {"Throughput (W)": [throughputW(design, I) for I in Is],
              "cycles": [int(r["T_cycles"]) for r in v],
              "area": [int(r["area_total_mwta"]) for r in v],
              "Fmax": [float(r["fmax_mhz"]) for r in v]}
    head_ = "".join(f"<th>I = {a} → {b}</th>" for a, b in zip(Is, Is[1:]))
    body = "".join(f"<tr><td>{k}</td>" + "".join(f"<td>×{b / a:.2f}</td>" for a, b in zip(x, x[1:])) + "</tr>"
                   for k, x in series.items())
    return (f'<div class="tablewrap"><table class="dbl"><thead><tr><th>per doubling of I</th>{head_}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def throughputSection() -> str:
    """Subsection 3 of the attention section: old on the left, new on the right, each its analysis and two tables."""
    size = {"ViT-B/16": "largest head", "JetFormer-150P": "smallest head"}
    def side(design: str) -> str:
        tables = "".join(f"<h5>{html.escape(h)} ({size.get(h, 'head')})</h5>{doublingTable(design, h)}" for h in CASE)
        return throughputSide(design) + tables
    return ("<h3>3. Throughput analysis</h3>"
            "<p>Throughput (W): the values one crossbar converts per cycle with its passes back to back, W = I ÷ "
            "cycles per pass; an attention pass converts I values (I rows, I columns). Tables: per doubling of I, the "
            "DSE builds at 128×64, 256×128 and 512×256 (the QK<sup>T</sup>, softmax and PV crossbar counts are the "
            "same at every size).</p>"
            + pair([(d.capitalize(), side(d)) for d in DESIGNS]))


def familyADP(pts: list) -> dict:
    """{config: ADP}: the geometric mean over the family's workloads of A x D in mm^2 x us (points as rank.py builds
    them: A in mm^2, D in ns). Every workload must cover the same configs, each once."""
    P = {}
    for p in pts:
        row = P.setdefault(p["workload"], {})
        if p["config"] in row:
            raise ValueError(f"{p['config']} is twice on {p['workload']}")
        row[p["config"]] = p["A"] * p["D"] * US_PER_NS
    if not P:
        raise ValueError("no points")
    configs = set(next(iter(P.values())))
    for w, row in P.items():
        if set(row) != configs:
            raise ValueError(f"workload {w} covers {sorted(set(row) ^ configs)} differently")
    return {c: rank.geomean([row[c] for row in P.values()]) for c in sorted(configs)}


def finalRows(fc: dict, att: dict) -> list:
    """The configs ranked by sqrt(ADP of FC x ADP of attention), ascending, ties by name (user, 2026-11-02)."""
    if set(fc) != set(att):
        raise ValueError(f"the families cover different configs: {sorted(set(fc) ^ set(att))}")
    if not fc:
        raise ValueError("no config")
    rows = sorted((dict(config=c, fc=fc[c], att=att[c], score=math.sqrt(fc[c] * att[c])) for c in fc),
                  key=lambda r: (r["score"], r["config"]))
    return [dict(rank=k + 1, **r) for k, r in enumerate(rows)]


def finalTable(design: str) -> str:
    rows = finalRows(familyADP(points("fc", design)), familyADP(points("attention", design)))
    head = ("<thead><tr><th>rank</th><th>R×C</th><th>ADP of FC</th><th>ADP of attention</th>"
            "<th>√(ADP of FC × ADP of attention)</th></tr></thead>")
    body = "".join(f"<tr><td>{r['rank']}</td><td>{r['config'].replace('x', '×')}</td><td>{r['fc']:.4f}</td>"
                   f"<td>{r['att']:,.0f}</td><td>{r['score']:.2f}</td></tr>" for r in rows)
    return f'<div class="tablewrap"><table class="fin">{head}<tbody>{body}</tbody></table></div>'


def finalSection() -> str:
    """The final results: old left, new right, each design's configs ranked by sqrt(ADP of FC x ADP of attention)."""
    return ('<section aria-labelledby="h_final"><h2 id="h_final">Final results</h2>'
            f"<p>ADP of FC: the geometric mean of area × latency over the {len(FC_SHAPES)} GEMVs; ADP of attention: "
            f"over the {len(SHAPES)} heads; both in mm²·µs. Ranked by √(ADP of FC × ADP of attention).</p>"
            + pair([(d.capitalize(), finalTable(d)) for d in DESIGNS]) + "</section>")


def page(sizesOf: dict, imgSize: dict) -> str:
    """The page from the crossbar sizes per design and each figure's pixel size {(family, design): (w, h)}."""
    def familySection(family: str, title: str, side, more: str = "", extra: str = "") -> str:
        figs = pair([(d.capitalize(), figureHtml(family, d, imgSize[(family, d)])) for d in DESIGNS])
        tables = pair([(d.capitalize(), side(d)) for d in DESIGNS])
        return (f'<section aria-labelledby="h_{family}"><h2 id="h_{family}">{title}</h2>'
                f'<h3>1. DSE Pareto front: latency vs. area</h3>{figs}'
                f'<h3>2. Area and latency breakdown</h3>{tables}{more}{extra}</section>')
    latency = queryTileSection() + pair([(d.capitalize(), attnLatencyTable(d)) for d in DESIGNS])
    overview = ('<section aria-labelledby="h_overview"><h2 id="h_overview">Overview</h2><ul class="overview">'
                f'<li>Crossbar sizes. Old DSE: {sizesOf["old"]}. New DSE: {sizesOf["new"]}.</li>'
                f'<li>Workload shapes.{shapesTables()}</li>'
                '<li>Old DPE: fixed 40 bits per cycle input/output bandwidth. New DPE: R bits input per cycle and '
                'C bits output per cycle.</li></ul></section>')
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{TITLE}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}">
<style>{CSS}{EXTRA_CSS}</style>
</head>
<body>
<div class="wrap">
<header><h1>{TITLE}</h1></header>
{overview}
{familySection("fc", "FC workloads", fcBreakdownSide)}
{familySection("attention", "Attention workloads", attnAreaTable, latency, throughputSection())}
{finalSection()}
</div>
</body>
</html>
"""


def _self_test() -> None:
    ok = 0

    def rejects(fn, *args, why: str = "") -> None:
        nonlocal ok
        try:
            fn(*args)
        except ValueError as e:
            if why not in str(e):
                raise AssertionError(f"{fn.__name__} rejected for another reason: {e}")
            ok += 1
        else:
            raise AssertionError(f"{fn.__name__} accepted {args}")

    # 1 sizes: every pair, the C <= R half (unsorted, duplicated), a set that is neither, none
    assert sizes(["128x256", "256x64", "128x64", "256x256", "128x128", "256x128"]) == "R = {128, 256}, C = {64, 128, 256}"
    ok += 1
    assert sizes(["128x64", "64x64", "128x128", "64x64"]) == "R = {64, 128}, C = {64, 128}, C ≤ R"; ok += 1
    rejects(sizes, ["128x64", "256x128"], why="neither")
    rejects(sizes, [], why="no configs")
    # 2 the two DSEs' real sizes
    cf = {d: {r["config"] for r in priced("fc_priced", d)} for d in DESIGNS}
    assert sizes(cf["old"]) == "R = {128, 256, 512, 1024}, C = {64, 128, 256}"; ok += 1
    assert sizes(cf["new"]) == "R = {64, 128, 256, 512}, C = {64, 128, 256}, C ≤ R"; ok += 1
    assert all({r["config"] for r in priced("attn_priced", d)} == cf[d] for d in DESIGNS); ok += 1   # one set per DSE
    # 3 the fronts are each DSE as it was ranked: the new against results/adp/latency_area.json, the old against the
    #   latency_area.json of git 5287081 (main's history: v3/ there, as in data.py OLD_SOURCES); and both DSEs ran the
    #   same shapes
    rec = {"new": json.loads((data.RESULTS / "adp" / "latency_area.json").read_text()),
           "old": json.loads(subprocess.run(["git", "-C", str(ROOT), "show",
                                             "5287081:v3/dse/results/adp/latency_area.json"],
                                            capture_output=True, text=True, check=True).stdout)}
    for d in DESIGNS:
        for fam in FAMILIES:
            mine = {c["config"]: c for c in frontRows(fam, d)}
            theirs = {c["config"]: c for c in rec[d][fam]["configs"]}
            assert mine.keys() == theirs.keys(), (d, fam)
            assert all(abs(mine[c][k] - theirs[c][k]) < 1e-12 and mine[c]["front"] == theirs[c]["front"]
                       for c in theirs for k in ("G_A", "G_D")), (d, fam); ok += 1
        assert sorted({(int(r["K"]), int(r["N"])) for r in priced("fc_priced", d)}) == sorted((K, N) for _, K, N in FC_SHAPES)
        assert sorted({(r["shape"], int(r["n"]), int(r["d_model"]), int(r["d"])) for r in priced("attn_priced", d)}) == \
            sorted(SHAPES); ok += 1
    rejects(points, "gemv", "old", why="no family")
    # 4 pngSize: a PNG header by hand; not a PNG
    tmp = data.ROOT / "work" / "tmp" / "workload_page_test.png"
    tmp.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 1144, 1120) + b"\x08\x06\x00\x00\x00")
    assert pngSize(tmp) == (1144, 1120); ok += 1
    tmp.write_bytes(b"GIF89a" + bytes(30))
    rejects(pngSize, tmp, why="not a PNG")
    tmp.unlink()
    # 5 the FC comparison tables: per side the two pairs in the user's order, each 2 configs x 4 GEMVs under the three
    #   group titles in order; cells of fc_breakdown (its --old / --new output, GEMV 512x128 at 128x64 and 256x128) with
    #   VPR's counts between the area and the latency split
    byHand = {"old": {"128×64": ["88.9", "6.7", "4.4", "8", "3", "1", "50.0", "19.2", "25.0", "5.8"],
                      "256×128": ["82.8", "10.3", "6.9", "2", "3", "1", "57.8", "11.1", "28.9", "2.2"]},
              "new": {"128×64": ["39.3", "60.7", "0", "8", "74", "0", "4.8", "42.9", "38.1", "14.3"],
                      "256×128": ["58.8", "41.2", "0", "2", "21", "0", "5.0", "45.0", "40.0", "10.0"]}}
    groups = ['colspan="3" class="group">Area breakdown (%)', 'colspan="3" class="group">Resource count',
              'colspan="4" class="group">Latency breakdown (%)']
    for d in DESIGNS:
        side = fcBreakdownSide(d)
        tables = side.split("<h5>")[1:]
        assert [t.split("</h5>")[0] for t in tables] == ["128×64 vs. 128×128", "256×128 vs. 256×64"]; ok += 1
        for t, (a, b) in zip(tables, FC_PAIRS):
            assert all(g in t for g in groups) and [t.index(g) for g in groups] == sorted(t.index(g) for g in groups)
            assert "<th>DPE</th><th>CLB</th><th>BRAM</th>" * 2 + "<th>load</th>" in t
            assert t.count("<tr>") == 1 + 2 * len(FC_SHAPES) and t.count("<td>") == 2 * len(FC_SHAPES) * 12
            assert t.index(f"<tr><td>{a.replace('x', '×')}</td>") < t.index(f"<tr><td>{b.replace('x', '×')}</td>"); ok += 1
        for cfg, want in byHand[d].items():
            assert f"<tr><td>{cfg}</td><td>512×128</td>" + "".join(f"<td>{c}</td>" for c in want) + "</tr>" in side; ok += 1
    pf = fb.load("new")
    rowsF = {(r["config"], int(r["K"]), int(r["N"])): r for r in pf[0]}
    rejects(breakdownTable, fb.checkBuilds(*pf, "new"), ("128x64", "1024x64"), rowsF, why="no FC build")
    rejects(breakdownTable, fb.checkBuilds(*pf, "new"), ("128x64",), {k: v for k, v in rowsF.items() if k[1] != 2048},
            why="no FC build")
    # 5b the resource counts: on every build of both families and both designs VPR's counts (the VTR table), and one
    #    crossbar tile (its cells) per config in both families; by hand (new ViT-B/16 128x64: 233 tiles x 6 cells, 18228
    #    CLBs, 428 memory blocks); rejects a CLB or a memory count off by one, no tile, a negative count, a count of tiles
    #    that does not divide their cells, a thousands separator
    for d in DESIGNS:
        tile = {}
        pfd, vfd, paths = fb.load(d)
        vtrF, prF = ({(r["config"], int(r["K"]), int(r["N"])): r for r in t} for t in (vfd, pfd))
        for b in fb.checkBuilds(pfd, vfd, paths, d):
            k = (b["config"], b["K"], b["N"])
            n = resourceCounts(prF[k], b["area"], f"{d} {k}")
            assert n == dict(DPE=int(vtrF[k]["wc"]), CLB=int(vtrF[k]["clb"]), BRAM=int(vtrF[k]["memory"])), (d, k)
            tile.setdefault(b["config"], set()).add(b["area"]["DPE"] // n["DPE"])
        vtrA = {(r["shape"], r["config"]): r for r in priced("attn_vtr", d)}
        for r in priced("attn_priced", d):
            k = (r["shape"], r["config"])
            a = fb.areaParts(r, vtrA[k], f"{d} {k}")
            n = resourceCounts(r, a, f"{d} {k}")
            assert n == dict(DPE=int(vtrA[k]["wc"]), CLB=int(vtrA[k]["clb"]), BRAM=int(vtrA[k]["memory"])), (d, k)
            tile.setdefault(r["config"], set()).add(a["DPE"] // n["DPE"])
        assert all(len(s) == 1 for s in tile.values()), (d, tile); ok += 1
    rv = next(r for r in priced("attn_priced", "new") if (r["shape"], r["config"]) == ("ViT-B/16", "128x64"))
    pv = dict(DPE=1398, CLB=18228, BRAM=856)
    assert resourceCounts(rv, pv, "x") == dict(DPE=233, CLB=18228, BRAM=428); ok += 1
    for bad in (dict(clb_count="18229"), dict(mem_blocks="427"), dict(wc_vtr="0"), dict(wc_vtr="-233"),
                dict(wc_vtr="232")):
        rejects(resourceCounts, dict(rv, **bad), pv, "x", why="do not match")
    try:
        resourceCounts(dict(rv, clb_count="18,228"), pv, "x")
    except ValueError as e:
        assert "invalid literal" in str(e); ok += 1
    else:
        raise AssertionError("resourceCounts accepted a count with a thousands separator")
    # 6 the attention area split and resource count: the largest head, then the smallest, at I = 64, 128, 256; VPR's
    #   counts and the shares by hand (new ViT-B/16 128x64: 1398 / 18228 / 856 cells, 233 tiles / 18,228 CLBs / 428
    #   memory blocks; old JetFormer-150P 512x256: 4380 / 10756 / 342 cells, 146 / 10,756 / 171); a build missing, a
    #   build twice, VPR's CLB count off by one
    tn, to = attnAreaTable("new"), attnAreaTable("old")
    for t in (tn, to):
        assert 'colspan="3" class="group">Area breakdown (%)' in t and "Latency" not in t
        assert t.index('colspan="3" class="group">Area breakdown (%)') < t.index('colspan="3" class="group">Resource count')
        assert '<tr class="parts">' + "<th>DPE</th><th>CLB</th><th>BRAM</th>" * 2 + "</tr>" in t
        assert t.count("<tr>") == 1 + len(CASE) * len(DOUBLING) and t.count("<td>") == len(CASE) * len(DOUBLING) * 8
        assert t.index("<td>ViT-B/16</td>") < t.index("<td>JetFormer-150P</td>"); ok += 1
    assert ("<tr><td>ViT-B/16</td><td>128×64</td><td>6.8</td><td>89.0</td><td>4.2</td>"
            "<td>233</td><td>18,228</td><td>428</td></tr>") in tn; ok += 1
    assert ("<tr><td></td><td>512×256</td><td>28.3</td><td>69.5</td><td>2.2</td>"
            "<td>146</td><td>10,756</td><td>171</td></tr>") in to.split("JetFormer-150P")[1]
    ok += 1
    pr, vt = priced("attn_priced", "new"), priced("attn_vtr", "new")
    parts = attnArea(pr, vt, "new")
    assert parts[("ViT-B/16", "128x64")] == dict(DPE=1398, CLB=18228, BRAM=856); ok += 1
    assert attnArea(priced("attn_priced", "old"), priced("attn_vtr", "old"), "old")[("JetFormer-150P", "512x256")] == \
        dict(DPE=4380, CLB=10756, BRAM=342); ok += 1
    assert all(abs(sum(fb.shares(v).values()) - 100) < 1e-9 for v in parts.values()); ok += 1
    rejects(attnArea, [r for r in pr if (r["shape"], r["config"]) != ("JetFormer-150P", "256x128")], vt, "new",
            why="no attention build")
    rejects(attnArea, pr + pr[:1], vt, "new", why="twice")
    bad = [dict(r, clb=str(int(r["clb"]) + 1)) if (r["shape"], r["config"]) == ("ViT-B/16", "512x256") else r for r in vt]
    rejects(attnArea, pr, bad, "new", why="differ from the VTR table")
    # 7 the page: the title, the three overview items, the four sections in order, both family sections with both
    #   subsections and the four figures, the attention area split, then the query tile and the latency (old left,
    #   new right), then the throughput, the final results' two tables (every config of each DSE), no other figure
    sz = {(f, d): (100, 98) for f in FAMILIES for d in DESIGNS}
    p = page({d: sizes(cf[d]) for d in DESIGNS}, sz)
    overview = p.split('<section aria-labelledby="h_overview">')[1].split("</section>")[0]
    assert p.startswith("<!DOCTYPE html>") and f"<title>{TITLE}</title>" in p and overview.count("<li>") == 3; ok += 1
    assert "Old DPE: fixed 40 bits per cycle input/output bandwidth" in p and "C bits output per cycle" in p; ok += 1
    assert p.count("<img ") == 4 and all(f'src="{f}_front_{d}.png"' in p for f in FAMILIES for d in DESIGNS); ok += 1
    at = [p.index(f'<section aria-labelledby="h_{s}">') for s in ("overview", "fc", "attention", "final")]
    assert at == sorted(at) and p.count("<section ") == 4; ok += 1
    fcSec = p.split('<section aria-labelledby="h_fc">')[1].split("</section>")[0]
    att = p.split('<section aria-labelledby="h_attention">')[1].split("</section>")[0]
    fin = p.split('<section aria-labelledby="h_final">')[1].split("</section>")[0]
    assert fcSec.index("<h3>1.") < fcSec.index("<h3>2.") and fcSec.count("<h3>") == 2; ok += 1
    assert fcSec.count('<table class="bd">') == 2 * len(FC_PAIRS); ok += 1
    sub2 = att.split("<h3>2. Area and latency breakdown</h3>")[1].split("<h3>3. Throughput analysis</h3>")
    assert len(sub2) == 2 and sub2[0].count('<table class="bd">') == 2 and "<img " not in sub2[0]; ok += 1
    assert sub2[0].index("<h4>Old</h4>") < sub2[0].index("<h4>New</h4>"); ok += 1
    areaPart, latPart = sub2[0].split("<h5>Query tiles</h5>")
    assert areaPart.count('<table class="bd">') == 2 and '<table class="lat">' not in areaPart; ok += 1
    assert latPart.count('<table class="lat">') == 2 and latPart.count('<table class="qt">') == 1 and \
        latPart.count("<table") == 3 and '<table class="bd">' not in latPart; ok += 1
    assert latPart.index('<table class="qt">') < latPart.index("<h4>Old</h4>") < latPart.index("<h4>New</h4>"); ok += 1
    oldFin, newFin = fin.split("<h4>New</h4>")
    assert "<h4>Old</h4>" in oldFin and fin.count('<table class="fin">') == 2 and "<img " not in fin; ok += 1
    assert oldFin.count("<tr>") == 1 + len(cf["old"]) and newFin.count("<tr>") == 1 + len(cf["new"]); ok += 1
    # 8 the throughput: the equations' values, the old one under the port's 5 values per cycle at every I, rejects
    assert [round(throughputW("old", I), 2) for I in (64, 128, 256)] == [3.05, 3.76, 4.27]; ok += 1
    assert [throughputW("new", I) for I in (64, 128, 256)] == [6.4, 12.8, 25.6]; ok += 1
    assert all(throughputW("old", I) < 5 for I in range(1, 4097)) and throughputW("old", 4096) > 4.9; ok += 1
    rejects(throughputW, "old", 0, why=">= 1")
    rejects(throughputW, "mid", 64, why="no design")
    so, sn = throughputSide("old"), throughputSide("new")
    assert all(s in so for s in ("64 / (13 + 8) = 3.0", "128 / (26 + 8) = 3.8", "256 / (52 + 8) = 4.3")); ok += 1
    assert all(s in sn for s in ("64 / 10 = 6.4", "128 / 10 = 12.8", "256 / 10 = 25.6")); ok += 1
    # 9 the per-doubling tables (by hand from the priced tables): new ViT-B/16 cycles 12,554 -> 7,768 -> 5,999,
    #   old ViT-B/16 24,395 -> 25,549 -> 45,252; the throughput row from the equations
    tn, to = doublingTable("new", "ViT-B/16"), doublingTable("old", "ViT-B/16")
    assert "<tr><td>Throughput (W)</td><td>×2.00</td><td>×2.00</td></tr>" in tn; ok += 1
    assert "<tr><td>cycles</td><td>×0.62</td><td>×0.77</td></tr>" in tn; ok += 1
    assert "<tr><td>Throughput (W)</td><td>×1.24</td><td>×1.13</td></tr>" in to; ok += 1
    assert "<tr><td>cycles</td><td>×1.05</td><td>×1.77</td></tr>" in to; ok += 1
    assert "<th>I = 64 → 128</th><th>I = 128 → 256</th>" in tn and tn.count("<tr>") == 5; ok += 1
    # 10 the section: old left, new right; each side the largest head's table, then the smallest's
    ts = throughputSection()
    assert ts.count('<table class="dbl">') == 4 and ts.index("<h4>Old</h4>") < ts.index("<h4>New</h4>"); ok += 1
    for half in ts.split("<h4>New</h4>"):
        assert half.index("ViT-B/16 (largest head)") < half.index("JetFormer-150P (smallest head)"); ok += 1
    old = fcSec.index("<h4>Old</h4>"), fcSec.index("<h4>New</h4>")
    assert old[0] < old[1]; ok += 1                                                     # old on the left
    # 11 the final results: familyADP by hand (2 workloads x 2 configs: a = sqrt(2 x 8) = 4, b = sqrt(1 x 4) = 2
    #    mm^2 x us); rejects a point twice, a config missing on a workload, a zero area, a NaN latency, nothing; the
    #    ranking by sqrt(FC x attention), ties by name, rejects families over different configs or none; on both DSEs
    #    the order holds at any scale of either family and equals g's (rank.py G_ADP); the first rows by hand
    pts = [dict(workload="w1", config="a", A=2.0, D=1000.0), dict(workload="w1", config="b", A=1.0, D=1000.0),
           dict(workload="w2", config="a", A=1.0, D=8000.0), dict(workload="w2", config="b", A=4.0, D=1000.0)]
    got = familyADP(pts)
    assert list(got) == ["a", "b"] and abs(got["a"] - 4.0) < 1e-12 and abs(got["b"] - 2.0) < 1e-12; ok += 1
    rejects(familyADP, pts + pts[:1], why="twice")
    rejects(familyADP, pts[:3], why="differently")
    rejects(familyADP, [dict(q, A=0.0) if q["config"] == "a" else q for q in pts], why="positive")
    rejects(familyADP, [dict(q, D=float("nan")) if q["config"] == "b" else q for q in pts], why="positive")
    rejects(familyADP, [], why="no points")
    r = finalRows({"a": 1.0, "b": 4.0}, {"a": 16.0, "b": 1.0})
    assert [(x["rank"], x["config"], x["score"]) for x in r] == [(1, "b", 2.0), (2, "a", 4.0)]; ok += 1
    assert [x["config"] for x in finalRows({"y": 1.0, "x": 2.0}, {"y": 2.0, "x": 1.0})] == ["x", "y"]; ok += 1
    rejects(finalRows, {"a": 1.0}, {"b": 1.0}, why="different configs")
    rejects(finalRows, {}, {}, why="no config")
    for d in DESIGNS:
        fa, aa = familyADP(points("fc", d)), familyADP(points("attention", d))
        mine = [x["config"] for x in finalRows(fa, aa)]
        assert set(mine) == cf[d]
        assert mine == [x["config"] for x in finalRows({c: 7 * v for c, v in fa.items()}, {c: v / 3 for c, v in aa.items()})]
        gf, ga = rank.adp_scores(points("fc", d))["G_ADP"], rank.adp_scores(points("attention", d))["G_ADP"]
        g = {c: math.sqrt(gf[c] * ga[c]) for c in gf}
        assert mine == sorted(g, key=lambda c: (g[c], c)); ok += 1
    tf = {d: finalTable(d) for d in DESIGNS}
    assert "<tbody><tr><td>1</td><td>512×128</td><td>0.0115</td><td>2,086</td><td>4.89</td></tr>" in tf["new"]; ok += 1
    assert "<tbody><tr><td>1</td><td>128×64</td><td>0.0380</td><td>1,623</td><td>7.85</td></tr>" in tf["old"]; ok += 1
    # 12 the attention latency (experiment.md §4.4): cycles per query tile rounded half up, by hand; the tables' rows by
    #    hand (new ViT-B/16 128x64: 689 + 4 x 2,883 + 335 = 12,554; old ViT-B/16 512x256: 28,468 + 1 x 13,674 + 3,110
    #    = 45,252; new JetFormer-150P 512x256: 359 + 1 x 90 + 170 = 619); on every row T is the priced T_cycles and
    #    the phases add up to it within the rounding; a build missing; the query tiles: the rule, worked for both heads
    #    at each size, no keys and no picture, the formula
    assert [perTile(dict(queryTilesCycles=c, queryTiles=q)) for c, q in
            ((11530, 4), (21227, 4), (13674, 1), (5, 2), (7, 2), (9, 4), (0, 3))] == [2883, 5307, 13674, 3, 4, 2, 0]
    ok += 1
    rejects(perTile, dict(queryTilesCycles=10, queryTiles=0), why=">= 1")
    ln, lo = attnLatencyTable("new"), attnLatencyTable("old")
    for t in (ln, lo):
        assert 'colspan="3" class="group">Latency breakdown (cycles)' in t
        assert "<th>fill</th><th>query tiles × cycles per query tile</th><th>drain</th>" in t
        assert t.count("<tr>") == 1 + len(CASE) * len(DOUBLING) and t.count("<td>") == len(CASE) * len(DOUBLING) * 6
        assert t.index("<td>ViT-B/16</td>") < t.index("<td>JetFormer-150P</td>"); ok += 1
    assert "<tr><td>ViT-B/16</td><td>128×64</td><td>689</td><td>4 × 2,883</td><td>335</td><td>12,554</td></tr>" in ln
    ok += 1
    assert "<tr><td></td><td>512×256</td><td>28,468</td><td>1 × 13,674</td><td>3,110</td><td>45,252</td></tr>" in \
        lo.split("JetFormer-150P")[0]; ok += 1
    assert "<tr><td></td><td>512×256</td><td>359</td><td>1 × 90</td><td>170</td><td>619</td></tr>" in \
        ln.split("JetFormer-150P")[1]; ok += 1
    for d in DESIGNS:
        T = {(r["shape"], r["config"]): int(r["T_cycles"]) for r in priced("attn_priced", d)}
        for k, r in attnPhases(d).items():
            assert r["T"] == T[k], (d, k)
            assert abs(r["fill"] + r["queryTiles"] * perTile(r) + r["drain"] - r["T"]) <= r["queryTiles"] / 2, (d, k)
        ok += 1
    rows = {k: v for k, v in ap.load("new").items() if k != ("JetFormer-150P", "256x128")}
    rejects(attnLatencyTable, "new", rows, why="no phases")
    qs = queryTileSection()
    assert qs.startswith("<h5>Query tiles</h5>"); ok += 1
    assert ("<p>A head computes its n queries I at a time (all n at once if n &lt; I), one query tile each: query "
            "tiles = n / min(n, I). Doubling I halves the query tiles, down to 1 once I ≥ n.</p>") in qs; ok += 1
    assert 'colspan="2" class="group">query tiles = n / min(n, I)</th>' in qs
    assert "<th>ViT-B/16 (n = 256)</th><th>JetFormer-150P (n = 32)</th>" in qs; ok += 1
    assert all(f"<tr><td>{c}</td><td>{I}</td><td>256 / {I} = {q}</td><td>32 / 32 = 1</td></tr>" in qs
               for c, I, q in (("128×64", 64, 4), ("256×128", 128, 2), ("512×256", 256, 1))) and qs.count("<tr>") == 4
    ok += 1
    assert "key" not in qs.lower() and "<img" not in qs and qs.count("<table") == 1; ok += 1
    assert '<p class="eq">T = fill + query tiles × cycles per query tile + drain</p>' in qs; ok += 1
    print(f"workload_page self-test: ALL PASS ({ok} checks)")


def main() -> int:
    if sys.argv[1:] == ["--self-test"]:
        _self_test()
        return 0
    if sys.argv[1:]:
        raise SystemExit("usage: python3 dse/stage1/workload_page.py [--self-test]")
    OUT.mkdir(parents=True, exist_ok=True)
    size = {}
    for fam in FAMILIES:
        for d in DESIGNS:
            path = OUT / f"{fam}_front_{d}.png"
            drawFront(fam, d, path)
            size[(fam, d)] = pngSize(path)
    sizesOf = {d: sizes({r["config"] for r in priced("fc_priced", d)}) for d in DESIGNS}
    PAGE.write_text(page(sizesOf, size))
    print(f"wrote {PAGE} and {', '.join(f'{f}_front_{d}.png' for f in FAMILIES for d in DESIGNS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
