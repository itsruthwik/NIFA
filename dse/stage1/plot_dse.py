#!/usr/bin/env python3
"""plot_dse.py — the DSE figures from dse/stage1/rank.py's JSON (needs a python3 with matplotlib):

  python3 dse/stage1/plot_dse.py

Ported from v2/experiment/dse/plot_dse.py and v2/work/dse_v1/combined/plot_pareto_family.py (layout unchanged; the
inputs and workload notes are v3's). One notation (dse/stage1/rank.py, user 2026-10-17): per workload, score = value / the
worst config's value (1 = the worst, lower is better); G_X = the geometric mean of the scores over a family's
workloads, X = A, D, E, ADP, EDAP. Two views, one folder each under dse/results/stage1/:
ADP view (the current one, user 2026-10-16: latency vs area per family, area-delay product across the families),
from adp/latency_area.json, written to adp/:
  dse_la.{png,pdf}                              three panels side by side (for a paper)
  dse_la_fc.png, dse_la_attention.png           per family: (a) G_D vs G_A with the Pareto front, (b) the area per
                                                config as a bar of its G_A over the lowest config's, split into DPE
                                                tiles / CLBs / memory blocks, (c) the same for the energy (G_E; DPE
                                                passes / CLB / port traffic / memory bytes); dse/results/stage1/breakdown.json
                                                (user, 2026-10-27: bars x the lowest config, not 100 % each)
  dse_critical_path.png                         the attention head's latency per config (G_D over the lowest config's)
                                                split by the four stages of its critical path, GEMM / QK^T / softmax /
                                                PV (user, 2026-10-27); dse/results/stage1/critical_path.json
  dse_adp_cross.png                             G_ADP in FC (x) vs G_ADP in attention (y), circles of equal distance
EDAP view (the earlier one: energy x delay x area product), from edap/ranking_*.json, written to edap/:
  dse_{fc,attention}.{png,pdf}   per family, four panels:
      (a) crossbar-size map: R x C grid of G_EDAP
      (b) per-workload EDAP score, configs in rank order, plus the G_EDAP column
      (c) G_EDAP per config in rank order (the raw data: Fmax = the mean of the VTR seeds that routed, the header
          naming any build with fewer than the 3; no resampling)
      (d) G_E, G_D and G_A per config
  dse_pareto.{png,pdf}           per family: x = G_D, y = G_E x G_A. Since EDAP = D x (E x A), the lines x y = const are
      iso-EDAP lines (slope -1 in log-log), ordered as the ranking; the 2-cost front and the 3-cost (E, D, A) front
      are marked.
  dse_cross.{png,pdf}            EDAP across the families: the point (G_EDAP in FC, G_EDAP in attention), closer to the
      origin is better
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dse.stage1 import data  # noqa: E402
from dse.space import CONFIGS  # noqa: E402

RESULTS = data.RESULTS
EDAP = RESULTS / "edap"            # the earlier view: energy x delay x area product ranking
ADP = RESULTS / "adp"              # the current view: latency vs area per family, area-delay product across them
OKABE = {"E": "#0072B2", "D": "#E69F00", "A": "#009E73"}

def memory_note() -> str:
    """VPR's memory-block count against the simulator's prediction on the attention builds, from the rows."""
    rows = data.attentionRows()
    dev = [int(r["mem_blocks"]) - int(r["mem_blocks_model"]) for r in rows if r["mem_check"] == "DIFFERS"]
    if not dev:
        return " VPR's memory-block count equals the simulator's prediction on every build."
    return (f" VPR's memory-block count differs from the simulator's prediction on {len(dev)} of the {len(rows)} builds "
            f"({sum(d < 0 for d in dev)} below, {sum(d > 0 for d in dev)} above, {min(dev):+d} to {max(dev):+d} blocks); "
            "the area uses VPR's count.")


def seed_note(fam: str) -> str:
    """The family's builds whose Fmax is not the mean of the 3 seeds (dse/stage1/data.py seedExceptions), for its header."""
    ex = [e for e in data.seedExceptions() if e[0] == fam]
    if not ex:
        return ""
    def seeds(s: list) -> str:                          # a long list as a count: the header stays one line
        return f"{len(s)} seeds" if len(s) > 4 else f"seed{'s' if len(s) > 1 else ''} {', '.join(s)}"
    return ("\nFmax: the mean of the 3 VTR seeds, except " + "; ".join(
        f"{lab}: {'seed ' + got[0] + ' alone' if len(got) == 1 else seeds(got)} (" + "; ".join(f"{seeds(s)} {r.split(':')[0]}" for r, s in why.items()) + ")"
        for _, lab, got, why in ex) + ".")


RS, CS = tuple(sorted({r for r, _ in CONFIGS})), tuple(sorted({c for _, c in CONFIGS}))   # the map's axes; C <= R
NOTES = {
    "fc": ("FC — crossbar ranking by EDAP",
           "GEMV M × K × N = 1 × 512 × 128, 1 × 2048 × 256, 1 × 256 × 512, 1 × 512 × 512 (the bit-plane GEMM, "
           "synthesized in the same sweep as the attention builds)" + seed_note("fc")),
    "attention": ("Attention head — crossbar ranking by EDAP",
                  "one head, (n, d_model, d): ViT-B/16 (256, 768, 64), DeiT-T (256, 192, 64), BERT-base (128, 768, 64), "
                  "BERT-Tiny (128, 128, 64),\nJetFormer-150P (32, 64, 32), JetFormer-JetClass (128, 128, 16)."
                  + memory_note() + seed_note("attention")),
}


def wl_label(fam: str, w: str) -> str:
    return w.replace("x", " × ") if fam == "fc" else w


def annotate(ax, im, data, fmt, fs=9, reverse=False):
    """Cell labels, white on the dark end of the colormap (the high end when it is reversed)."""
    lo, hi = im.get_clim()
    for (i, j), v in np.ndenumerate(data):
        if np.isnan(v):
            continue
        t = (v - lo) / (hi - lo + 1e-12)
        dark = t > 0.45 if reverse else t < 0.55
        ax.text(j, i, fmt(i, j, v), ha="center", va="center", fontsize=fs, color="white" if dark else "black")


def figure(res: dict, name: str, title: str, wl_note: str) -> None:
    fam, cfgs, wls = res["family"], res["configs"], res["workloads"]
    by = {c["config"]: c for c in cfgs}
    fig = plt.figure(figsize=(14, 10.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1, 1.15], wspace=0.32, hspace=0.32)
    fig.suptitle(title, fontsize=14, fontweight="bold", x=0.06, ha="left", y=0.995)
    n = len(wls)
    fig.text(0.06, 0.965, f"Workloads ({n}): {wl_note}\n"
             f"EDAP = energy × latency × area.  Per workload: score = EDAP ÷ the worst config's EDAP (1 = worst, lower "
             f"is better).  G_EDAP = geomean of the {n} scores.", fontsize=10, color="#333", ha="left", va="top",
             linespacing=1.5)
    cmap = plt.get_cmap("viridis_r")                                   # reversed: the best (lowest) cells are bright

    ax = fig.add_subplot(gs[0, 0])                                     # (a) crossbar-size map
    grid = np.array([[by[f"{r}x{c}"]["G_EDAP"] if f"{r}x{c}" in by else np.nan for c in CS] for r in RS])   # NaN: C > R
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    annotate(ax, im, grid, lambda i, j, v: f"{v:.3f}\n#{by[f'{RS[i]}x{CS[j]}']['rank']}", fs=10, reverse=True)
    bi, bj = np.unravel_index(np.nanargmin(grid), grid.shape)
    ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec="#d62728", lw=3))
    ax.set_xticks(range(len(CS)), [str(c) for c in CS])
    ax.set_yticks(range(len(RS)), [str(r) for r in RS])
    ax.set_xlabel("columns C")
    ax.set_ylabel("rows R")
    ax.set_title(f"(a) G_EDAP = geomean over {n} workloads  (#rank)", fontsize=11, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = fig.add_subplot(gs[0, 1])                                     # (b) per-workload scores
    order = [c["config"] for c in cfgs]
    cols = wls + ["G_EDAP"]
    data = np.array([[by[c]["scores"][w] for w in wls] + [by[c]["G_EDAP"]] for c in order])
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    annotate(ax, im, data, lambda i, j, v: f"{v:.2f}", fs=8.5, reverse=True)
    ax.axvline(len(wls) - 0.5, color="white", lw=3)
    ax.set_xticks(range(len(cols)), [wl_label(fam, w) for w in wls] + ["G_EDAP"], rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(order)), [f"#{i + 1}  {c}" for i, c in enumerate(order)], fontsize=9)
    ax.set_title("(b) per-workload EDAP score, no averaging;  last column = G_EDAP", fontsize=11, loc="left")

    ax = fig.add_subplot(gs[1, 0])                                     # (c) G_EDAP
    y = np.arange(len(order))[::-1]
    g = np.array([by[c]["G_EDAP"] for c in order])
    ax.barh(y, g, color="#4c72b0", height=0.65)
    for yy, c in zip(y, order):
        ax.text(by[c]["G_EDAP"] + 0.015, yy, f"{by[c]['G_EDAP']:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y, [f"#{i + 1}  {c}" for i, c in enumerate(order)], fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel(f"G_EDAP, lower is better   (Fmax = the mean of the {'counted' if seed_note(fam) else '3'} VTR seeds)")
    ax.set_title(f"(c) ranking by G_EDAP (geomean over {n} workloads)", fontsize=11, loc="left")

    ax = fig.add_subplot(gs[1, 1])                                     # (d) G_E, G_D, G_A
    hgt = 0.26
    for k, (f, lab) in enumerate((("E", "energy G_E"), ("D", "latency G_D"), ("A", "area G_A"))):
        v = np.array([by[c][f"G_{f}"] for c in order])
        ax.barh(y + (1 - k) * hgt, v, height=hgt, color=OKABE[f], label=lab)
    ax.set_xlim(0, 1.05)
    ax.axvline(1, color="black", lw=0.8)
    ax.set_yticks(y, [f"#{i + 1}  {c}" for i, c in enumerate(order)], fontsize=9)
    ax.set_xlabel("÷ the worst per workload, geomean (1 = worst, lower is better)")
    ax.set_title(f"(d) G_E, G_D, G_A over {n} workloads", fontsize=11, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=9, frameon=False, ncol=3)

    EDAP.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(EDAP / f"dse_{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# ---- Pareto (from plot_pareto_family.py) --------------------------------------------------------------------------
def load(res: dict) -> dict:
    return {c["config"]: dict(E=c["G_E"], D=c["G_D"], A=c["G_A"], G=c["G_EDAP"], rank=c["rank"])
            for c in res["configs"]}


def front(pts, keys):
    return {c for c, p in pts.items()
            if not any(all(q[k] <= p[k] for k in keys) and any(q[k] < p[k] for k in keys) for q in pts.values())}


def panel(ax, d, title):
    x = {c: v["D"] for c, v in d.items()}
    y = {c: v["E"] * v["A"] for c, v in d.items()}
    f2 = front({c: dict(x=x[c], y=y[c]) for c in d}, ("x", "y"))
    f3 = front(d, ("E", "D", "A"))
    top = min(d, key=lambda c: d[c]["rank"])
    k0 = x[top] * y[top]
    lo, hi = 0.05, 1.5
    isos = []
    for m in (1, 1.25, 1.5, 2, 3):
        xs = [lo, hi]
        ax.plot(xs, [k0 * m / v for v in xs], color="#2ca02c" if m == 1 else "#999999", lw=1.0 if m == 1 else .7,
                ls="-" if m == 1 else ":", zorder=0)
        isos.append((m, k0 * m))
    fr = sorted(f2, key=lambda c: x[c])
    ax.plot([x[c] for c in fr], [y[c] for c in fr], color="#d62728", lw=1.5, zorder=1)
    for c in d:
        on2, on3 = c in f2, c in f3
        ax.scatter(x[c], y[c], s=75 if on2 else 38, marker="o" if on3 else "s",
                   color="#d62728" if on2 else ("#ff9896" if on3 else "#8c8c8c"),
                   edgecolor="black" if c == top else "none", linewidth=1.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    x0, x1 = min(x.values()) / 1.12, 1.08
    y0, y1 = min(y.values()) / 1.25, max(y.values()) * 1.3
    t = [v for v in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1) if x0 <= v <= x1]
    ax.set_xticks(t, [f"{v:g}" for v in t])
    yt = [v for v in (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1) if y0 <= v <= y1]
    ax.set_yticks(yt, [f"{v:g}" for v in yt])
    ax.minorticks_off()
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("G_D: latency ÷ the worst, geomean")
    ax.set_ylabel("G_E × G_A: energy and area, each ÷ the worst, geomean")
    ax.set_title(title, fontsize=10.5)
    ax.grid(alpha=.25)
    ax._lab = [(c, x[c], y[c], c in f2) for c in d]
    ax._iso = isos
    return f2, f3, top


def place_labels(fig, ax):
    """Point labels with a greedy no-overlap choice of offset; iso-EDAP labels where each line leaves the plot."""
    fig.canvas.draw()
    tr = ax.transData
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    taken = [tuple(tr.transform((px, py))) + (0,) for _, px, py, _ in ax._lab]
    boxes = []
    if ax.get_legend() is not None:                   # a legend drawn before the labels (cross): keep them off it
        boxes.append(tuple(ax.get_legend().get_window_extent(fig.canvas.get_renderer()).extents))
    ax._boxes = boxes                                 # the label boxes, for a legend drawn after them (clear_legend)
    dpi = fig.dpi / 72

    def hit(b):
        bx0, by0, bx1, by1 = b
        if any(not (bx1 < c0 or bx0 > c2 or by1 < c1 or by0 > c3) for c0, c1, c2, c3 in boxes):
            return True
        return any(bx0 - 4 < px < bx1 + 4 and by0 - 4 < py < by1 + 4 for px, py, _ in taken)
    for c, px, py, bold in sorted(ax._lab, key=lambda t: -t[3]):
        X, Y = tr.transform((px, py))
        w, h = (6.1 if bold else 5.6) * len(c) * dpi, 10 * dpi
        for dx, dy in ((6, 4), (6, -13), (-6 - w / dpi, 4), (-6 - w / dpi, -13), (6, 13), (-w / dpi / 2, 9),
                       (-w / dpi / 2, -20)):
            b = (X + dx * dpi, Y + dy * dpi, X + dx * dpi + w, Y + dy * dpi + h)
            if not hit(b):
                break
        boxes.append(b)
        ax.annotate(c, (px, py), textcoords="offset points", xytext=(dx, dy), fontsize=8.5,
                    fontweight="bold" if bold else None)
    for m, k in ax._iso:
        col = "#2ca02c" if m == 1 else "#777777"
        xb = k / (y0 * 1.03)
        if x0 < xb < x1 * .95:
            ax.text(xb, y0 * 1.03, f"{m:g}×", fontsize=8, ha="left", va="bottom", color=col)
            continue
        yr = k / (x1 / 1.01)
        if y0 < yr < y1:
            ax.text(x1 / 1.01, yr, f"{m:g}×", fontsize=8, ha="right", va="bottom", color=col)


LEGEND_LOCS = ("upper right", "lower right", "upper left", "lower left", "center right", "center left", "upper center",
               "lower center")


def clear_legend(fig, ax, loc: str, bbox_to_anchor=None, **kw):
    """The legend at loc; where it would cover a point or a point's label (ax._lab, ax._boxes), at the first place in
    LEGEND_LOCS that covers none, else matplotlib's "best" (a fixed place suits one data set only). It reads the layout
    of the figure's last draw and draws nothing itself: one more draw moves the constrained layout by a fraction of a
    pixel, and a figure whose legend stays put must come out byte-identical."""
    rend = fig.canvas.get_renderer()
    pts = [tuple(ax.transData.transform((px, py))) for _, px, py, _ in ax._lab]
    boxes = getattr(ax, "_boxes", [])
    for k, where in enumerate((loc,) + tuple(w for w in LEGEND_LOCS if w != loc)):
        leg = ax.legend(loc=where, bbox_to_anchor=bbox_to_anchor if k == 0 else None, **kw)
        b = leg.get_window_extent(rend)
        if not (any(b.x0 - 4 < x < b.x1 + 4 and b.y0 - 4 < y < b.y1 + 4 for x, y in pts) or
                any(not (x1 < b.x0 or x0 > b.x1 or y1 < b.y0 or y0 > b.y1) for x0, y0, x1, y1 in boxes)):
            return leg
    return ax.legend(loc="best", **kw)


def pareto(fams: list) -> list:
    fig = plt.figure(figsize=(14, 6.4), constrained_layout=True)
    axs = [fig.add_subplot(1, 2, k + 1) for k in range(len(fams))]
    out = []
    for ax, (ttl, d) in zip(axs, fams):
        out.append((ttl, *panel(ax, d, ttl)))
    for ax in axs:
        place_labels(fig, ax)
    hs = [Line2D([], [], color="#d62728", lw=1.5, marker="o", ms=7, label="Pareto front"),
          Line2D([], [], color="#ff9896", lw=0, marker="o", ms=6, label="3-cost front only"),
          Line2D([], [], color="#8c8c8c", lw=0, marker="s", ms=6, label="dominated"),
          Line2D([], [], color="white", lw=0, marker="o", ms=8, mec="black", mew=1.8, label="EDAP #1"),
          Line2D([], [], color="#2ca02c", lw=1.0, label="equal EDAP to #1"),
          Line2D([], [], color="#999999", lw=.7, ls=":", label="1.25× … 3× its EDAP")]
    clear_legend(fig, axs[0], "upper right", handles=hs, fontsize=8, framealpha=.9)
    fig.suptitle("Crossbar configs per family: G_D against G_E × G_A (each value ÷ the worst on the workload, geomean; "
                 "lower is better)", fontsize=13)
    EDAP.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(EDAP / f"dse_pareto.{ext}", dpi=150)
    plt.close(fig)
    return out


def cross(cr: dict, n_fc: int, n_att: int) -> tuple:
    """EDAP across the families (user 2026-10-16; the plane of v2/work/dse_v1/combined/plot_pareto.py): x = G_EDAP in
    FC, y = G_EDAP in attention per config; a config is better the closer it lies to the origin (d, dse/stage1/rank.py's
    ranking_cross.json). Drawn: arcs of equal distance (the closest config's solid) and the Pareto front; the raw data
    only (no resampling)."""
    cs = {c["config"]: c for c in cr["configs"]}
    pick = cr["configs"][0]
    front = [c for c in cs if cs[c]["front"]]
    lim = 1.08
    fig, ax = plt.subplots(figsize=(7.4, 7.2), constrained_layout=True)
    th = np.linspace(0, np.pi / 2, 200)
    for r in (0.2, 0.4, 0.6, 0.8, 1.0):                                # equal-distance arcs
        ax.plot(r * np.cos(th), r * np.sin(th), color="#9a9a9a", lw=.7, ls=":", zorder=0)
        ax.text(r * np.cos(np.radians(78)), r * np.sin(np.radians(78)), f"d = {r:g}", fontsize=8, color="#777777",
                rotation=-12, ha="center", va="bottom")
    r0 = pick["d"]
    ax.plot(r0 * np.cos(th), r0 * np.sin(th), color="#2ca02c", lw=1.3, zorder=1)
    ax.fill_between(r0 * np.cos(th), 0, r0 * np.sin(th), color="#2ca02c", alpha=.07, zorder=0)
    ax.scatter([0], [0], marker="*", s=200, color="black", zorder=4, clip_on=False)
    ax.annotate("origin", (0, 0), textcoords="offset points", xytext=(10, 8), fontsize=8.5)
    fr = sorted(front, key=lambda c: cs[c]["G_FC"])
    ax.plot([cs[c]["G_FC"] for c in fr], [cs[c]["G_ATT"] for c in fr], color="#d62728", lw=1.4, zorder=1)
    for c, p in cs.items():
        on = c in front
        ax.scatter(p["G_FC"], p["G_ATT"], s=70 if on else 40, color="#d62728" if on else "#7f7f7f", zorder=3,
                   edgecolor="black" if c == pick["config"] else "none", linewidth=1.6)
    ax.set_xlim(-0.02, lim)
    ax.set_ylim(-0.02, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"FC: G_EDAP  (EDAP ÷ the worst, geomean over the {n_fc} FC workloads)")
    ax.set_ylabel(f"attention: G_EDAP  (EDAP ÷ the worst, geomean over the {n_att} workloads)")
    ax.set_title("EDAP across the families, one dot per crossbar config (R × C)\n"
                 "closer to the origin is better; d = distance from the origin\n"
                 f"closest: {pick['config']}, d = {r0:.3f}", fontsize=10.5)
    ax.grid(alpha=.3)
    hs = [Line2D([], [], color="#d62728", lw=1.4, marker="o", ms=7, label="Pareto front"),
          Line2D([], [], color="#7f7f7f", lw=0, marker="o", ms=6, label="dominated"),
          Line2D([], [], color="white", lw=0, marker="o", ms=8, mec="black", mew=1.6, label="closest to the origin"),
          Line2D([], [], color="#2ca02c", lw=1.3, label=f"d = {r0:.3f}: nothing closer"),
          Line2D([], [], color="#9a9a9a", lw=.7, ls=":", label="equal distance d")]
    ax._lab = [(c, p["G_FC"], p["G_ATT"], c in front) for c, p in cs.items()]
    ax._iso = []
    fig.canvas.draw()                                  # the layout, for the legend's place (before the labels)
    clear_legend(fig, ax, "center right", (1.0, 0.5), handles=hs, fontsize=8.5, framealpha=.92)
    place_labels(fig, ax)
    EDAP.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(EDAP / f"dse_cross.{ext}", dpi=160)
    plt.close(fig)
    return front, pick


def la_panel(ax, rows: list, title: str) -> None:
    """One latency vs area panel: each config at (G_A, G_D), the Pareto front in red."""
    front = sorted((c for c in rows if c["front"]), key=lambda c: c["G_A"])
    ax.plot([c["G_A"] for c in front], [c["G_D"] for c in front], color="#d62728", lw=1.4, zorder=1)
    for c in rows:
        ax.scatter(c["G_A"], c["G_D"], s=70 if c["front"] else 40,
                   color="#d62728" if c["front"] else "#7f7f7f", zorder=3)
    lo = min(min(c["G_A"] for c in rows), min(c["G_D"] for c in rows))     # the axes follow the data (2026-10-26)
    lo = max(0.0, int(lo * 10) / 10 - 0.05)
    ax.set_xlim(lo, 1.05)
    ax.set_ylim(lo, 1.05)
    ax.set_aspect("equal")
    ax.set_xlabel("G_A: area ÷ the largest area  (geomean over the workloads)")
    ax.set_ylabel("G_D: latency ÷ the highest latency  (geomean over the workloads)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(alpha=.3)
    ax.annotate("better", xy=(.33, .33), xytext=(.43, .43), fontsize=9, color="#2ca02c",
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2), ha="left", va="bottom")
    ax._lab = [(c["config"], c["G_A"], c["G_D"], c["front"]) for c in rows]
    ax._iso = []


def adp_panel(ax, rows: list, n_fc: int, n_att: int, title: str) -> None:
    """The cross-family panel (user, 2026-10-16): each config at (G_ADP in FC, G_ADP in attention), the front red."""
    front = sorted((c for c in rows if c["front"]), key=lambda c: c["G_FC"])
    ax.plot([c["G_FC"] for c in front], [c["G_ATT"] for c in front], color="#d62728", lw=1.4, zorder=1)
    for c in rows:
        ax.scatter(c["G_FC"], c["G_ATT"], s=70 if c["front"] else 40, color="#d62728" if c["front"] else "#7f7f7f",
                   zorder=3)
    th = np.linspace(0, np.pi / 2, 200)                                # circles of equal distance from the origin
    for r in (0.2, 0.4, 0.6, 0.8, 1.0):
        ax.plot(r * np.cos(th), r * np.sin(th), color="#9a9a9a", lw=.7, ls=":", zorder=0)
        ax.text(r * np.cos(np.radians(84)), r * np.sin(np.radians(84)) + .006, f"d = {r:g}", fontsize=8,
                color="#777777", ha="center", va="bottom")
    best = min(rows, key=lambda c: c["d"])
    r0 = best["d"]
    ax.plot(r0 * np.cos(th), r0 * np.sin(th), color="#2ca02c", lw=1.3, zorder=1)
    ax.fill_between(r0 * np.cos(th), 0, r0 * np.sin(th), color="#2ca02c", alpha=.07, zorder=0)
    ax.scatter([0], [0], marker="*", s=160, color="black", zorder=4, clip_on=False)
    ax.annotate("origin", (0, 0), textcoords="offset points", xytext=(8, 6), fontsize=8.5)
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-0.02, 1.05)
    ax.set_aspect("equal")
    ax.set_xlabel(f"FC: G_ADP  (area × latency ÷ the largest, geomean over the {n_fc} FC workloads)")
    ax.set_ylabel(f"attention: G_ADP  (area × latency ÷ the largest, geomean over the {n_att} workloads)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(alpha=.3)
    ax._lab = [(c["config"], c["G_FC"], c["G_ATT"], c["front"]) for c in rows]
    ax._iso = []
    ax._extra = [Line2D([], [], color="#2ca02c", lw=1.3, label=f"d = {r0:.3f}, the closest ({best['config']})"),
                 Line2D([], [], color="#9a9a9a", lw=.7, ls=":", label="equal distance d from the origin")]


AREA_SPLIT = (("dpe", "DPE tiles", "#0072B2", "white"), ("clb", "CLBs", "#E69F00", "black"),
              ("mem", "memory blocks", "#009E73", "white"))
ENERGY_SPLIT = (("dpe", "DPE passes", "#0072B2", "white"), ("clb", "CLB adds + compares", "#E69F00", "black"),
                ("traffic", "port traffic (block RAM)", "#009E73", "white"),
                ("mem", "memory bytes (block RAM)", "#CC79A7", "white"))


def split_panel(ax, split: dict, front: set, title: str, parts: tuple = AREA_SPLIT, ylabel: str = "share of the area (%)",
                scale: dict | None = None, absent: dict | None = None) -> None:
    """A split per config (user, 2026-10-17; dse/stage1/breakdown.py's area_split / energy_split): stacked bars of the parts,
    configs grouped by R, the front configs' labels in bold. With `scale` (user, 2026-10-27) a bar is as tall as the
    config's value over the lowest config's (the G ratio, the lowest bar 1), each segment is that config's share of
    it, labelled in % of the bar, and the bar's height is written above it; without `scale` every bar is 100 %.
    `absent`: {part: (builds where the part is 0, builds of the family)}, named in the legend."""
    cfgs = [f"{r}x{c}" for r in RS for c in CS if (r, c) in CONFIGS]
    x = np.arange(len(cfgs))
    heights = np.array([scale[c] if scale else 100.0 for c in cfgs])
    top = heights.max()
    bottom = np.zeros(len(cfgs))
    for k, lab, col, tcol in parts:
        share = np.array([split[c][k] for c in cfgs])
        v = share * heights
        if absent and k in absent:
            lab = f"{lab} (0 on {absent[k][0]} of {absent[k][1]} builds)"
        ax.bar(x, v, bottom=bottom, color=col, width=0.72, label=lab, zorder=2)
        for xi, (b, h, s) in enumerate(zip(bottom, v, share)):
            if s >= 0.06 and h >= 0.055 * top:
                ax.text(xi, b + h / 2, f"{100 * s:.0f}", ha="center", va="center", fontsize=8, color=tcol, zorder=3)
        bottom += v
    if scale:
        for xi, h in enumerate(heights):
            ax.text(xi, h + 0.012 * top, f"{h:.2f}×", ha="center", va="bottom", fontsize=8, zorder=3)
    for i in range(1, len(cfgs)):                                      # separators between the R groups
        if cfgs[i].split("x")[0] != cfgs[i - 1].split("x")[0]:
            ax.axvline(i - 0.5, color="#bbbbbb", lw=0.8, zorder=1)
    ax.set_xticks(x, [c.replace("x", "×") for c in cfgs], rotation=45, ha="right", fontsize=8.5)
    for t, c in zip(ax.get_xticklabels(), cfgs):
        if c in front:
            t.set_fontweight("bold")
    ax.set_xlim(-0.6, len(cfgs) - 0.4)
    ax.set_ylim(0, top * 1.09 if scale else 100)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2 if len(parts) > 3 else 3, fontsize=9,
              frameon=False)


def x_lowest(la: dict, fam: str, key: str) -> dict:
    """{config: G over the lowest config's G} of one family's key (G_A, G_E, G_D): the bars' heights."""
    lo = min(c[key] for c in la[fam]["configs"])
    return {c["config"]: c[key] / lo for c in la[fam]["configs"]}


def absent_of(entries: dict, key: str, n: int, absentKey: str = "absent") -> dict:
    """{part: (builds where the part is 0, builds)} over a family's configs, from the splits' absent counts."""
    zero = {}
    for v in entries.values():
        for k, m in v[key][absentKey].items():
            zero[k] = zero.get(k, 0) + m
    return {k: (m, n) for k, m in zero.items()}


STAGE_SPLIT = (("gemm", "GEMM (the projections)", "#0072B2", "white"), ("qk", "QKᵀ (the QK DIMM)", "#56B4E9", "black"),
               ("sm", "softmax (online, with the o-carry)", "#E69F00", "black"), ("pv", "PV (the PV DIMM)", "#009E73", "white"))


def critical_path(cp: dict, fronts: dict, la: dict) -> None:
    """The attention head's latency by stage (user, 2026-10-27; dse/stage1/config_table.py's critical_path.json `summary`):
    per config a bar of its G_D over the lowest config's, split by the four stages' shares of the critical path (the
    geometric mean over the heads, scaled to 100 %; a stage absent from some head's path is 0 there, the legend says
    on how many). Writes dse_critical_path.{png,pdf}."""
    s = cp["summary"]["attention"]
    nheads = len(la["attention"]["workloads"])
    fig, ax = plt.subplots(figsize=(7.6, 6.8), constrained_layout=True)
    split_panel(ax, {c: v["stages"] for c, v in s.items()}, set(fronts["attention"]),
                f"attention head: latency per config, × the lowest config (G_D ratio),\nsplit by the stages of its "
                f"critical path (shares: geometric means over the {nheads} heads)", STAGE_SPLIT,
                "latency, × the lowest config", x_lowest(la, "attention", "G_D"),
                absent_of({c: dict(stages=v) for c, v in s.items()}, "stages", nheads * len(s), "stages_absent")
                if all("stages_absent" in v for v in s.values()) else None)
    for ext in ("png", "pdf"):
        fig.savefig(ADP / f"dse_critical_path.{ext}", dpi=160 if ext == "png" else None)
    plt.close(fig)


def latency_area(la: dict, bd: dict) -> dict:
    """Latency vs area (user, 2026-10-16), from dse/stage1/rank.py's latency_area.json: per family, each config's G_A against
    its G_D; across the families, x = G_ADP in FC, y = G_ADP in attention. Lower-left is better everywhere. Writes
    dse_la.{png,pdf} (three panels) and dse_la_fc.png, dse_la_attention.png, dse_adp_cross.png (one panel each, for
    the results page)."""
    nfc, nat = len(la["fc"]["workloads"]), len(la["attention"]["workloads"])
    t_fc, t_at = f"(a) FC: latency vs area  ({nfc} workloads)", f"(b) attention head: latency vs area  ({nat} workloads)"
    t_x = "(c) across the families: area-delay product, FC on x, attention on y;\ncircles = equal distance d from the origin"
    hs = [Line2D([], [], color="#d62728", lw=1.4, marker="o", ms=7, label="Pareto front"),
          Line2D([], [], color="#7f7f7f", lw=0, marker="o", ms=6, label="dominated")]
    draw = [("fc", lambda ax: la_panel(ax, la["fc"]["configs"], t_fc), "dse_la_fc", "upper right"),
            ("attention", lambda ax: la_panel(ax, la["attention"]["configs"], t_at), "dse_la_attention", "lower right"),
            ("cross", lambda ax: adp_panel(ax, la["adp"]["cross"]["configs"], nfc, nat, t_x), "dse_adp_cross",
             "lower right")]                             # legends where no point lies
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.9), constrained_layout=True)
    for ax, (_, fn, _, _) in zip(axs, draw):
        fn(ax)
    for ax in axs:
        place_labels(fig, ax)
    clear_legend(fig, axs[0], "upper right", handles=hs, fontsize=9, framealpha=.9)
    clear_legend(fig, axs[2], "lower right", handles=hs + axs[2]._extra, fontsize=8.5, framealpha=.92)
    fig.suptitle("Crossbar configs (R × C): score = the config's value ÷ the worst config's value on the workload "
                 "(1 = worst, lower is better); G = geomean over the workloads", fontsize=12.5)
    ADP.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(ADP / f"dse_la.{ext}", dpi=150)
    plt.close(fig)
    name = {"fc": "FC", "attention": "attention head"}
    # the per-family figures (user, 2026-10-17): (a) the Pareto front, (b) the area split, (c) the energy split; the
    # bars x the lowest config, the shares geometric means over the shapes (user, 2026-10-27)
    for fam, fn, stem, loc in draw:
        if fam == "cross":
            fig, ax = plt.subplots(figsize=(6.8, 7.0), constrained_layout=True)
            fn(ax)
        else:
            fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(20.4, 7.0), constrained_layout=True,
                                             gridspec_kw=dict(width_ratios=[1.08, 1, 1]))
            n = nfc if fam == "fc" else nat
            la_panel(ax, la[fam]["configs"], f"(a) {name[fam]}: latency vs area  ({n} workloads)")
            front = {c["config"] for c in la[fam]["configs"] if c["front"]}
            how = f"shares: geometric means over the {n} shapes"
            nb = n * len(bd[fam])
            split_panel(bx, {c: v["area_split"] for c, v in bd[fam].items()}, front,
                        f"(b) {name[fam]}: area per config, × the lowest config\n(G_A ratio, split by part; {how})",
                        AREA_SPLIT, "area, × the lowest config", x_lowest(la, fam, "G_A"),
                        absent_of(bd[fam], "area_split", nb))
            split_panel(cx, {c: v["energy_split"] for c, v in bd[fam].items()}, front,
                        f"(c) {name[fam]}: energy per config, × the lowest config\n(G_E ratio, split by part; {how})",
                        ENERGY_SPLIT, "energy, × the lowest config", x_lowest(la, fam, "G_E"),
                        absent_of(bd[fam], "energy_split", nb))
        place_labels(fig, ax)
        clear_legend(fig, ax, loc, handles=hs + getattr(ax, "_extra", []), fontsize=8.5, framealpha=.92)
        fig.savefig(ADP / f"{stem}.png", dpi=160)
        plt.close(fig)
    return dict(fc=[c["config"] for c in la["fc"]["configs"] if c["front"]],
                attention=[c["config"] for c in la["attention"]["configs"] if c["front"]],
                adp_cross=[c["config"] for c in la["adp"]["cross"]["configs"] if c["front"]])


def main() -> None:
    la = json.loads((ADP / "latency_area.json").read_text())
    fronts = latency_area(la, json.loads((RESULTS / "breakdown.json").read_text()))
    print(f"wrote {ADP / 'dse_la.png'} and .pdf, dse_la_fc.png, dse_la_attention.png, dse_adp_cross.png | fronts {fronts}")
    cp = RESULTS / "critical_path.json"               # dse/stage1/config_table.py's; a projection folder has none
    if cp.exists():
        critical_path(json.loads(cp.read_text()), fronts, la)
        print(f"wrote {ADP / 'dse_critical_path.png'} and .pdf")
    else:
        print(f"no {cp}: no critical-path figure")
    res = {name: json.loads((EDAP / f"ranking_{name}.json").read_text()) for name in ("fc", "attention")}
    cr = json.loads((EDAP / "ranking_cross.json").read_text())
    front, pick = cross(cr, len(res["fc"]["workloads"]), len(res["attention"]["workloads"]))
    print(f"wrote {EDAP / 'dse_cross.png'} and .pdf | front {sorted(front)} | closest {pick['config']} d {pick['d']:.3f}")
    for name in ("fc", "attention"):
        figure(res[name], name, *NOTES[name])
        print(f"wrote {EDAP / f'dse_{name}.png'} and .pdf")
    out = pareto([(f"(a) FC  ({len(res['fc']['workloads'])} workloads)", load(res["fc"])),
                  (f"(b) attention head  ({len(res['attention']['workloads'])} workloads)", load(res["attention"]))])
    print(f"wrote {EDAP / 'dse_pareto.png'} and .pdf")
    for ttl, f2, f3, top in out:
        print(ttl, "| front", sorted(f2), "| 3-cost front", sorted(f3), "| #1", top)


if __name__ == "__main__":
    main()
