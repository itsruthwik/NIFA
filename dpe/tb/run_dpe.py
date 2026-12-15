#!/usr/bin/env python3
"""run_dpe.py — the `dpe` behavior model (dpe/rtl/dpe_nldpe.v) against the block model (dpe/utils/nldpe.py).

Every case runs dpe/tb/tb_dpe.v under iverilog and passes when the testbench finishes without an error and every logged
event and drained plane equals the model's: the pass events of nldpe.pass_events (plus MSB_SA_Ready's fall = load_start
+ P and its rise = the next ready cycle, shift_add_done = msb_fire + 1, dpe_done = drain_end + 1) and the drained window
of nldpe.pass_values (the columns past COLS_USED drain as zero). The cases: 64 x 64 and 16 x 40 at P = 8, and 64 x 64 at
P = 4 (the low P bits of the int8 forms on P-bit inputs and weights; the RTL needs P >= 2), each in every mode, full and
partial extents, with the rows past ROWS_USED nonzero; passes back to back and offered late; random values with the int8
extremes and an all-zero pass.
Then the mutants (red first): a planted fault in a copy of the RTL (the LOG form, the ROWS_USED and COLS_USED masks,
MSB_SA_Ready's fall and rise) must fail its case.

Usage: python3 dpe/tb/run_dpe.py [--work DIR] [--only SUBSTR] [--no-mutants]
       (default work: work/dpe_tb; needs iverilog)
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))                       # the repository root: imports are package paths
from dpe.utils import nldpe  # noqa: E402

RTL = ROOT / "dpe" / "rtl" / "dpe_nldpe.v"
TB = HERE / "tb_dpe.v"
EV_RE = re.compile(r"^EV (\d+) (\d+) (\w+)$", re.M)
OUT_RE = re.compile(r"^OUT (\d+) (\d+) ([0-9a-fA-Fxz]+)$", re.M)
# (name, R, C, P, ROWS_USED, COLS_USED); every mode runs on each
CONFIGS = [("64x64_p8", 64, 64, 8, 64, 64), ("16x40_p8_extent", 16, 40, 8, 11, 25), ("64x64_p4", 64, 64, 4, 50, 64)]
OFFERS = [0, 0, 0, 37, 38, 120]                     # three back to back, one late, one early (waits), one long after
# a planted fault in the RTL, as its (old, new) edits, and the case it must fail
MUTANTS = {
    "LOG form y": ([("LOG: y8[c3] = acc[c3][7:0] - 8'd1;", "LOG: y8[c3] = acc[c3][7:0];")], "64x64_p8_LOG"),
    "ROWS_USED ignored": ([("(r1 < RU) ? data_in[r1] : 1'b0", "data_in[r1]"),         # both masks of the rows
                           ("for (r2 = 0; r2 < RU; r2 = r2 + 1)", "for (r2 = 0; r2 < R; r2 = r2 + 1)")],
                          "16x40_p8_extent_REGULAR"),
    "COLS_USED ignored": ([("(c4 < CU) ? y8[c4] : 8'd0", "y8[c4]")], "16x40_p8_extent_REGULAR"),
    "busy one plane in": ([("if (w_buf_en && ld_cnt == P - 1) MSB_SA_Ready <= 1'b0;",
                            "if (w_buf_en && ld_cnt == 1) MSB_SA_Ready <= 1'b0;")], "64x64_p8_REGULAR"),
    "ready at dpe_done": ([("if (acam_fire) MSB_SA_Ready <= 1'b1;", "if (dpe_done) MSB_SA_Ready <= 1'b1;")],
                          "64x64_p8_REGULAR"),
}


def stimulus(R: int, C: int, P: int, M: int, rng) -> tuple:
    """Weights [R, C] and inputs [M, R] of P-bit signed values: random, with the extremes in pass 0 and row 0, and an
    all-zero pass 1."""
    lo, hi = -(1 << (P - 1)), (1 << (P - 1)) - 1
    W = rng.integers(lo, hi + 1, size=(R, C))
    W[0, :] = lo
    W[1, 0], W[2, 1] = hi, 0
    X = rng.integers(lo, hi + 1, size=(M, R))
    X[0, ::2], X[0, 1::2] = lo, hi
    X[1] = 0
    return W, X


def expected(W, X, mode: str, P: int, RU: int, CU: int) -> tuple:
    """The model's lines: {(m, event): cycle} and the drained planes {(m, b): C-bit word}."""
    R, C = W.shape
    events, ready, free = {}, 0, 0
    planes = {}
    for m, t in enumerate(OFFERS[:len(X)]):
        e, ready, free = nldpe.pass_events(t, ready, free, P)
        e = dict(e, busy=e["load_start"] + P, ready=ready, shift_add_done=e["msb_fire"] + 1,
                 dpe_done=e["drain_end"] + 1)
        events.update({(m, k): v for k, v in e.items()})
        _, _, window = nldpe.pass_values(W[None], X[m][None], mode, RU, CU)
        drained = np.zeros(C, dtype=np.int64)
        drained[:CU] = window[0].view(np.uint8) & ((1 << P) - 1)            # the low P bits of the form
        for b in range(P):
            planes[(m, b)] = sum(int((drained[c] >> b) & 1) << c for c in range(C))
    return events, planes


def write_case(d: Path, W, X, P: int) -> None:
    d.mkdir(parents=True, exist_ok=True)
    mask = (1 << P) - 1
    (d / "w.mem").write_text("".join(f"{int(w) & mask:x}\n" for w in W.reshape(-1)))
    lines = []
    for x in X:
        bits = x.astype(np.int64) & mask
        lines += [f"{sum(int((bits[r] >> b) & 1) << r for r in range(len(x))):x}\n" for b in range(P)]
    (d / "x.mem").write_text("".join(lines))
    (d / "offers.txt").write_text("".join(f"{t}\n" for t in OFFERS[:len(X)]))


def compile_tb(rtl: Path, R: int, C: int, P: int, RU: int, CU: int, out: Path) -> Path:
    vvp = out / f"tb_{R}x{C}_p{P}_ru{RU}_cu{CU}.vvp"
    defines = dict(R_TB=R, C_TB=C, P_TB=P, RU_TB=RU, CU_TB=CU)
    cmd = ["iverilog", "-g2005", "-o", str(vvp), *[f"-D{k}={v}" for k, v in defines.items()], "-s", "tb_dpe",
           str(TB), str(rtl)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or re.search(r"\b(Padding|Pruning)\b", r.stderr):
        raise RuntimeError(f"iverilog failed: {r.stderr.strip()[:1500]}")
    return vvp


def run_case(name: str, cfg: tuple, mode: str, work: Path, rtl: Path = RTL) -> list:
    """Problems of one case (empty = pass)."""
    _, R, C, P, RU, CU = cfg
    rng = np.random.default_rng(sum(map(ord, name)))
    W, X = stimulus(R, C, P, len(OFFERS), rng)
    d = work / name
    write_case(d, W, X, P)
    vvp = compile_tb(rtl, R, C, P, RU, CU, d)
    r = subprocess.run(["vvp", "-n", str(vvp), f"+VDIR={d}", f"+M={len(X)}", f"+MODE={nldpe.MODES[mode]}"],
                       capture_output=True, text=True, timeout=600)
    (d / "tb.log").write_text(r.stdout + r.stderr)
    problems = [ln for ln in r.stdout.splitlines() if "ERROR" in ln]
    if "[tb_dpe] DONE" not in r.stdout:
        problems.append("the testbench did not finish")
    want_ev, want_out = expected(W, X, mode, P, RU, CU)
    got_ev = {}
    for t, m, k in EV_RE.findall(r.stdout):
        if (int(m), k) in got_ev:
            problems.append(f"pass {m} {k} twice")
        got_ev[(int(m), k)] = int(t)
    got_out = {(int(m), int(b)): int(h, 16) if re.fullmatch(r"[0-9a-fA-F]+", h) else h
               for m, b, h in OUT_RE.findall(r.stdout)}
    for key in sorted(set(want_ev) | set(got_ev)):
        if want_ev.get(key) != got_ev.get(key):
            problems.append(f"pass {key[0]} {key[1]}: rtl {got_ev.get(key)}, model {want_ev.get(key)}")
    for key in sorted(set(want_out) | set(got_out)):
        if want_out.get(key) != got_out.get(key):
            problems.append(f"pass {key[0]} plane {key[1]}: rtl {got_out.get(key)}, model {want_out.get(key)}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default=str(ROOT / "work" / "dpe_tb"))
    ap.add_argument("--only", default="")
    ap.add_argument("--no-mutants", action="store_true")
    a = ap.parse_args()
    if shutil.which("iverilog") is None:
        print("run_dpe: iverilog not found on PATH")
        return 1
    work = Path(a.work)
    cases = [(f"{cfg[0]}_{mode}", cfg, mode) for cfg in CONFIGS for mode in nldpe.MODES if a.only in f"{cfg[0]}_{mode}"]
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda c: (c[0], run_case(c[0], c[1], c[2], work)), cases))
    fails = 0
    for name, problems in results:
        print(f"  {name:28s} {'PASS' if not problems else 'FAIL'}" + "".join(f"\n      {p}" for p in problems[:6]))
        fails += bool(problems)
    if not a.no_mutants:
        byName = {name: (cfg, mode) for name, cfg, mode in
                  ((f"{cfg[0]}_{mode}", cfg, mode) for cfg in CONFIGS for mode in nldpe.MODES)}
        source = RTL.read_text()
        for label, (edits, case) in MUTANTS.items():
            mutated = source
            for old, new in edits:
                assert mutated.count(old) == 1, f"mutant {label!r}: {old!r} is not in the RTL once"
                mutated = mutated.replace(old, new)
            m = work / "mutants" / re.sub(r"\W+", "_", label)
            m.mkdir(parents=True, exist_ok=True)
            (m / "dpe_nldpe.v").write_text(mutated)
            caught = bool(run_case(case, *byName[case], m, rtl=m / "dpe_nldpe.v"))
            print(f"  mutant {label:21s} {'caught' if caught else 'MISSED'} by {case}")
            fails += not caught
    print(f"run_dpe: {'ALL PASS' if not fails else f'{fails} FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
