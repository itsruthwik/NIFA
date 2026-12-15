#!/usr/bin/env python3
"""acam_dt.py: the error of an ACAM EXP made of decision trees against numpy exp (exp.md D42).
The archive <layer>.zip has one tree for each output bit, dt_bit_k.npy: the intervals (lo, hi) of the input x where
bit k of the Gray code is 1 (one ACAM row for each interval; nan is no limit), and train_data.txt (x and its code).
params.txt gives the output of the layer: y = s (q - z) for the code q. The rules are those of the open-source flow
HewlettPackard/nl-dpe, TCAD/tree/tree.py (training) and TCAD/models/utils/fuse.py, class ACAM (the ACAM model).
  python3 dsp_study/acam_dt.py [--zip FILE] [--params FILE] [--points 1000001]"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
DATA = STUDY.parent / "local" / "dsp_study"                     # not in git: local/ is ignored (BERT-Large ACAM data)
ZIP = DATA / "bert.encoder.layer.0.attention.self.matmul1.acam_exp.zip"
PARAMS = DATA / "params.txt"


def params(path, layer):
    """The line of `layer` in params.txt: the function, the scale s, the zero point z, the smallest and the largest
    output, the bits and the sign mode."""
    for line in open(path):
        f = line.split()
        if f and f[0] == layer:
            return dict(func=f[1], s=float(f[2]), z=float(f[3]), lo=float(f[4]), hi=float(f[5]), bits=int(f[6]), sign=f[7])


def gray_decode(g, bits=8):
    """The binary code of a Gray code."""
    b, k = np.array(g, dtype=np.int64), 1
    while k < bits:
        b ^= b >> k
        k <<= 1
    return b


def load(path):
    """The trees of the archive (the intervals of bit 0, 1, ...) and its training data: x and the binary code."""
    layer = Path(path).stem
    with zipfile.ZipFile(path) as zf:
        names, trees = set(zf.namelist()), []
        while f"{layer}/dt_bit_{len(trees)}.npy" in names:
            trees.append(np.load(io.BytesIO(zf.read(f"{layer}/dt_bit_{len(trees)}.npy")), allow_pickle=False))
        rows = [line.split() for line in zf.read(f"{layer}/train_data.txt").decode().splitlines() if line.strip()]
    x = np.array([float(a) for a, _ in rows])
    return layer, trees, x, gray_decode([int(b, 2) for _, b in rows], len(trees))


def acam(x, trees):
    """The code of each input x: bit k of the Gray code is 1 where lo < x < hi in a row of tree k (fuse.py, ACAM)."""
    x, g = np.asarray(x, dtype=np.float64), 0
    for k, iv in enumerate(trees):
        lo, hi = np.nan_to_num(iv[:, 0], nan=-np.inf), np.nan_to_num(iv[:, 1], nan=np.inf)
        g = g | (((x[..., None] > lo) & (x[..., None] < hi)).any(-1).astype(np.int64) << k)
    return gray_decode(g, len(trees))


def ideal(x, p):
    """The ideal code of exp, the rule of the training data (tree.py, quant): floor(e^x / s + z + 0.5) in float32, in
    the range of the bits."""
    q = np.floor(np.exp(x).astype(np.float32) / np.float32(p["s"]) + np.float32(p["z"]) + np.float32(0.5))
    return np.clip(q, 0, (1 << p["bits"]) - 1).astype(np.int64)


def report(zip_path=ZIP, params_path=PARAMS, points=1_000_001):
    layer, trees, xt, qt = load(zip_path)
    p = params(params_path, layer)
    s, z = p["s"], p["z"]
    x = np.linspace(xt.min(), xt.max(), points)
    e = np.exp(x)
    q, qi = acam(x, trees), ideal(x, p)
    out = [f"{layer}: {p['func']}, {p['bits']} bits, y = {s:.6g} (q - {z:.3g}), y from {p['lo']:.3g} to {p['hi']:.4g}",
           f"{len(trees)} trees (Gray code), {sum(len(t) for t in trees)} ACAM rows; intervals of bit 0 to "
           f"{len(trees) - 1}: {' '.join(str(len(t)) for t in trees)}",
           f"training data: {xt.size} points, x from {xt.min():.4f} to {xt.max():.4f}; the trees give the training code at "
           f"{np.sum(acam(xt, trees) == qt)} of them",
           f"\n{points:,} points of x from {x[0]:.4f} to {x[-1]:.4f} (e^x from {e[0]:.3g} to {e[-1]:.4g}); one LSB of y = {s:.4f}",
           f"{'':<38} {'ACAM trees':>18} {'ideal 8-bit code':>18}"]
    for name, f in (("largest |y - e^x|", lambda d, m: np.abs(d).max()), ("RMS of y - e^x", lambda d, m: np.sqrt(np.mean(d ** 2))),
                    ("largest |y - e^x| / e^x, where e^x >= 1", lambda d, m: (np.abs(d)[m] / e[m]).max())):
        cells = []
        for code in (q, qi):
            v = f(s * (code - z) - e, e >= 1)
            cells.append(f"{100 * v:.2f} %" if "/" in name else f"{v:.4f} ({v / s:.2f} LSB)")
        out.append(f"{name:<38} {cells[0]:>18} {cells[1]:>18}")
    d = q - qi
    out += [f"\nthe code of the trees = the ideal code at {100 * np.mean(d == 0):.2f} % of the points; elsewhere it differs by "
            f"{np.abs(d[d != 0]).min() if d.any() else 0} to {np.abs(d).max()} LSB",
            f"above x = {xt.max():.4f} the code stays at {acam(xt.max() + 1, trees)} (y = {s * (acam(xt.max() + 1, trees) - z):.4g}); "
            f"below x = {xt.min():.4f} it is {acam(xt.min() - 1, trees)}"]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", type=Path, default=ZIP)
    ap.add_argument("--params", type=Path, default=PARAMS)
    ap.add_argument("--points", type=int, default=1_000_001)
    a = ap.parse_args(argv)
    print(report(a.zip, a.params, a.points))
    return 0


if __name__ == "__main__":
    sys.exit(main())
