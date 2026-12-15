#!/usr/bin/env python3
"""test_acam_dt.py: the tests of dsp_study/acam_dt.py (exp.md D42): the Gray code, the intervals of a tree at their
limits, params.txt, the ideal code, and the archive of the user (the trees give each training code; on a dense grid they
differ from the ideal code by 1 LSB at most). Run: python3 dsp_study/tb/test_acam_dt.py"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
import acam_dt as ad  # noqa: E402

LAYER = "bert.encoder.layer.0.attention.self.matmul1.acam_exp"
NEEDS_DATA = {"t_params", "t_the_archive_of_the_user", "t_report"}   # read local/dsp_study/ (not in git)


def t_gray_decode():
    b = np.arange(256)
    assert np.array_equal(ad.gray_decode(b ^ (b >> 1)), b)                         # each 8-bit code, both ways
    assert ad.gray_decode([0b10000000, 0b10000001, 0b00101011, 0]).tolist() == [255, 254, 50, 0]
    b = np.arange(1 << 12)
    assert np.array_equal(ad.gray_decode(b ^ (b >> 1), 12), b)                     # more than 8 bits


def t_acam_intervals_at_their_limits():
    trees = [np.array([[0.0, 1.0], [2.0, np.nan]]), np.array([[np.nan, -5.0]])]   # bit 0: (0, 1) and (2, inf); bit 1: x < -5
    x = np.array([-10, -5, -1, 0, 0.5, 1, 1.5, 2, 2.5, 1e9, np.inf])
    g = np.array([2, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0])                                 # lo and hi are out (fuse.py: lo < x < hi)
    assert ad.acam(x, trees).tolist() == ad.gray_decode(g, 2).tolist() == [3, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0]
    assert ad.acam(np.array([[0.5, 3.0]]), trees).shape == (1, 2)                   # any shape of x
    assert ad.acam(np.nan, trees) == 0                                              # nan is in no interval


def t_params():
    p = ad.params(ad.PARAMS, LAYER)
    assert p == dict(func="exp", s=0.17150816321372986, z=-2.0690866222139448e-05, lo=3.5486525575834094e-06,
                     hi=43.734580993652344, bits=8, sign="pos")
    assert open(ad.PARAMS).readlines()[5].split()[0] == LAYER                       # line 6, as the user said
    assert math.isclose((p["hi"] - p["lo"]) / 255, p["s"], rel_tol=1e-6)            # s spans the range in 255 steps
    assert ad.params(ad.PARAMS, "no.such.layer") is None


def t_ideal():
    p = dict(s=0.5, z=0.0, bits=8)
    x = np.log([1e-9, 0.24, 0.26, 1.0, 127.4, 127.6, 1e6])
    assert ad.ideal(x, p).tolist() == [0, 0, 1, 2, 255, 255, 255]                  # rounding and the two limits
    x = np.log([0.25, 0.75, 1.25])                                                  # half an LSB: up (floor(v + 0.5)), not to even
    assert ad.ideal(x, p).tolist() == [1, 2, 3]
    assert ad.ideal(np.log(1.0), dict(s=0.5, z=-2.4, bits=8)) == 0                  # a real zero point: floor(2 - 2.4 + 0.5) = 0


def t_the_archive_of_the_user():
    layer, trees, x, q = ad.load(ad.ZIP)
    p = ad.params(ad.PARAMS, layer)
    assert layer == LAYER and [len(t) for t in trees] == [64, 32, 16, 8, 4, 2, 1, 1]
    assert x.size == 5000 and np.all(np.diff(x) > 0) and np.all(np.diff(q) >= 0) and q[0] == 0 and q[-1] == 255
    assert np.array_equal(ad.acam(x, trees), q)                                    # each training code
    assert np.array_equal(q, ad.ideal(x, p))                                        # the training codes are round(e^x / s)
    xg = np.linspace(x.min(), x.max(), 200001)
    d = ad.acam(xg, trees) - ad.ideal(xg, p)
    assert np.abs(d).max() == 1 and np.mean(d == 0) > 0.98                          # 1 LSB at the most, near the steps
    assert ad.acam(x.max() + 10, trees) == 255 and ad.acam(x.min() - 10, trees) == 0


def t_report():
    text = ad.report(points=10001)
    assert "128 ACAM rows" in text and "the trees give the training code at 5000 of them" in text
    assert "largest |y - e^x|" in text and "ideal 8-bit code" in text


if __name__ == "__main__":
    fails = 0
    have_data = ad.ZIP.exists() and ad.PARAMS.exists()
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("t_")):
        if name in NEEDS_DATA and not have_data:
            print(f"SKIP {name}: no ACAM data in {ad.DATA}")
            continue
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
