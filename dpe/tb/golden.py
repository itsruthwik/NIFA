#!/usr/bin/env python3
"""golden.py — the golden model of the `dpe` block (dpe/rtl/nldpe.v, dpe/spec/xbar.md): its values and its timing.
dpe/tb/run_dpe.py checks the RTL against it. Pure functions, no state; the simulators keep their own model of the
block (sim/nldpe.py).

Values (spec §4): the exact MAC (compute_y), trunc8 and the four ACAM forms (acam_transform), integer arithmetic, no
rounding; a pass at its extent (pass_values: rows >= rows_used read as zero, the drained window is the first cols_used
output bytes). Conventions:
W int8 [R, C] stationary weights, x int8 [R] per pass, y int32 [C] exact (|y| <= R 2^14); the ACAM output one int8
byte per column; modes 0..3 = nl_dpe_control[1:0].

Timing (spec §5): one burst of P planes, LSB first; each plane fires the cycle after it arrives; the ACAM fires the
cycle after the MSB plane; P drain planes follow; the next burst may start the cycle after the ACAM. A pass alone takes
2P + 2 cycles, back-to-back passes start every P + 2, at any size and extent.

Self-test: python3 dpe/tb/golden.py
"""
from __future__ import annotations

import numpy as np

P = 8               # PRECISION: bits per input and output element (the RTL's default)

# ---------------------------------------------------------------------------------------------------------------------
# Function
# ---------------------------------------------------------------------------------------------------------------------
MODE_REGULAR = 0     # nl_dpe_control = 2'b00
MODE_ACTIVATION = 1  # nl_dpe_control = 2'b01
MODE_EXP = 2         # nl_dpe_control = 2'b10  (integer EXP, P24)
MODE_LOG = 3         # nl_dpe_control = 2'b11  (integer LOG, P24)
MODES = {"REGULAR": MODE_REGULAR, "ACTIVATION": MODE_ACTIVATION, "EXP": MODE_EXP, "LOG": MODE_LOG}
MAX_ROWS = 2 ** 17 - 1                              # |y| <= R 2^14 <= 2^31 - 1: compute_y's int32 is exact


def compute_y(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """§6 F1/F2 — exact integer MAC.

    W : int8 [R, C]; X : int8 [M, R]. Returns y : int32 [M, C] with

        y[m, c] = Σ_r W[r, c] · x[m, r]        (exact, int64 intermediate)

    F2's bit-serial partial-shift structure
        y = Σ_{b=0..P-2} 2^b·s_b  −  2^(P-1)·s_{P-1}
    is mathematically identical to this direct sum because integer arithmetic
    is exact (P22): no rounding, no order dependence.
    """
    W64 = np.asarray(W, dtype=np.int64)
    X64 = np.asarray(X, dtype=np.int64)
    assert W64.ndim == 2, "W must be [R, C]"
    assert X64.ndim == 2 and X64.shape[1] == W64.shape[0], "X must be [M, R]"
    return (X64 @ W64).astype(np.int32)


def trunc8(z: np.ndarray) -> np.ndarray:
    """§6 F3 — ACAM output rule (P16): clamp to int32, keep the low byte.

    z : integer array. Truncation toward zero is the identity for integers;
    the value is clamped to [-2^31, 2^31-1] and the low byte is reinterpreted
    as signed int8 (two's-complement wrap — no saturation at 8 bits).
    """
    t = np.asarray(z, dtype=np.int64)
    t = np.clip(t, -(2**31), 2**31 - 1)
    return (t & 0xFF).astype(np.uint8).view(np.int8)


def acam_transform(y: np.ndarray, mode: int) -> np.ndarray:
    """§6 F3 — ACAM stage: int32 in, int8 out (T2), 1 cycle, parallel.

    All modes: integer functional form first, then `trunc8` (P16/P24).

        mode 0 REGULAR    : f(v) = v
        mode 1 ACTIVATION : f(v) = relu(v) = v if v > 0 else 0
        mode 2 EXP        : f(v) = 1 + v + floor(v²/2)   (exact wide intermediate)
        mode 3 LOG        : f(v) = v - 1

    y : int32 array [.., C]. Returns int8 array, same shape. Raises ValueError
    for mode not in {0, 1, 2, 3}.

    EXP note: v² >= 0, so floor(v²/2) = truncation; only `v mod 512` affects
    the output byte after trunc8.
    """
    y = np.asarray(y)
    if mode == MODE_REGULAR:
        return trunc8(y)
    if mode == MODE_ACTIVATION:
        return trunc8(np.maximum(y, 0))
    if mode == MODE_EXP:
        y64 = y.astype(np.int64)
        return trunc8(1 + y64 + (y64 * y64) // 2)
    if mode == MODE_LOG:
        return trunc8(y - 1)
    if mode not in (MODE_REGULAR, MODE_ACTIVATION, MODE_EXP, MODE_LOG):
        raise ValueError(f"invalid ACAM mode: {mode}")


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


def pass_events(t_ready, ready_at, out_free, P: int = P) -> tuple:
    """One pass offered at t_ready on a crossbar whose next burst may start at ready_at (0 before its first pass) and
    whose output register is free from out_free (0 before its first pass). Returns (events, ready_at, out_free): the
    pass's events (spec §5 names) and the crossbar's state after it."""
    load_start = max(t_ready, ready_at)
    compute_start = load_start + FIRE_LAT
    msb_fire = compute_start + P - 1
    acam_done = max(msb_fire + ACAM_LAT, out_free)        # never binds under the burst rule (spec §4)
    next_ready = acam_done + RDY_LAT
    drain_start = acam_done + DRAIN_LAT
    drain_end = acam_done + P
    next_out_free = drain_end + 1
    events = dict(load_start=load_start, load_end=load_start + P - 1, compute_start=compute_start, msb_fire=msb_fire,
                  acam_done=acam_done, drain_start=drain_start, drain_end=drain_end)
    return events, next_ready, next_out_free


# ---------------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------------
def _self_test_values() -> None:
    """The value functions: the exact MAC against the bit-serial sum, trunc8, the forms, the identity passes."""
    rng = np.random.default_rng(0)
    R, C, M = 8, 16, 3  # small shapes; math is size-independent

    # ── Independent structural F2 reference (per-slice partial-shift, P22) ──
    def f2_ref(W: np.ndarray, X: np.ndarray) -> np.ndarray:
        rw, cw = W.shape
        out = np.zeros((X.shape[0], cw), dtype=np.int64)
        for m in range(X.shape[0]):
            for c in range(cw):
                y = 0
                for b in range(8):
                    s = 0
                    for r in range(rw):
                        if (int(X[m, r]) >> b) & 1:
                            s += int(W[r, c])
                    y += s << b if b < 7 else -(s << b)   # MSB subtract (P2)
                out[m, c] = y
        return out.astype(np.int32)

    # ── int8 weights: both signs, a zero row, signed extremes ──
    W = rng.integers(-128, 128, size=(R, C), dtype=np.int8)
    W[0, :] = 0
    W[1, 0] = -128
    W[1, 1] = 127
    X = rng.integers(-128, 128, size=(M, R), dtype=np.int8)

    # I7 identity check: y = x exactly.
    I = np.eye(R, dtype=np.int8)
    y_id = compute_y(I, X)
    assert y_id.shape == (M, R) and y_id.dtype == np.int32, f"shape:{y_id.shape}, type:{y_id.dtype}"
    assert (y_id == X.astype(np.int32)).all(), "identity-weight MAC failed"

    # F2 bit-exact vs the explicit structural reference.
    y = compute_y(W, X)
    assert y.dtype == np.int32
    assert np.array_equal(y, f2_ref(W, X)), "F2 structural mismatch"

    # ── F3 trunc8: low byte, no 8-bit saturation; int32 clamp boundary ──
    z = np.array([130, -130, 3, -3], dtype=np.int64)
    assert trunc8(z).dtype == np.int8
    assert (trunc8(z) == np.array([-126, 126, 3, -3], dtype=np.int8)).all()
    # clamp: 2^31 -> 2^31-1 -> 0xFF -> -1 ; -2^31 -> 0x00 -> 0
    assert trunc8(np.array([2**31], dtype=np.int64))[0] == -1
    assert trunc8(np.array([-(2**31)], dtype=np.int64))[0] == 0

    # ── F3 modes (integer form first, trunc8 last; int8 out) ──
    t = np.array([[130, -130, 3, -3]], dtype=np.int64)
    assert (acam_transform(t, MODE_REGULAR)
            == np.array([[-126, 126, 3, -3]], dtype=np.int8)).all()

    t2 = np.array([[-3, 0, 2, 0]], dtype=np.int64)
    assert (acam_transform(t2, MODE_ACTIVATION)
            == np.array([[0, 0, 2, 0]], dtype=np.int8)).all()

    # EXP: 1 + v + v^2/2 ; v=2048 -> 2099201 -> low byte 1 ; v=0,-1 -> 1,0
    te = np.array([[0, 1, -1, 2048]], dtype=np.int64)
    assert (acam_transform(te, MODE_EXP)
            == np.array([[1, 2, 0, 1]], dtype=np.int8)).all()
    # EXP clamp path: huge v -> clamp to int32 max -> low byte 0xFF -> -1
    big = np.array([1 << 24], dtype=np.int64)
    assert acam_transform(big, MODE_EXP)[0] == -1

    # LOG: v - 1
    tl = np.array([[1, 3, -1, 2]], dtype=np.int64)
    assert (acam_transform(tl, MODE_LOG)
            == np.array([[0, 2, -2, 1]], dtype=np.int8)).all()

    # Invalid mode codes are a programming error.
    for bad in (-1, 4):
        try:
            acam_transform(t, bad)
            raise AssertionError(f"mode {bad} should raise ValueError")
        except ValueError:
            pass



def _self_test() -> None:
    _self_test_values()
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
    print("golden self-test: ALL PASS")


if __name__ == "__main__":
    _self_test()
