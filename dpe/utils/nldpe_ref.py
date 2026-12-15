#!/usr/bin/env python3
"""nldpe_ref.py — the NumPy value reference of one `dpe` pass (dpe/spec/xbar.md §1): plain math, no state, no time.

Integer arithmetic is exact: no rounding and no summation-order contract, so any correct integer evaluation of the
hardware's bit-serial sum is bit-identical to `compute_y`.

Conventions
-----------
* W : np.int8 [R, C], the stationary weights; X : np.int8 [M, R], one input vector per pass.
* y : np.int32 [M, C], the exact crossbar output.
* Modes 0..3 match nl_dpe_control[1:0]: 0 REGULAR, 1 ACTIVATION, 2 EXP, 3 LOG (integer forms).
* ACAM output: np.int8 per column; |y| <= R * 2^14, so int32 is exact for R <= 131072; EXP uses a wider
  intermediate.

Contents: compute_y (the exact MAC), trunc8 and acam_transform (the output stage), and the identity-pass conversion
of a stream (identity_pass, convert_stream, convert_packed). Self-test: python3 dpe/utils/nldpe_ref.py
"""

from __future__ import annotations

import numpy as np

# Mode codes (§4.1 / §6 F3) — keep in one place.
MODE_REGULAR = 0     # nl_dpe_control = 2'b00
MODE_ACTIVATION = 1  # nl_dpe_control = 2'b01
MODE_EXP = 2         # nl_dpe_control = 2'b10  (integer EXP, P24)
MODE_LOG = 3         # nl_dpe_control = 2'b11  (integer LOG, P24)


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


# ---------------------------------------------------------------------------
# Operator pass layer (§6 F5-F8, v2.0.2): conversion = crossbar pass, ACAM last
# There is no standalone ACAM path; identity conversion of a stream is a
# schedule of passes of capacity I = min(R, C) elements each.
# ---------------------------------------------------------------------------
def identity_pass(x_win: np.ndarray, mode: int, R: int, C: int) -> np.ndarray:
    """§6 F5 — one identity-weights pass; ACAM is the crossbar output stage.

    x_win : int8 [R] input window (schedule zero-pads). Returns int8 [C]:
    c < I = min(R, C) is the converted element; c >= I is ACAM(0) padding
    (defined, must be discarded by the schedule — §6 F6).
    """
    win = np.asarray(x_win, dtype=np.int8).reshape(R)
    W = np.eye(R, C, dtype=np.int8)
    y = compute_y(W, win.reshape(1, R))
    return acam_transform(y, mode)[0]


def convert_stream(x: np.ndarray, mode: int, R: int = 256, C: int = 256
                   ) -> tuple[np.ndarray, int]:
    """§6 F6 — identity conversion of a flat stream: returns (values, passes).

    P = ceil(L/I) passes, stride I, each window zero-padded to R; only the
    `len` real outputs of each pass are kept (padding ACAM(0) discarded).
    """
    flat = np.asarray(x, dtype=np.int8).reshape(-1)
    I = min(R, C)
    if flat.size == 0:
        return flat.copy(), 0
    n_passes = -(-flat.size // I)
    out = np.empty(n_passes * I, dtype=np.int8)
    for p in range(n_passes):
        chunk = flat[p * I:(p + 1) * I]
        win = np.zeros(R, dtype=np.int8)
        win[:chunk.size] = chunk
        out[p * I:p * I + chunk.size] = identity_pass(win, mode, R, C)[:chunk.size]
    return out[:flat.size], n_passes


def convert_packed(vecs: np.ndarray, mode: int, R: int = 256, C: int = 256
                   ) -> tuple[np.ndarray, int]:
    """§6 F8 — K vectors of length d packed into ONE block-diagonal pass.

    vecs : int8 [K, d] with K*d <= I = min(R, C). Returns ([K, d], passes=1);
    values equal converting each vector separately (F8/PF7).
    """
    v = np.asarray(vecs, dtype=np.int8)
    assert v.ndim == 2, "vecs must be [K, d]"
    K, d = v.shape
    I = min(R, C)
    assert K * d <= I, f"packed window {K*d} exceeds pass capacity I={I}"
    W = np.zeros((R, C), dtype=np.int8)
    for k in range(K):
        for j in range(d):
            W[k * d + j, k * d + j] = 1
    win = np.zeros(R, dtype=np.int8)
    win[:K * d] = v.reshape(-1)
    out = identity_pass(win, mode, R, C)
    return out[:K * d].reshape(K, d), 1


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def _self_test() -> None:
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

    # ── §6 F5-F8 operator pass layer ───────────────────────────────────────
    # F5: one pass equals the elementwise ACAM on the same [R] window.
    r8, c8 = 8, 8                     # I = 8
    win = np.arange(-4, 4, dtype=np.int8)
    for mode in (MODE_REGULAR, MODE_EXP, MODE_LOG):
        assert np.array_equal(identity_pass(win, mode, r8, c8),
                              acam_transform(win.astype(np.int32), mode))

    # F6: L > I chunks with stride I; padding ACAM(0) never appears.
    xs = np.arange(-37, 43, dtype=np.int8)          # L = 80 = 10 passes
    for mode in (MODE_REGULAR, MODE_EXP, MODE_LOG):
        conv, p = convert_stream(xs, mode, r8, c8)
        assert p == -(-xs.size // 8) and conv.size == xs.size
        assert np.array_equal(conv, acam_transform(xs.astype(np.int32), mode))
    one, p1 = convert_stream(np.array([5], dtype=np.int8), MODE_EXP, r8, c8)
    assert p1 == 1 and one.size == 1 and int(one[0]) == int(
        acam_transform(np.array([5], dtype=np.int32), MODE_EXP)[0]), \
        "padding ACAM(0) leaked into the conversion"

    # F7: int8 feed invariance for REGULAR/EXP/LOG (ACT excluded: sign-dependent).
    u = np.arange(-256, 255, dtype=np.int64)
    for mode in (MODE_REGULAR, MODE_EXP, MODE_LOG):
        wide = acam_transform(u, mode)
        fed, _ = convert_stream(trunc8(u), mode, 256, 256)
        assert np.array_equal(wide, fed), f"int8-feed invariance broke (mode {mode})"

    # F8: packed (block-diagonal) == serial, one pass.
    vv = np.array([[1, 2], [3, 4], [-5, 6]], dtype=np.int8)   # K=3, d=2
    packed, pp = convert_packed(vv, MODE_EXP, r8, c8)
    serial, _ = convert_stream(vv.reshape(-1), MODE_EXP, r8, c8)
    assert pp == 1 and np.array_equal(packed, serial.reshape(3, 2))

    print("nldpe_ref self-test: ALL PASS")


if __name__ == "__main__":
    _self_test()
