#!/usr/bin/env python3
"""nldpe.py — the NL-DPE block `dpe` as one model: its function, its timing and its cost (dpe/spec/xbar.md).

Pure functions, no simulator state; every number about the block is in nl_dpe.json beside this file. The simulators
(sim/core.py, sim/legacy/) and the VTR flow (vtr/gen_arch.py) read the block from here; dpe/tb/ checks
dpe/rtl/nldpe.v against it.

Function (spec §1): the exact MAC (compute_y), trunc8 and the four ACAM forms (acam_transform), integer arithmetic,
no rounding; a pass at its extent (pass_values: rows >= rows_used read as zero, the drained window is the first
cols_used output bytes); the identity-pass conversion of a stream (identity_pass, convert_stream, convert_packed), on
which the oracles in rtl/oracle/ build. Conventions: W int8 [R, C] stationary weights, x int8 [R] per pass, y int32
[C] exact (|y| <= R 2^14); the ACAM output one int8 byte per column; modes 0..3 = nl_dpe_control[1:0].

Timing (spec §4): one burst of P planes, LSB first; each plane fires the cycle after it arrives; the ACAM fires the
cycle after the MSB plane; P drain planes follow; the next burst may start the cycle after the ACAM. A pass alone takes
2P + 2 cycles, back-to-back passes start every P + 2, at any size and extent.

Cost (spec §6): the per-component area and energy of one R x C block, the energy of one pass, its port traffic, and
the block's VTR tile (the row-parallel rule).

Self-test: python3 dpe/utils/nldpe.py
"""
from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np

DATA = json.loads(Path(__file__).with_name("nl_dpe.json").read_text(encoding="utf-8"))
P = DATA["P"]                                       # PRECISION: bits per input and output element
COMPONENTS = DATA["components"]
TILE = DATA["tile"]

# ---------------------------------------------------------------------------------------------------------------------
# Function
# ---------------------------------------------------------------------------------------------------------------------
MODE_REGULAR = 0     # nl_dpe_control = 2'b00
MODE_ACTIVATION = 1  # nl_dpe_control = 2'b01
MODE_EXP = 2         # nl_dpe_control = 2'b10  (integer EXP, P24)
MODE_LOG = 3         # nl_dpe_control = 2'b11  (integer LOG, P24)
MODES = {"REGULAR": MODE_REGULAR, "ACTIVATION": MODE_ACTIVATION, "EXP": MODE_EXP, "LOG": MODE_LOG}
NL_DPE_MODES = tuple(MODES)
PLATFORM_MODES = {"identity": "REGULAR", "relu": "ACTIVATION", "exp": "EXP", "log": "LOG"}  # the simulators' names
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


# The operator pass layer (§6 F5-F8, v2.0.2): a conversion is a crossbar pass, the ACAM last. There is no standalone
# ACAM path; the identity conversion of a stream is a schedule of passes of I = min(R, C) elements each.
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


def pass_events(t_ready, ready_at, out_free, P: int = P, phase=None) -> tuple:
    """One pass offered at t_ready on a crossbar whose next burst may start at ready_at (0 before its first pass) and
    whose output register is free from out_free (0 before its first pass). Returns (events, ready_at, out_free): the
    pass's events (spec §4 names) and the crossbar's state after it.

    Written with + and max only, so a traced time (sim/legacy/framework/trace.py `Time`) keeps its chain. phase(name)
    is an optional context the caller opens around each phase (dpe_load, dpe_compute, dpe_drain). The latencies are
    read at call time."""
    phase = phase or (lambda name: nullcontext())
    load_start = max(t_ready, ready_at)
    with phase("dpe_load"):                                   # plane 0 arrives
        compute_start = load_start + FIRE_LAT
    with phase("dpe_compute"):                                # the P planes fire, then the ACAM
        msb_fire = compute_start + P - 1
        acam_done = max(msb_fire + ACAM_LAT, out_free)        # never binds under the burst rule (spec §4)
        next_ready = acam_done + RDY_LAT
    with phase("dpe_drain"):
        drain_start = acam_done + DRAIN_LAT
        drain_end = acam_done + P
        next_out_free = drain_end + 1
    events = dict(load_start=load_start, load_end=load_start + P - 1, compute_start=compute_start, msb_fire=msb_fire,
                  acam_done=acam_done, drain_start=drain_start, drain_end=drain_end)
    return events, next_ready, next_out_free


def pass_cycles(P: int = P) -> dict:
    """One pass in cycles: its load and drain planes, its fires, a pass alone (load_start .. drain_end), and the
    interval between back-to-back passes."""
    e, ready, _ = pass_events(0, 0, 0, P)
    return dict(load=e["load_end"] - e["load_start"] + 1, fire=e["msb_fire"] - e["compute_start"] + 1,
                drain=e["drain_end"] - e["drain_start"] + 1, per_pass=e["drain_end"] + 1, interval=ready)


# ---------------------------------------------------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------------------------------------------------
def units(R: int, C: int, P: int = P) -> dict:
    """Each component's count: R x C cells, R input-buffer bits (one plane), C x P output-buffer bits, C ACAM
    columns."""
    return dict(crossbar=R * C, input_buffer=R, output_buffer=C * P, acam=C)


def area_um2(R: int, C: int, P: int = P) -> dict:
    """Each component's area: its units x its area per unit."""
    per_unit = dict(crossbar="area_um2_per_cell", input_buffer="area_um2_per_bit", output_buffer="area_um2_per_bit",
                    acam="area_um2_per_col")
    return {k: n * COMPONENTS[k][per_unit[k]] for k, n in units(R, C, P).items()}


def logic_area_um2(R: int, C: int, P: int = P) -> float:
    return sum(area_um2(R, C, P).values())


def event_energy_pj(R: int, C: int) -> dict:
    """The energy of one event of each component: one fire of all R x C cells, one buffer byte, one ACAM fire on all
    C columns."""
    return dict(crossbar=COMPONENTS["crossbar"]["energy_pj_per_cell"] * (R * C),
                input_buffer=COMPONENTS["input_buffer"]["energy_pj_per_byte"],
                output_buffer=COMPONENTS["output_buffer"]["energy_pj_per_byte"],
                acam=COMPONENTS["acam"]["energy_pj_per_col"] * C)


def pass_energy_pj(R: int, C: int, rows_used: int | None = None, P: int = P) -> dict:
    """One pass's energy by component: the whole array fires (P fires of the cells, the ACAM on every column, the
    output buffer per column); the input buffer follows the rows in use (P29)."""
    rows_used, _ = extent(R, C, rows_used)
    events = dict(crossbar=P, input_buffer=COMPONENTS["input_buffer"]["accesses_per_byte"] * rows_used,
                  output_buffer=COMPONENTS["output_buffer"]["accesses_per_byte"] * C, acam=1)
    return {k: events[k] * pj for k, pj in event_energy_pj(R, C).items()}


def port_bits(R: int, C: int, rows_used: int | None = None, P: int = P) -> tuple:
    """(in, out) bits one pass moves through the port: P planes of the rows in use in, P planes of every column out."""
    rows_used, _ = extent(R, C, rows_used)
    return rows_used * P, C * P


def port_energy_pj(R: int, C: int, rows_used: int | None = None, P: int = P) -> float:
    return sum(port_bits(R, C, rows_used, P)) * DATA["port"]["energy_pj_per_bit"]


def pins(R: int, C: int) -> tuple:
    """(in, out) pins of the tile besides the clock and reset: R data + control in, C data + status out (spec §3)."""
    return R + TILE["control_pins"], C + TILE["status_pins"]


def local_crossbar_um2(R: int) -> float:
    """COFFE's local input crossbar for R + 7 inputs (it depends on R only)."""
    if str(R) not in TILE["local_crossbar_um2"]:
        raise ValueError(f"no COFFE local crossbar for R = {R} (nl_dpe.json has R = "
                         f"{', '.join(TILE['local_crossbar_um2'])})")
    return TILE["local_crossbar_um2"][str(R)]


def block_area_mwta(R: int, C: int, P: int = P) -> float:
    """The block a tile holds: its logic plus its local input crossbar, in MWTA (the arch XML tile's area)."""
    return (logic_area_um2(R, C, P) + local_crossbar_um2(R)) / TILE["um2_per_mwta"]


def tile_fit(pins_in: int, pins_out: int, area_mwta: float) -> tuple:
    """(width, height) in grid cells of a block with these pins and this area: a tile row carries pins_per_tile_row
    pins, so the height holds the larger pin side; the width holds the area in whole columns of that height."""
    if min(pins_in, pins_out) < 1 or not 0 < area_mwta < math.inf:
        raise ValueError(f"a tile needs pins and area (pins {pins_in} in, {pins_out} out, area {area_mwta} MWTA)")
    h = -(-max(pins_in, pins_out) // TILE["pins_per_tile_row"])
    return math.ceil(area_mwta / (h * TILE["mwta_per_cell"])), h


def tile_shape(R: int, C: int, P: int = P) -> tuple:
    """(width, height) of an R x C block's VTR tile in grid cells (the row-parallel rule)."""
    return tile_fit(*pins(R, C), block_area_mwta(R, C, P))


def tile_area_mwta(R: int, C: int, P: int = P) -> int:
    w, h = tile_shape(R, C, P)
    return w * h * TILE["mwta_per_cell"]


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
        assert pass_cycles(Pb) == dict(load=Pb, fire=Pb, drain=Pb, per_pass=2 * Pb + 2, interval=Pb + 2)
    assert pass_cycles() == dict(load=8, fire=8, drain=8, per_pass=18, interval=10)

    # cost: the 9 DSE tiles by hand (local/dse/stage1/docs/experiment.md §5.1: H from the R + 7 pins; W from the cells,
    # the ACAM, R + 8C buffer bits and COFFE's local crossbar); three passes by hand; the pins; the refusals
    tiles = {(64, 64): (3, 2), (128, 64): (2, 3), (128, 128): (4, 3), (256, 64): (2, 5), (256, 128): (3, 5),
             (256, 256): (5, 5), (512, 64): (2, 9), (512, 128): (2, 9), (512, 256): (4, 9)}
    for (R, C), wh in tiles.items():
        assert tile_shape(R, C) == wh and tile_area_mwta(R, C) == wh[0] * wh[1] * 66117, (R, C, tile_shape(R, C))
    block = 512 * 128 * 0.175994873046875 + 128 * 162.226171875 + (512 + 1024) * 1.38359375 / 8 + 7269.61884854
    assert math.isclose(block_area_mwta(512, 128), block / 0.033864, rel_tol=1e-12)
    assert 1.97 < block / 0.033864 / (9 * 66117) < 1.98                  # 512 x 128: 1.977 columns of 9 rows
    for R, C, rows, port, total in ((256, 256, 256, 5.0688, 65.6398), (1024, 64, 64, 1.2672, 24.26995)):
        e = pass_energy_pj(R, C, rows)
        assert math.isclose(port_energy_pj(R, C, rows), port, rel_tol=1e-12), (R, C)
        assert math.isclose(sum(e.values()) + port_energy_pj(R, C, rows), total, rel_tol=1e-12), (R, C)
    assert pins(128, 64) == (135, 69)
    for f in (lambda: tile_shape(1024, 64), lambda: tile_shape(100, 64), lambda: pass_energy_pj(8, 8, 9),
              lambda: tile_fit(0, 5, 1.0), lambda: tile_fit(5, 5, math.nan)):
        try:
            f()
            raise AssertionError("accepted")
        except ValueError:
            pass
    print("nldpe self-test: ALL PASS")


if __name__ == "__main__":
    _self_test()
