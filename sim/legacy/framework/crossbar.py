"""crossbar.py — the crossbar primitive `dpe` (dpe/spec/xbar.md) as `Crossbar` and `CrossbarGroup`
(sim/legacy/simulator.md §4.2), on the block model dpe/utils/nldpe.py.

One call, `run(x, tReady)`, computes a pass's values and its events (the model's `pass_values` and `pass_events`) on
the crossbar's own state, and adds the pass to the counts. `CrossbarGroup(n)` is n crossbars in lock-step from one
leader (one timing state, the n crossbars' values in one call): a GEMM's tiles, a DIMM wave, an accumulator group.
The events keep their traced chains: the model's phases open this simulator's labels (dpe_load, dpe_compute,
dpe_drain).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from dpe.utils import nldpe
from sim.legacy.framework.trace import label


@dataclass
class Pass:
    """One pass of a group: the drained windows' values and the pass events (absolute cycles)."""
    y: np.ndarray | None        # int32 [n, C]: the crossbar output before the output stage
    out: np.ndarray | None      # uint8 [n, C]: the output stage's bytes for every column
    window: np.ndarray | None   # int8 [n, COLS_USED]: the drained window (the first COLS_USED bytes)
    time: int                   # drain_start: the window's first plane
    events: dict                # load_start .. drain_end (spec names)
    nextReadyAt: int            # the cycle the next burst may start (MSB_SA_Ready rises)


class CrossbarGroup:
    """n crossbars of R x C in lock-step: one timing state, one mode, one extent; weights [n, R, C] (identity if
    None)."""

    def __init__(self, count: int, R: int, C: int, P: int = nldpe.P, *, mode: str = "REGULAR",
                 rowsUsed: int | None = None, colsUsed: int | None = None, weights=None, modes=nldpe.NL_DPE_MODES,
                 withValues: bool = True):
        if mode not in nldpe.MODES:
            raise ValueError(f"unknown mode {mode!r}")
        if mode not in modes:
            raise ValueError(f"mode {mode} is not available on this platform's output stage (modes {tuple(modes)})")
        if P < 1:
            raise ValueError(f"P must be >= 1, got {P}")
        self.count = int(count)
        self.R, self.C, self.P = R, C, P
        self.rowsUsed, self.colsUsed = nldpe.extent(R, C, rowsUsed, colsUsed)
        self.mode, self.withValues = mode, withValues
        if withValues:
            self.weights = self._weights(weights)
        self.nextReady, self.outputFreeAt = 0, 0                  # the model's state (traced Times)
        self.passes = Counter()                                   # (mode, rows, cols) -> passes since last cleared

    @classmethod
    def fromPlatform(cls, platform, count: int, *, R: int | None = None, C: int | None = None, **kw) -> "CrossbarGroup":
        """P and the output stage's modes from a platform (sim/legacy/platform/platform.py `Platform`)."""
        modes = tuple(nldpe.PLATFORM_MODES[m] for m in platform.modes)
        return cls(count, platform.rows if R is None else R, platform.cols if C is None else C,
                   platform.inputBitSlices, modes=modes, **kw)

    def _weights(self, weights) -> np.ndarray:
        n, R, C = self.count, self.R, self.C
        if weights is None:
            return np.broadcast_to(np.eye(R, C, dtype=np.int8), (n, R, C))
        W = np.asarray(weights)
        if W.shape == (R, C) and n == 1:
            W = W[None]
        if W.shape != (n, R, C):
            raise ValueError(f"weights must be [{n}, {R}, {C}], got {W.shape}")
        if W.min(initial=0) < -128 or W.max(initial=0) > 127:
            raise ValueError("weights must be int8")
        return W.astype(np.int8)

    def readyAt(self) -> int:
        """The first cycle the next burst may start."""
        return self.nextReady

    def run(self, x, tReady: int) -> Pass:
        """One lock-step pass: x [n, R] int8 (one input per crossbar; [R] when n == 1), ready at `tReady`."""
        events, self.nextReady, self.outputFreeAt = nldpe.pass_events(tReady, self.nextReady, self.outputFreeAt,
                                                                      self.P, phase=label)
        self.passes[(self.mode, self.rowsUsed, self.colsUsed)] += self.count
        y = out = window = None
        if self.withValues:
            xa = np.asarray(x)
            if xa.shape == (self.R,) and self.count == 1:
                xa = xa[None]
            y, out, window = nldpe.pass_values(self.weights, xa, self.mode, self.rowsUsed, self.colsUsed)
        return Pass(y=y, out=out, window=window, time=events["drain_start"], events=events,
                    nextReadyAt=self.nextReady)


class Crossbar(CrossbarGroup):
    """One crossbar: weights [R, C], x [R]; values come back as [C] / [COLS_USED]."""

    def __init__(self, R: int, C: int, P: int = nldpe.P, **kw):
        super().__init__(1, R, C, P, **kw)

    def run(self, x, tReady: int) -> Pass:
        p = super().run(x, tReady)
        if p.y is not None:
            p.y, p.out, p.window = p.y[0], p.out[0], p.window[0]
        return p
