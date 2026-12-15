#!/usr/bin/env python3
"""testCore.py — core.py's Core against the platform layer it was copied from (core/model/platform/platform.py).

Regression (2026-10-20): `python core.py` stopped in Core.__init__: json.load on a string, then the JSON key
buffer_size read as buf_size, then units, areas and energies built over all five COMPONENTS (also the output stage the
tile does not have) and read from COMPONENTS' tuples instead of the tile.
Regression (2026-10-27): Core("azure_lily") raised KeyError 'footprint' (only nl_dpe.json has the tile rule's block),
so `python core.py`, which runs azure_lily, stopped.
Checks, for both platforms at their own size and at 1 x 1, 128 x 64, 64 x 128, 1000 x 17 (C not a multiple of the 16
columns per ADC) and 1024 x 256: the components (acam or adc, never both), units, areas, per-event energies, modes and
clock equal v3's Platform on v3's own configs exactly (but the ADC entry: one bit-slice of the whole bank, C
conversions, where v3 keeps one conversion; user 2026-10-20), except the buffers (user 2026-10-27): the input buffer
holds one plane (R bits), the output buffer the C outputs of P bits, each bit at 1/8 of v3's per-entry area (an entry
is 8 bits, the NL-DPE paper), where v3 keeps buffer_size entries per buffer; the buffers' energy stays per byte. The
units, areas and per-event energies equal the rules written out here; one pass's energy (CorePass.pass_energy_pj)
equals v3's prices.passEnergyPj for rows used from 1 to R plus the port traffic (2026-10-30: v3's on NL-DPE; whole
16-bit words at the same price per bit on Azure-Lily), the port words are the load and drain cycles, and three passes
by hand; the crossbar tile (tile_shape: the
larger pin side sets the height, the logic plus COFFE's local crossbar the width, no DAC) on the 9 DSE configs by hand,
at the 60-pin and whole-column boundaries and with C > R, its errors (no footprint, R outside COFFE's table), and
getters that change no state; program(): identity on square, wide and tall arrays, full and edge tiles zero-padded
with int8 extremes, a stored copy, reprogramming, the modes each platform has, and the inputs it must reject; the
name, a path and a dict load the same core; an unknown config raises FileNotFoundError;
`python core.py` exits 0. Core checks no geometry (neither does Platform), so zero or negative sizes are not tested.
Run: python3 sim/tests/testCore.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True                                     # no __pycache__ beside core.py
HERE = Path(__file__).resolve().parent
SIM = HERE.parent
sys.path[:0] = [str(SIM.parent)]                                  # the repository root: imports are package paths
from sim import core  # noqa: E402
from core.model.platform import area, prices  # noqa: E402
from core.model.platform.platform import Platform  # noqa: E402

CONFIGS = {"nl_dpe": SIM / "nl_dpe.json", "azure_lily": SIM / "azure_lily.json"}         # beside core.py
LEGACY_CONFIGS = {name: SIM.parent / "core" / "model" / "platform" / f"{name}.json" for name in CONFIGS}  # the legacy simulator's
GEOMETRIES = (None, (1, 1), (128, 64), (64, 128), (1000, 17), (1024, 256))   # None: the JSON's own R x C
AREA_KEY = {"crossbar": "area_um2_per_cell", "input_buffer": "area_um2_per_bit",
            "output_buffer": "area_um2_per_bit", "acam": "area_um2_per_col", "adc": "area_um2_per_adc"}
BUFFERS = ("input_buffer", "output_buffer")
# the crossbar tiles of the 9 DSE configs, (W, H) in grid cells, by the rule of 2026-10-27 (the R + 7 input pins set
# H; W from cells, ACAM, R + 8C buffer bits and COFFE's local crossbar); v3's area.footprint follows the same rule
DSE_TILES = {(64, 64): (3, 2), (128, 64): (2, 3), (128, 128): (4, 3), (256, 64): (2, 5), (256, 128): (3, 5),
             (256, 256): (5, 5), (512, 64): (2, 9), (512, 128): (2, 9), (512, 256): (4, 9)}


def testScript() -> None:
    """The failure as reported: `python core.py` from its own folder."""
    r = subprocess.run([sys.executable, "core.py"], cwd=SIM, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr.strip().splitlines()[-1:]


def testLoads() -> None:
    """The name, a path and a dict give the same core; an unknown name raises."""
    byName = core.Core("nl_dpe")
    byPath = core.Core(str(CONFIGS["nl_dpe"]))
    byDict = core.Core(json.loads(CONFIGS["nl_dpe"].read_text(encoding="utf-8")))
    for c in (byPath, byDict):
        assert (c.rows, c.cols, c.units, c.logic_area_um2, c.component_energy_pj, c.tile_shape) == \
            (byName.rows, byName.cols, byName.units, byName.logic_area_um2, byName.component_energy_pj,
             byName.tile_shape)
    assert byName.path == CONFIGS["nl_dpe"].resolve() and byDict.path == Path("<dict>")
    try:
        core.Core("no_such_platform")
    except FileNotFoundError:
        return
    raise AssertionError("an unknown config loaded")


def testAgainstPlatform() -> int:
    """Every config x geometry: the numbers of v3's Platform on v3's own config, compared exactly (the same
    expressions), except the buffers: v3 keeps buffer_size entries per buffer, Core counts bits, each at 1/8 of v3's
    per-entry area (an 8-bit entry); the buffers' energy per byte is v3's."""
    n = 0
    for name, path in CONFIGS.items():
        for g in GEOMETRIES:
            R, C = g or (None, None)
            c, p = core.Core(str(path), rows=R, cols=C), Platform(str(LEGACY_CONFIGS[name]), rows=R, cols=C)
            assert (c.rows, c.cols) == (p.rows, p.cols), (name, g)
            assert c.components.keys() == p.components.keys() == c.units.keys() == p.units.keys(), (name, g)
            for k in c.components:
                if k in BUFFERS:
                    assert c.components[k]["area_um2_per_bit"] * 8 == p.components[k]["area_um2_per_entry"], (name, k)
                    assert c.components[k]["energy_pj_per_byte"] == p.components[k]["energy_pj_per_byte"], (name, k)
                else:
                    assert c.components[k] == p.components[k], (name, g, k)
                    assert c.units[k] == p.units[k] and c.logic_area_um2[k] == p.areaUm2[k], (name, g, k)
            event = dict(p.eventEnergyPj)
            if "adc" in event:
                event["adc"] *= p.cols                      # v3 prices one conversion, Core one bit-slice of the bank
            assert c.component_energy_pj == event, (name, g)
            assert (c.output_stage, c.modes, c.clock_mhz) == (p.outputStage, p.modes, p.clockMhz), (name, g)
            n += 1
    return n


def testRules() -> int:
    """Units, areas and per-event energies written out: the crossbar fires all R x C cells per bit-slice, the ADC bank
    converts all C columns per bit-slice (C conversions, not ceil(C / 16) x 16: 17 at C = 17), the ACAM fires all C
    columns per pass; the input buffer holds R bits (one plane), the output buffer C x P bits; a buffer byte is one
    event; one ADC per 16 columns, rounded up."""
    n = 0
    for name, path in CONFIGS.items():
        tile = json.loads(path.read_text(encoding="utf-8"))["compute_tile"]
        stage = "acam" if name == "nl_dpe" else "adc"
        for g in GEOMETRIES:
            R, C = g or (tile["rows"], tile["cols"])
            c = core.Core(str(path), rows=R, cols=C)
            nStage = C if stage == "acam" else -(-C // tile["adc"]["cols_per_adc"])
            units = {"crossbar": R * C, "input_buffer": R, "output_buffer": C * tile["input_bit_slices"], stage: nStage}
            assert c.output_stage == stage and c.units == units, (name, g, c.units)
            for k, u in units.items():
                assert math.isclose(c.logic_area_um2[k], u * tile[k][AREA_KEY[k]], rel_tol=1e-12), (name, g, k)
            assert math.isclose(c.total_logic_area_um2, sum(c.logic_area_um2.values()), rel_tol=1e-12), (name, g)
            e = c.component_energy_pj
            assert math.isclose(e["crossbar"], R * C * tile["crossbar"]["energy_pj_per_cell"], rel_tol=1e-12)
            assert e["input_buffer"] == tile["input_buffer"]["energy_pj_per_byte"]
            assert e["output_buffer"] == tile["output_buffer"]["energy_pj_per_byte"]
            if stage == "acam":
                assert math.isclose(e["acam"], C * tile["acam"]["energy_pj_per_col"], rel_tol=1e-12), (name, g)
            else:
                assert math.isclose(e["adc"], C * tile["adc"]["energy_pj_per_conversion"], rel_tol=1e-12), (name, g)
            n += 1
    c = core.Core(str(CONFIGS["nl_dpe"]), rows=512, cols=128)          # by hand: 512 bits in, 128 x 8 bits out
    assert math.isclose(c.logic_area_um2["input_buffer"], 512 * 1.38359375 / 8, rel_tol=1e-12)     # 88.55 um^2
    assert math.isclose(c.logic_area_um2["output_buffer"], 1024 * 1.38359375 / 8, rel_tol=1e-12)   # 177.10 um^2
    return n


def testPassEnergy() -> int:
    """One pass equals v3's prices.passEnergyPj (the same counting rule) on both platforms, every geometry and rows used
    from 1 to R, plus the port traffic: on NL-DPE v3's prices.passTrafficEnergyPj (P planes of the rows in use in, P
    planes of every column out); on Azure-Lily's 16-bit port whole words at the same price per bit (2.5x below v3's
    one block-RAM access per word, by design: user, 2026-10-30), at least one word in. The port words are the load
    and drain cycles: NL-DPE 8 and 8 (interval 10) at any rows used; Azure-Lily 512 x 128 1 / 3 / 3 / 32 / 256 words in
    at 1 / 5 / 6 / 64 / 512 rows, 64 out. Three passes by hand: NL-DPE 256 x 256 with 256 rows, Azure-Lily 512 x 128
    with 512 rows, and NL-DPE 1024 x 64 with 64 rows (a conversion pass on a tall array: the input side follows the
    rows, the rest is the whole array); the total is the sum of the parts; a platform without a port entry has a
    row-parallel port and no traffic energy."""
    n = 0
    for name, path in CONFIGS.items():
        for g in GEOMETRIES:
            R, C = g or (None, None)
            c, p = core.Core(str(path), rows=R, cols=C), Platform(str(LEGACY_CONFIGS[name]), rows=R, cols=C)
            P = c.input_bit_slices
            for rows in sorted(r for r in {1, 5, 6, 64, c.rows // 2, c.rows} if 1 <= r <= c.rows):
                xbar = core.CorePass(c, rows)
                mine, ref = xbar.pass_energy_pj, prices.passEnergyPj(p, rows)
                parts = {k: v for k, v in mine.items() if k not in ("port", "total")}
                assert parts.keys() == {k for k in ref if k != "total"}, (name, g, rows, mine.keys())
                assert all(math.isclose(parts[k], ref[k], rel_tol=1e-12) for k in parts), (name, g, rows)
                if name == "nl_dpe":                                   # row-parallel: P planes each way
                    words, port = (P, P), prices.passTrafficEnergyPj(p, rows)
                else:                                                  # 16-bit words of the rows in use, every column
                    words = (math.ceil(rows * P / 16), math.ceil(c.cols * P / 16))
                    port = (words[0] + words[1]) * 16 * 0.0012375
                assert xbar.port_words == words and words[0] >= 1, (name, g, rows, xbar.port_words)
                assert (xbar.pass_cycles["load"], xbar.pass_cycles["drain"]) == words, (name, g, rows)
                assert math.isclose(mine["port"], port, rel_tol=1e-12), (name, g, rows, mine["port"], port)
                assert math.isclose(mine["total"], sum(v for k, v in mine.items() if k != "total"), rel_tol=1e-12)
                n += 1
    nl = core.Core(str(CONFIGS["nl_dpe"]))                                 # 256 x 256
    for rows in (1, nl.rows):
        cyc = core.CorePass(nl, rows).pass_cycles
        assert (cyc["load"], cyc["drain"], cyc["interval"]) == (8, 8, 10), (rows, cyc)
    al = core.Core(str(CONFIGS["azure_lily"]))                             # 512 x 128
    for rows, words_in in ((1, 1), (5, 3), (6, 3), (64, 32), (512, 256)):
        assert core.CorePass(al, rows).port_words == (words_in, 64), (rows, core.CorePass(al, rows).port_words)
    for name, R, C, rows, port, total in (("nl_dpe", 256, 256, 256, 5.0688, 65.6398),
                                          ("azure_lily", 512, 128, 512, 6.336, 2411.6064),
                                          ("nl_dpe", 1024, 64, 64, 1.2672, 24.26995)):
        e = core.CorePass(core.Core(str(CONFIGS[name]), rows=R, cols=C), rows).pass_energy_pj
        assert math.isclose(e["port"], port, rel_tol=1e-12), (name, R, C, e["port"])
        assert math.isclose(e["total"], total, rel_tol=1e-12), (name, R, C, e["total"])
        assert math.isclose(e["total"], sum(v for k, v in e.items() if k != "total"), rel_tol=1e-12), (name, R, C)
    data = json.loads(CONFIGS["nl_dpe"].read_text(encoding="utf-8"))
    del data["compute_tile"]["port"]
    bare = core.CorePass(core.Core(data, rows=64, cols=64), 64)
    assert bare.port_words == (8, 8) and bare.pass_energy_pj["port"] == 0.0, (bare.port_words, bare.pass_energy_pj)
    return n


def testTile() -> int:
    """The crossbar tile (user, 2026-10-27): the 9 DSE configs by hand, one block written out (512 x 128: 1.977
    columns); v3's area.footprint and its block area agree on all 9 (v3 took the same rule the same day); the height at
    the 60-pin boundary on either side and from the output side when C > R; the width at a whole-column boundary;
    getters that change no state; no tile without a footprint (azure_lily, which loads) or for an R outside COFFE's
    table."""
    n = 0
    for (R, C), (w, h) in DSE_TILES.items():
        c = core.Core("nl_dpe", rows=R, cols=C)
        assert c.tile_shape == (w, h), (R, C, c.tile_shape)
        assert c.total_block_area_mwta == w * h * 66117, (R, C)
        assert math.isclose(c.total_block_area_um2, w * h * 66117 * 0.033864, rel_tol=1e-12), (R, C)
        assert area.footprint(R, C) == (w, h) and area.areaWcMwta(1, R, C) == c.total_block_area_mwta, (R, C)
        xbar = c.footprint["local_crossbar_um2"][str(R)]
        assert math.isclose((c.total_logic_area_um2 + xbar) / 0.033864, area.blockAreaMwta(R, C), rel_tol=1e-12), (R, C)
        n += 1
    # 512 x 128 written out: cells, ACAM, 512 + 1024 buffer bits, COFFE's local crossbar for 519 inputs; 9 rows of pins
    block = 512 * 128 * 0.175994873046875 + 128 * 162.226171875 + (512 + 1024) * 1.38359375 / 8 + 7269.61884854
    assert 1.97 < block / 0.033864 / (9 * 66117) < 1.98, block
    assert math.isclose(core.Core("nl_dpe", rows=512, cols=128).total_logic_area_um2 + 7269.61884854, block,
                        rel_tol=1e-12)

    base = json.loads(CONFIGS["nl_dpe"].read_text(encoding="utf-8"))

    def variant(**xbar) -> dict:                                       # nl_dpe.json with more COFFE rows
        d = json.loads(json.dumps(base))
        d["footprint"]["local_crossbar_um2"].update({k[1:]: v for k, v in xbar.items()})
        return d

    pins = variant(r53=221.171477274, r54=221.171477274)
    for R, C, h in ((53, 8, 1), (54, 8, 2), (53, 55, 1), (53, 56, 2), (64, 128, 3)):   # 60 / 61 pins on each side
        assert core.Core(pins, rows=R, cols=C).tile_shape[1] == h, (R, C, h)
        n += 1
    logic = core.Core("nl_dpe", rows=64, cols=64).total_logic_area_um2  # 64 x 64: H = 2; 3 columns hold 6 cells
    whole = 6 * 66117 * 0.033864 - logic
    for delta, w in ((-0.01, 3), (0.01, 4)):
        assert core.Core(variant(r64=whole + delta), rows=64, cols=64).tile_shape == (w, 2), (delta, w)
        n += 1

    c = core.Core("nl_dpe", rows=512, cols=128)
    before = dict(vars(c))
    first = c.tile_shape
    _ = (c.total_block_area_mwta, c.total_block_area_um2)
    assert vars(c) == before and c.tile_shape == first, "a getter changed the core"

    a = core.Core("azure_lily")                                       # the regression: it loads
    assert a.footprint is None and a.units["input_buffer"] == 512 and a.units["output_buffer"] == 128 * 8
    for what, fn in (("azure_lily (no footprint)", lambda: a.tile_shape),
                     ("R = 1024 (outside COFFE's table)", lambda: core.Core("nl_dpe", rows=1024, cols=64).tile_shape),
                     ("R = 100 (outside COFFE's table)", lambda: core.Core("nl_dpe", rows=100, cols=64).tile_shape)):
        try:
            fn()
        except Exception:
            n += 1
            continue
        raise AssertionError(f"a tile for {what}")
    return n


def expectError(fn, what: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"accepted {what}")


def testProgram() -> int:
    """program(): the weights land in the array exactly, zero elsewhere; None is the identity over min(R, C); the
    caller's array is copied; a second program() replaces the first; each platform takes its own modes only; wrong
    shapes, empty tiles and values outside int8 raise ValueError. The weights are stored as int32."""
    rng = np.random.default_rng(7)
    n = 0
    for R, C in ((128, 64), (64, 128), (256, 256), (1, 1), (1000, 17)):
        c = core.Core(str(CONFIGS["nl_dpe"]), rows=R, cols=C)
        assert c.weights is None and c.mode is None, (R, C)
        c.program()
        assert c.mode == "identity" and c.weights.shape == (R, C), (R, C)
        assert np.array_equal(c.weights, np.eye(R, C, dtype=np.int64)), (R, C)
        assert c.weights.sum() == min(R, C), (R, C)
        for k, m in ((R, C), (1, 1), (max(1, R // 2), max(1, C // 3)), (R, 1), (1, C)):
            W = rng.integers(-128, 128, size=(k, m), dtype=np.int8)
            W[0, 0], W[-1, -1] = -128, 127
            c.program(W, "exp")
            want = np.zeros((R, C), dtype=np.int64)
            want[:k, :m] = W
            assert c.mode == "exp" and c.weights.dtype in (np.int32, np.int64), (R, C, k, m, c.weights.dtype)
            assert np.array_equal(c.weights, want), (R, C, k, m)
            n += 1
    c = core.Core(str(CONFIGS["nl_dpe"]), rows=8, cols=8)
    W = np.full((8, 8), 5, dtype=np.int8)
    c.program(W)
    W[0, 0] = -1                                                       # the caller's array changes afterwards
    assert c.weights[0, 0] == 5, "program() kept a view of the caller's array"
    c.program(np.ones((2, 3), dtype=np.int64), "log")                  # reprogramming: the old 5s are gone
    assert c.weights.sum() == 6 and c.mode == "log"
    for mode in ("identity", "relu", "exp", "log"):
        c.program(mode=mode)
        assert c.mode == mode
    a = core.Core(str(CONFIGS["azure_lily"]), rows=8, cols=8)
    a.program()
    assert a.mode == "identity"
    for mode in ("relu", "exp", "log", "tanh", "IDENTITY", None):
        expectError(lambda: a.program(mode=mode), f"mode {mode!r} on the ADC core")
    expectError(lambda: c.program(mode="tanh"), "an unknown mode")
    bad = {"a vector": np.zeros(8, dtype=np.int8), "a 3-D array": np.zeros((2, 2, 2), dtype=np.int8),
           "R + 1 rows": np.zeros((9, 8), dtype=np.int8), "C + 1 columns": np.zeros((8, 9), dtype=np.int8),
           "no rows": np.zeros((0, 8), dtype=np.int8), "no columns": np.zeros((8, 0), dtype=np.int8),
           "128": np.array([[0, 128]]), "-129": np.array([[-129, 0]]), "a scalar": np.int8(3)}
    # not rejected: floats and booleans are cast into the int32 array (0.5 -> 0, True -> 1); program() checks the
    # shape and the int8 range only
    for what, w in bad.items():
        expectError(lambda: c.program(w), what)
    assert c.mode == "log", "a rejected program() changed the mode"
    return n


def main() -> int:
    testScript()
    print("  script    PASS  (python core.py exits 0)")
    testLoads()
    print("  loads     PASS  (the name, a path and a dict give the same core; an unknown name raises)")
    n = testAgainstPlatform()
    print(f"  platform  PASS  ({n} config x geometry pairs equal v3's Platform exactly)")
    n = testRules()
    print(f"  rules     PASS  ({n} pairs: units, areas, per-event energies by hand; ADCs rounded up at C = 1 and 17; "
          "buffer bits at 512 x 128)")
    n = testPassEnergy()
    print(f"  pass      PASS  ({n} passes equal v3's prices.passEnergyPj plus the port traffic (v3's on NL-DPE, 16-bit "
          "words on Azure-Lily); port words = load and drain cycles; 65.6398, 2411.6064, 24.26995 pJ by hand; no port "
          "entry, no traffic)")
    n = testTile()
    print(f"  tile      PASS  ({n} checks: the 9 DSE tiles by hand and equal to v3's, block areas too; 60-pin and "
          "whole-column boundaries; C > R; stateless getters; no tile without a footprint or outside COFFE)")
    n = testProgram()
    print(f"  program   PASS  ({n} tiles exact on 5 arrays; identity, copy, reprogram, modes per platform, 9 bad inputs)")
    print("core: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
