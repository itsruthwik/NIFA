from __future__ import annotations

import numpy as np
from pathlib import Path
import json
import math
import sys

if __package__ in (None, ""):                       # run as a script: imports are package paths from the root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dpe.utils import nldpe  # noqa: E402

# nl_dpe.json, azure_lily.json sit beside this file; nl_dpe.json names the block (dpe/utils/nldpe.py, nl_dpe.json)
CONFIG_DIR = Path(__file__).resolve().parent
# a config's own tile (azure_lily.json): name: (area unit, area key, energy key, energy charged per unit)
COMPONENTS = {
    "crossbar":      ("cell",   "area_um2_per_cell",  "energy_pj_per_cell",       "bit_slice"),
    "input_buffer":  ("input_bit",  "area_um2_per_bit", "energy_pj_per_byte",   "input_byte"),
    "output_buffer": ("output_bit", "area_um2_per_bit", "energy_pj_per_byte",   "output_byte"),
    "adc":           ("adc",    "area_um2_per_adc",   "energy_pj_per_conversion", "bit_slice"),
}


def resolveConfig(source) -> Path:
    for candidate in (Path(source), CONFIG_DIR / Path(source), CONFIG_DIR / f"{source}.json"):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"no platform config {str(source)!r} (looked in {CONFIG_DIR})")


def parseTile(key, cnt, src):
    return src[key] if cnt is None else cnt


class Core:
    def _units(self, name: str) -> int:
        unit = COMPONENTS[name][0]
        if unit == "cell":
            return self.rows * self.cols
        if unit == "input_bit":
            return self.rows                                # one input plane: 1 bit per row
        if unit == "output_bit":
            return self.cols * self.input_bit_slices        # C outputs of P bits (the RTL's PRECISION)
        return math.ceil(self.cols / self.components["adc"]["cols_per_adc"])

    def __init__(self, config="nl_dpe", rows: int | None = None, cols: int | None = None):
        if isinstance(config, dict):
            self.path, data = Path("<dict>"), config
        else:
            self.path = resolveConfig(config)
            data = json.loads(self.path.read_text(encoding="utf-8"))

        self.fabric = data["fabric"]
        tile = data["compute_tile"]
        self.name = data["platform_name"]

        self.rows = parseTile("rows", rows, tile)
        self.cols = parseTile("cols", cols, tile)
        self.block = tile.get("block") == "dpe"

        if self.block:                                      # the NL-DPE block: the model's rules and data
            self.input_bit_slices = nldpe.P
            self.port_width_bits = None                     # row-parallel: R bits in and C bits out per cycle
            self.port_pj_per_bit = nldpe.DATA["port"]["energy_pj_per_bit"]
            self.output_stage = "acam"
            self.components = dict(nldpe.COMPONENTS)
            self.units = nldpe.units(self.rows, self.cols)
            self.logic_area_um2 = nldpe.area_um2(self.rows, self.cols)
            self.component_energy_pj = nldpe.event_energy_pj(self.rows, self.cols)
            self.input_pins, self.output_pins = nldpe.pins(self.rows, self.cols)
        else:                                               # a config's own tile, an ADC output stage (azure_lily.json)
            self.input_bit_slices = tile["input_bit_slices"]
            port = tile["port"]
            self.port_width_bits = port["port_width_bits"]
            self.port_pj_per_bit = port["energy_pj_per_bit"]
            self.output_stage = "adc"
            self.components = {name: tile[name] for name in COMPONENTS if name in tile}
            self.units = {name: self._units(name) for name in self.components}
            self.logic_area_um2 = {name: self.units[name] * component[COMPONENTS[name][1]]
                                   for name, component in self.components.items()}
            self.component_energy_pj = {  # per fire (crossbar: the whole array), byte, or bit-slice of the ADC bank
                name: component[COMPONENTS[name][2]] *
                (self.units[name] if name == "crossbar" else self.cols if name == "adc" else 1)
                for name, component in self.components.items()}
            self.input_pins = self.output_pins = None       # no tile rule
        self.modes = tuple(self.components[self.output_stage]["modes"])
        self.total_logic_area_um2 = sum(self.logic_area_um2.values())
        self.weights = None     # int32 [rows, cols], set by program()
        self.mode = None

    @property
    def clock_mhz(self) -> float:
        return self.fabric["clock_mhz"]

    @property
    def tile_shape(self) -> tuple[int, int]:
        """(width, height) of the crossbar's VTR tile in grid cells (the block's row-parallel rule)"""
        if not self.block:
            raise ValueError(f"no tile rule for {self.name}")
        return nldpe.tile_shape(self.rows, self.cols)

    @property
    def total_block_area_mwta(self) -> int:
        if not self.block:
            raise ValueError(f"no tile rule for {self.name}")
        return nldpe.tile_area_mwta(self.rows, self.cols)

    @property
    def total_block_area_um2(self) -> float:
        return self.total_block_area_mwta * nldpe.TILE["um2_per_mwta"]

    def __repr__(self) -> str:
        return f"Core({self.name!r}, {self.rows}x{self.cols}, {self.output_stage}, modes={list(self.modes)})"

    def program(self, weights=None, mode="identity"):
        if mode not in self.modes:
            raise ValueError(f"mode {mode!r} not available on {self.name} (modes {self.modes})")
        if weights is None:
            self.weights = np.eye(self.rows, self.cols, dtype=np.int32)
        else:
            w = np.asarray(weights)
            if w.ndim != 2 or not (1 <= w.shape[0] <= self.rows and 1 <= w.shape[1] <= self.cols):
                raise ValueError(f"weights {w.shape} do not fit a {self.rows} x {self.cols} array")
            if w.min() < -128 or w.max() > 127:
                raise ValueError("weights must be int8 values (-128..127)")
            self.weights = np.zeros((self.rows, self.cols), dtype=np.int32)
            self.weights[:w.shape[0], :w.shape[1]] = w
        self.mode = mode

    def run(self, x):
        """One pass's output bytes (int8 [cols]) for x (int8, at most rows long: the rows past it read as zero)."""
        assert self.weights is not None, f"Weights must be programmed before running behavior simulation"
        assert len(x) <= self.rows, f"Input X vector size cannot larger than rows count."
        xs = np.zeros((1, self.rows), dtype=np.int8)
        xs[0, :len(x)] = x
        _, _, window = nldpe.pass_values(self.weights[None], xs, nldpe.PLATFORM_MODES[self.mode])
        return window[0]


class CorePass:
    def __init__(self, core: Core, used_rows: int | None = None):
        assert core is not None, f"CorePass require valid core to instantiate"
        self.core = core
        if used_rows is None:
            self.used_rows = core.rows
        else:
            self.used_rows = used_rows

    @property
    def port_words(self) -> tuple[int, int]:
        """words in and out per pass, one per cycle: P planes each way on the block's row-parallel port; on a
        fixed-width port whole W-bit words of the rows in use and of every column (at least 1)"""
        P, W = self.core.input_bit_slices, self.core.port_width_bits
        if W is None:
            return P, P
        return math.ceil(self.used_rows * P / W), math.ceil(self.core.cols * P / W)

    @property
    def pass_cycles(self) -> dict[str: float]:
        """
        return the cycles take for one pass: the block's pass rule (load, fire, drain, a pass alone, the interval);
        on a fixed-width port the port words set the load and the drain
        """
        if self.core.block:
            return nldpe.pass_cycles(self.core.input_bit_slices)
        load_cycles, drain_cycles = self.port_words
        fire_cycles = self.core.input_bit_slices
        return {
            "load": load_cycles,
            "fire": fire_cycles,
            "drain": drain_cycles,
            "per_pass": load_cycles + drain_cycles,
            "interval": max(load_cycles, fire_cycles + 2, drain_cycles + 1)  # pipelined interval latency
        }

    @property
    def pass_energy_pj(self) -> dict[str: float]:
        """
        return energy spent per pass, by component, the port traffic and the total
        """
        c = self.core
        if c.block:
            energy = nldpe.pass_energy_pj(c.rows, c.cols, self.used_rows, c.input_bit_slices)
            energy["port"] = nldpe.port_energy_pj(c.rows, c.cols, self.used_rows, c.input_bit_slices)
        else:
            events = {"bit_slice": c.input_bit_slices,          # crossbar cells, ADC bank
                      "input_byte": nldpe.COMPONENTS["input_buffer"]["accesses_per_byte"] * self.used_rows,
                      "output_byte": nldpe.COMPONENTS["output_buffer"]["accesses_per_byte"] * c.cols}
            energy = {name: events[COMPONENTS[name][3]] * pj for name, pj in c.component_energy_pj.items()}
            words_in, words_out = self.port_words                   # the port traffic: whole words, priced per bit
            energy["port"] = (words_in + words_out) * c.port_width_bits * c.port_pj_per_bit
        energy["total"] = sum(energy.values())
        return energy

    def run(self, x):
        assert len(x) == self.used_rows, f"input X vector must match the used rows count"
        res = self.core.run(x)
        cycles = self.pass_cycles['per_pass']
        energy = self.pass_energy_pj['total']
        return res, cycles, energy


if __name__ == "__main__":
    cfg = "nl_dpe"
    nl_dpe = Core(cfg)
    nl_dpe_pass = CorePass(nl_dpe)
    print(nl_dpe_pass.pass_cycles)

    rng = np.random.default_rng()
    weights = rng.integers(low=-128, high=128, size=(nl_dpe.rows, nl_dpe.cols), dtype=np.int8)
    x = rng.integers(low=-128, high=128, size=nl_dpe.rows, dtype=np.int8)

    nl_dpe.program(weights)
    print(nl_dpe.run(x))
