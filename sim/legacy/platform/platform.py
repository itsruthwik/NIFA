"""platform.py — `Platform`: the crossbar type the models run on (sim/legacy/simulator.md §4.7).

A config (<name>.json in this folder or in sim/, or any path) gives the shared `fabric` (block RAM and CLB prices) and
the `compute_tile`. NL-DPE (sim/nl_dpe.json, the platform in use) names the block, `"block": "dpe"`: its components,
port and prices are the block model's (dpe/utils/nldpe.py, dpe/utils/nl_dpe.json), the config adds the default size.
`azure_lily.json` is kept as data so the layer stays open for a second crossbar type (user decision 2026-10-14): its
tile lists the components with their area and energy per unit, a fixed-width port (`port_width_bits`) and the buffers'
`buffer_size` entries:

  component      area unit                        energy charged per pass (prices.py)
  crossbar       cell (rows x cols)               input_bit_slices fires x cells x e_cell
  input_buffer   entry (buffer_size)              3 x rows bytes x e_byte
  output_buffer  entry (buffer_size)              2 x cols bytes x e_byte
  adc            ADC (ceil(cols / cols_per_adc))  input_bit_slices x active columns x e_conversion

The output stage (acam or adc) lists the modes its crossbars can run. The prices follow the v2 charter
(v2/sim/spec/simulator.md §4) and are analytical, never measured hardware truth.

Named `platform.py` inside the package; a script's own folder is never this one, so numpy's import of the stdlib
`platform` module is safe.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from dpe.utils import nldpe

CONFIG_DIRS = (Path(__file__).resolve().parent,       # azure_lily.json
               Path(__file__).resolve().parents[2])   # sim/: nl_dpe.json, shared with sim/core.py
COMPONENTS = {  # a config's tile (azure_lily.json): name: (area unit, area key, energy key, energy charged per)
    "crossbar":      ("cell",   "area_um2_per_cell",  "energy_pj_per_cell",       "bit_slice"),
    "input_buffer":  ("entry",  "area_um2_per_entry", "energy_pj_per_byte",       "input_byte"),
    "output_buffer": ("entry",  "area_um2_per_entry", "energy_pj_per_byte",       "output_byte"),
    "adc":           ("adc",    "area_um2_per_adc",   "energy_pj_per_conversion", "conversion"),
}


def resolveConfig(source) -> Path:
    candidates = [Path(source)] + [d / name for d in CONFIG_DIRS for name in (Path(source), f"{source}.json")]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"no platform config {str(source)!r} (looked in {', '.join(map(str, CONFIG_DIRS))})")


class Platform:
    def __init__(self, config="nl_dpe", rows: int | None = None, cols: int | None = None):
        if isinstance(config, dict):
            self.path, data = Path("<dict>"), config
        else:
            self.path = resolveConfig(config)
            data = json.loads(self.path.read_text(encoding="utf-8"))
        tile = data["compute_tile"]
        self.name = data["platform_name"]
        self.fabric = data["fabric"]
        self.rows = tile["rows"] if rows is None else rows
        self.cols = tile["cols"] if cols is None else cols
        self.block = tile.get("block") == "dpe"
        if self.block:                                    # the NL-DPE block: the model's rules and data
            self.bufferSize = None
            self.inputBitSlices = nldpe.P
            self.portFixedWidthBits = None
            self.components = dict(nldpe.COMPONENTS)
            self.outputStage = "acam"
            self.units = nldpe.units(self.rows, self.cols)
            self.areaUm2 = nldpe.area_um2(self.rows, self.cols)
            self.eventEnergyPj = nldpe.event_energy_pj(self.rows, self.cols)
        else:                                             # a fixed-width port (azure_lily.json, kept as data)
            self.bufferSize = tile["buffer_size"]
            self.inputBitSlices = tile["input_bit_slices"]
            self.portFixedWidthBits = tile["port_width_bits"]
            self.portEnergyPjPerBit = self.fabric["block_ram"]["energy_pj_per_access"] / self.portFixedWidthBits
            self.components = {name: tile[name] for name in COMPONENTS if name in tile}
            self.outputStage = "adc"
            self.units = {name: self._units(name) for name in self.components}
            self.areaUm2 = {name: self.units[name] * component[COMPONENTS[name][1]]
                            for name, component in self.components.items()}
            self.eventEnergyPj = {  # per fire (crossbar: the whole array), byte, or conversion
                name: component[COMPONENTS[name][2]] * (self.units[name] if name == "crossbar" else 1)
                for name, component in self.components.items()}
        self.modes = tuple(self.components[self.outputStage]["modes"])
        self.totalAreaUm2 = sum(self.areaUm2.values())

    def _units(self, name: str) -> int:
        unit = COMPONENTS[name][0]
        if unit == "cell":
            return self.rows * self.cols
        if unit == "entry":
            return self.bufferSize
        return math.ceil(self.cols / self.components["adc"]["cols_per_adc"])

    @property
    def clockMhz(self):
        return self.fabric["clock_mhz"]

    @property
    def totalAreaMm2(self) -> float:
        return self.totalAreaUm2 / 1e6

    @property
    def totalAreaMwta(self) -> float:
        return self.totalAreaUm2 / nldpe.TILE["um2_per_mwta"]

    def __repr__(self) -> str:
        return f"Platform({self.name!r}, {self.rows}x{self.cols}, {self.outputStage}, modes={list(self.modes)})"
