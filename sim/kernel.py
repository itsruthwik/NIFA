"""kernel.py — operators mapped onto the fabric. A kernel does its mapping in __init__ and says what one unit of its
work costs: latency (one unit alone), interval (between two units back to back) and energy. Every cycle count comes
from the three timing rules of Kernel (passes, tree, stream), never from an RTL latency."""
from __future__ import annotations

from abc import ABC, abstractmethod

from sim.core import Core, CorePass
from sim.utils import ceilDiv, clog2
import math

class Kernel(ABC):
    def __init__(self, core: Core):
        self.core = core
        self.crossbars = 0

    @property
    @abstractmethod
    def latency(self) -> int:
        """cycles of one unit alone, from its first input to its result"""

    @property
    @abstractmethod
    def interval(self) -> int:
        """cycles between two units back to back"""

    @abstractmethod
    def unit_energy_pj(self) -> dict[str, float]:
        """energy of one unit, by part"""

    def cycles(self, n: int) -> int:
        """n units back to back"""
        return 0 if n == 0 else self.latency + (n - 1) * self.interval

    def energy_pj(self, n: int) -> dict[str, float]:
        """n units, by part, and the total"""
        energy = {name: n * pj for name, pj in self.unit_energy_pj().items()}
        energy["total"] = sum(energy.values())
        return energy

    # the timing rules
    @staticmethod
    def passes(xbar: CorePass, n: int = 1) -> int:
        """n passes back to back on one crossbar group: a new pass every interval; the last one loads its planes,
        fires its last plane one cycle later, goes through the output stage in one cycle, then drains"""
        c = xbar.pass_cycles
        return (n - 1) * c["interval"] + c["load"] + 2 + c["drain"]

    @staticmethod
    def tree(inputs: int) -> int:
        """a CLB reduction over `inputs` values, one adder level per cycle"""
        return clog2(inputs)

    @staticmethod
    def stream(num_bytes: int, width_bits: int) -> int:
        """num_bytes through a port of width_bits, one word per cycle"""
        return ceilDiv(8 * num_bytes, width_bits)


class GEMM(Kernel):

    def __init__(self, core: Core, K: int, N: int, mode: str = "identity"):
        super().__init__(core)
        if K < 1 or N < 1:
            raise ValueError(f"GEMM needs K, N >= 1 (got K = {K}, N = {N})")
        if mode not in core.modes:
            raise ValueError(f"mode {mode!r} not available on {core.name} (modes {core.modes})")
        self.K, self.N, self.mode = K, N, mode
        self.v = ceilDiv(K, core.rows)                                         # row tiles
        self.h = ceilDiv(N, core.cols)                                         # column tiles
        self.crossbars = self.v * self.h
        self.add_tree_depth = self.tree(self.v)
        self.tile_rows = [min(core.rows, K - i * core.rows) for i in range(self.v)]   # rows in use, per row tile
        self.xbar = CorePass(core)                                             # the rows in use change no cycle

    @property
    def latency(self) -> int:
        return self.passes(self.xbar) + self.add_tree_depth

    @property
    def interval(self) -> int:
        return self.xbar.pass_cycles["interval"]

    def unit_energy_pj(self) -> dict[str, float]:

        clb, bram = self.core.fabric["clb"], self.core.fabric["block_ram"]
        column_tile = sum(CorePass(self.core, rows).pass_energy_pj["total"] for rows in self.tile_rows)
        return {
            "crossbar": self.h * column_tile,
            "add_tree": self.N * (self.v - 1) * clb["add_pj"],
            "output": math.ceil(self.N * self.core.input_bit_slices / bram["port_width_bits"]) * bram["energy_pj_per_access"],
        }


class DIMM(Kernel):

    def __init__(self, core: Core, M: int, K: int, N: int, N_E: int, requantize: bool = False):
        super().__init__(core)
        self.M, self.K, self.N, self.N_E, self.requantize = M, K, N, N_E, requantize
        self.I = min(core.rows, core.cols)                                     # products per pass, one per column
        self.adds_in_crossbar = core.rows >= 2 * self.I                        # identity stacked twice: the column sum adds the logs
        self.windows = ceilDiv(M * N, self.I)                                  # output windows per job, K passes each
        self.num_passes = self.windows * K                                     # passes per job
        self.waves = ceilDiv(self.num_passes, N_E)                             # farm passes back to back per job
        self.add_tree_depth = self.tree(min(K, N_E)) + (1 if K > N_E else 0)   # + a running sum when K spans waves
        P = core.input_bit_slices
        self.out_bits = P if requantize else P + 1 + clog2(K)                  # a sum of K signed bytes, or int8
        self.crossbars = N_E
        self.xbar = CorePass(core, 2 * self.I if self.adds_in_crossbar else self.I)
        self.log_add_path = 0 if self.adds_in_crossbar else self.tree(2)
        self.requantize_path = self.tree(2) if requantize else 0              # sat8(C >> s): one compare level after the tree

    @property
    def latency(self) -> int:
        """one job: its waves back to back on the farm, then the adder tree and the requantize"""
        return self.passes(self.xbar, self.waves) + self.add_tree_depth + self.log_add_path + self.requantize_path

    @property
    def interval(self) -> int:
        """jobs are independent, so the farm starts the next job's waves right after this job's"""
        return self.waves * self.xbar.pass_cycles["interval"]

    def unit_energy_pj(self) -> dict[str, float]:

        clb, bram = self.core.fabric["clb"], self.core.fabric["block_ram"]
        elements = self.M * self.N
        operand_bits = (self.M * self.K + self.K * self.N) * self.core.input_bit_slices
        return {
            "crossbar": self.num_passes * self.xbar.pass_energy_pj["total"],
            "add_tree": elements * (self.K - 1) * clb["add_pj"],
            "log_adds": 0.0 if self.adds_in_crossbar else elements * self.K * clb["add_pj"],
            "requantize": elements * clb["compare_pj"] if self.requantize else 0.0,
            "reads": math.ceil(operand_bits / bram["port_width_bits"]) * bram["energy_pj_per_access"],
            "output": math.ceil(elements * self.out_bits / bram["port_width_bits"]) * bram["energy_pj_per_access"],
        }


class Softmax(Kernel):


    def __init__(self, core: Core, M: int, L: int, B_kv: int, N_EXP: int = 2, store_tiles: int = 2):
        super().__init__(core)
        self.M, self.L, self.B_kv, self.N_EXP, self.store_tiles = M, L, B_kv, N_EXP, store_tiles
        self.I = min(core.rows, core.cols)                                # scores per EXP pass, one per column
        self.tiles_per_run = ceilDiv(L, B_kv)                             # tiles of one run: M rows over L keys
        self.online = self.tiles_per_run > 1                              # a running max and sum carried between tiles
        self.windows = ceilDiv(M * B_kv, self.I)                          # EXP passes per tile
        self.exp_passes = ceilDiv(self.windows, N_EXP)                    # per EXP crossbar per tile
        self.carry_exps = (self.tiles_per_run - 1) / self.tiles_per_run   # carry-EXP passes per tile: none on a run's first
        self.crossbars = N_EXP + (2 if self.online else 1)                # + the carry-LOG, and online the carry-EXP
        self.exp_xbar = CorePass(core, self.I)
        self.carry_xbar = CorePass(core, M)                               # one value per row: M rows in use

    @property
    def read(self) -> int:
        """the tile's M x B_kv scores through the I-bit datapath, I/8 per cycle"""
        return self.stream(self.M * self.B_kv, self.I)

    @property
    def exp_path(self) -> int:

        return self.stream(self.I, self.I) + self.passes(self.exp_xbar, self.exp_passes) + self.tree(self.B_kv)

    @property
    def rescale(self) -> int:
        return self.tree(2) + self.passes(self.carry_xbar) if self.online else 0

    @property
    def update(self) -> int:
        return (self.tree(2) if self.online else 0) + self.passes(self.carry_xbar)

    @property
    def latency(self) -> int:
        return self.read + self.tree(self.B_kv) + max(self.exp_path, self.rescale) + self.update

    @property
    def interval(self) -> int:
        exp = self.exp_passes * self.exp_xbar.pass_cycles["interval"]
        carry = self.rescale + self.update if self.online else self.carry_xbar.pass_cycles["interval"]
        return max(self.read, exp, carry, ceilDiv(self.latency, self.store_tiles))

    def unit_energy_pj(self) -> dict[str, float]:
        clb, bram = self.core.fabric["clb"], self.core.fabric["block_ram"]
        P, scores = self.core.input_bit_slices, self.M * self.B_kv
        memory_bits = 4 * scores * P + self.carry_exps * self.M * (P + 1) + self.M * P / self.tiles_per_run
        return {
            "exp": self.windows * self.exp_xbar.pass_energy_pj["total"],
            "carry": (self.carry_exps + 1) * self.carry_xbar.pass_energy_pj["total"],
            "compares": (scores + (self.M if self.online else 0)) * clb["compare_pj"],
            "adds": (2 * scores + (2 * self.M if self.online else 0)) * clb["add_pj"],
            "memory": math.ceil(memory_bits / bram["port_width_bits"]) * bram["energy_pj_per_access"],
        }


class Rescale(Kernel):

    def __init__(self, core: Core, M: int, N: int, L: int, B_kv: int, N_OC: int, feed_buffers: int = 1):
        super().__init__(core)
        self.M, self.N, self.L, self.B_kv, self.N_OC, self.feed_buffers = M, N, L, B_kv, N_OC, feed_buffers
        self.I = min(core.rows, core.cols)                                # values per pass, one per column
        self.blocks_per_run = ceilDiv(L, B_kv)                            # blocks of one run: M rows over L keys
        self.windows = ceilDiv(M * N, self.I)                             # windows of I values per block
        self.waves = ceilDiv(self.windows, N_OC)                          # jobs per group per block
        self.rescales = (self.blocks_per_run - 1) / self.blocks_per_run   # rescale waves per block: none on a run's first
        self.crossbars = 2 * N_OC                                         # the EXP group and the LOG group
        self.xbar = CorePass(core, self.I)
        self.feed = self.stream(self.I, self.I)                           # a job's window inputs, I/8 per cycle
        burst = self.xbar.pass_cycles["load"] if feed_buffers < 2 else 0  # one buffer: the next feed waits for this burst
        self.job_spacing = max(self.feed + burst, self.xbar.pass_cycles["interval"])
        self.chain = 2 * (self.feed + self.passes(self.xbar))             # one window per block: rescale, then log

    @property
    def latency(self) -> int:
        return (self.waves - 1) * self.job_spacing + self.chain

    @property
    def interval(self) -> int:
        return max(self.waves * self.job_spacing, self.chain)

    @property
    def epilogue(self) -> int:
        """once per run, after its last block: O = exp(lo - log l) on the EXP group, then the saturation to int8"""
        return (self.waves - 1) * self.job_spacing + self.feed + self.passes(self.xbar) + self.tree(2)

    def unit_energy_pj(self) -> dict[str, float]:
        clb, bram = self.core.fabric["clb"], self.core.fabric["block_ram"]
        P, values = self.core.input_bit_slices, self.M * self.N
        memory_bits = values * (P + 1 + clog2(self.B_kv)                 # read o_part (PV wrote it): B_kv signed bytes
                                + 2 * P                                  # write lo, read it back
                                + 2 * P * self.rescales                  # write e, read it back, on rescale blocks
                                + 2 * P / self.blocks_per_run)           # once per run: the epilogue reads lo, writes O
        return {
            "log": self.windows * self.xbar.pass_energy_pj["total"],
            "exp": self.windows * self.xbar.pass_energy_pj["total"],     # the rescales and the epilogue: one per window
            "adds": 2 * values * clb["add_pj"],                         # o' every block; log a + lo, or lo - log l per run
            "memory": math.ceil(memory_bits / bram["port_width_bits"]) * bram["energy_pj_per_access"],
        }
