# NIFA: an NL-DPE hard block for FPGAs

Which analog crossbar size $R \times C$ makes the best NL-DPE (crossbar + ACAM) hard block on an FPGA, for fully
connected layers and one head of textbook attention, and how does it compare with DSP-based designs and with
Azure-Lily?

| folder | holds |
|---|---|
| `dpe/` | the block: its RTL (`dpe`), spec and stimulus generator. `dpe/README.md` |
| `vtr/` | the FPGA architectures with the block, the crossbar sizes and workload shapes (`space.py`), and the VTR flow. `vtr/README.md` |
| `sim/` | the Python simulator: a light cost model of workloads on crossbar fabrics; `sim/legacy/`, the RTL-exact model of the block and the modules. `sim/README.md` |
| `rtl/` | the modules built on the block (GEMM, DIMM, online softmax, accumulator, the attention head), with their testbenches, specs, oracles (the block's included) and gates. `rtl/README.md` |
| `atlas/` | the ATLAS compilation flow (`itsruthwik/atlas`, branch `Max`), a submodule |
| `jojo-track/` | the project tracker, a submodule |
| `work/` | runs and logs; never committed |
| `local/` | not in git: data that must not be in git, and work taken out of it (the crossbar-size DSE `local/dse/`, the DSP comparison study `local/dsp_study/`); copied from the owner's machine when needed |

## Environment

- `python3` with numpy on `PATH` (3.11 or later); matplotlib for figures.
- iverilog for the RTL testbenches.
- VTR for synthesis: `VTR_ROOT` set to a built checkout (`vtr/README.md`).

Code is imported by package path from the repository root (`from sim.legacy.models.fc import fc`,
`from sim.core import Core`); every script runs from the root: `python3 <folder>/<script>.py`.

## Checks

```bash
bash checks.sh      # about a minute: the simulator's tests, the legacy model's tests, the arch XMLs, the RTL gates
```

No VTR run and no RTL simulation start from it: a synthesis run (`vtr/`) or a module's RTL simulation
(`rtl/tb/<module>/run_*_rtl.py`, iverilog) is started on purpose.

## ATLAS

The submodule needs a fetch after the clone. Its own submodule gemm-ip-gen is a private repository whose HTTPS
address fails, so point it at SSH before the nested update:

```bash
git submodule update --init atlas
git -C atlas config submodule.gemm-ip-gen.url git@github.com:itsruthwik/gemm-ip-gen.git
git -C atlas submodule update --init --recursive
```

The working rules for agents are in `AGENTS.md`; plans, status and decisions in `jojo-track/`.
