# NIFA: an NL-DPE hard block for FPGAs

Which analog crossbar size $R \times C$ makes the best NL-DPE (crossbar + ACAM) hard block on an FPGA, for fully
connected layers and one head of textbook attention, and how does it compare with DSP-based designs and with
Azure-Lily?

| folder | holds |
|---|---|
| `dpe/` | the block: its RTL (`dpe`), spec, testbench and cost model. `dpe/README.md` |
| `vtr/` | the FPGA architectures with the block, the crossbar sizes and workload shapes (`space.py`), and the VTR flow. `vtr/README.md` |
| `atlas/` | the ATLAS compilation flow (`itsruthwik/atlas`, branch `Max`), a submodule |
| `jojo-track/` | the project tracker, a submodule |
| `work/` | runs and logs; never committed |
| `local/` | not in git: data that must not be in git, and work taken out of it (the crossbar-size DSE `local/dse/`, the DSP comparison study `local/dsp_study/`); copied from the owner's machine when needed |

## Environment

- `python3` with numpy on `PATH` (3.11 or later); matplotlib for figures.
- Verilator for the block's testbench (`dpe/README.md`).
- VTR for synthesis: `VTR_ROOT` set to a built checkout (`vtr/README.md`).

Code is imported by package path from the repository root (`from vtr.space import CONFIGS`); every script runs
from the root: `python3 <folder>/<script>.py`.

## ATLAS

The submodule needs a fetch after the clone. Its own submodule gemm-ip-gen is a private repository whose HTTPS
address fails, so point it at SSH before the nested update:

```bash
git submodule update --init atlas
git -C atlas config submodule.gemm-ip-gen.url git@github.com:itsruthwik/gemm-ip-gen.git
git -C atlas submodule update --init --recursive
```

The working rules for agents are in `AGENTS.md`; plans, status and decisions in `jojo-track/`.
