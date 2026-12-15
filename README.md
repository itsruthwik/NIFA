# NL-DPE on an FPGA: the crossbar-size DSE for FC layers and one attention head

Which crossbar size $R \times C$ makes the best NL-DPE hard block for an FPGA, for fully connected layers and for one
head of textbook attention? This repository holds the three parts of the answer: the RTL that was synthesized, the
simulator that priced it, and the design-space exploration that ranked it.

| folder | holds |
|---|---|
| `rtl/` | the head's RTL, one file per module, as two hand-maintained twins: `sim/` (simulation, with the behavioral `dpe` crossbar) and `vtr/` (synthesis, with the bare `dpe` hard block); `tb/` the testbenches and case writers, `oracle/` the numpy references, `spec/` the module specs and the architecture, `tools/` the gates. `rtl/README.md` |
| `sim/` | the simulator: `core.py` (one crossbar and one pass, cycles and energy from `nl_dpe.json` / `azure_lily.json`), `kernel.py` (GEMM, DIMM, Softmax, Rescale mapped onto the fabric), `schedule.py` (when each unit of a workload runs); `legacy/` the earlier RTL-shaped simulator, the one the published results came from. `sim/README.md` |
| `dse/` | the experiment: `space.py` (6 attention shapes × 9 configs, 4 FC shapes), `vtr/` (the arch XMLs and the VTR flow), `smoke.sh`; `stage1/` (the scripts from the VTR tables to the pages, `run_all.sh`, `price.py`, the write-up `docs/experiment.md`), `stage2/` (the share of the FPGA in DPE tiles, on hold); `results/stage1/` and `results/stage2/` (the frozen tables, rankings, figures and pages). `dse/README.md` |
| `dsp_study/` | the side study: one head as DPE-based, DSP-only and Hybrid, compared on area, Fmax, cycles and accuracy. `dsp_study/README.md` |
| `atlas/` | the ATLAS compilation flow (`itsruthwik/atlas`) as a submodule, on the branch `Max`, where the NL-DPE target is being added |
| `jojo-track/` | the project tracker (submodule, branch `nifa`): plans, status, decisions, backlog |
| `work/` | runs and logs; never committed |

## Quick start

Python 3.10+ with numpy; matplotlib for the figures; iverilog for the RTL testbenches; VTR only for synthesis.

```bash
bash dse/smoke.sh                 # about a minute: the simulator's tests, the RTL gates, the legacy simulator's tests,
                                  # then the 90 builds priced by sim/ from the VTR tables, ranked, tabled against the
                                  # frozen results, and drawn as Pareto fronts (work/smoke/)
python3 dse/stage1/show.py        # the frozen rankings as terminal tables (dse/results/stage1/)
bash dse/stage1/run_all.sh        # the published pipeline on the legacy simulator; rewrites dse/results/stage1/ in place
```

The smoke needs no submodule. For `atlas/`, fetch it after the clone. Its submodule gemm-ip-gen is a private
repository whose HTTPS address fails, so point it at SSH before the nested update:

```bash
git submodule update --init atlas
git -C atlas config submodule.gemm-ip-gen.url git@github.com:itsruthwik/gemm-ip-gen.git
git -C atlas submodule update --init --recursive
```

The smoke never starts VTR. A synthesis run (`dse/vtr/vtr_dse.py`, hours per build) or a module's RTL simulation
(`rtl/tb/<module>/run_*_rtl.py`, iverilog) is started on purpose, never by a wrapper.

## The result, in one paragraph

Nine crossbar configurations, $R \in \{64, 128, 256, 512\}$ by $C \in \{64, 128, 256\}$ with $C \le R$, each synthesized
with VTR for four FC layers and six attention heads (90 builds; `dse/stage1/docs/experiment.md`). The FC front is 512×256 alone;
the attention front runs 128×64 → 256×64 → 512×64 → 256×128 → 512×256 (the head's cycles fall with $C$, its logic area
and Fmax go the other way); across the two families 512×64 and 256×64 sit closest to the origin. Cycles come from the
simulator (pinned to the RTL by its gates), energy from frozen per-operation prices, area from VPR's counts and the
crossbar tile rule, Fmax from VTR (three seeds). The pages: `dse/results/stage1/adp/dse_results.html`,
`dse/results/stage1/edap/dse_results_edap.html`, `dse/results/stage1/workload/dse_workload_analysis.html`.

## Where things came from

This branch (`nifa++`) is the cleaned-up tree of the `v3/` experiment on `main`, laid out as the three folders above.
Everything else that `main` carries (the earlier flows `rtl_flow/`, `softmax_study/`, the DSE-era scripts, the paper
material, the ledger's full log) stayed there; `git log --follow` crosses the renames. The working rules for agents are
in `CLAUDE.md`; plans, status and decisions in `jojo-track/` (the earlier ledger and notes are in its
`archive/legacy-records/`).
