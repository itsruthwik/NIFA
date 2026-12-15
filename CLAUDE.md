# CLAUDE.md — NIFA: the NL-DPE FPGA hard-block study (branch `nifa++`)

## The project in one line
Which crossbar size $R \times C$ makes the best NL-DPE (crossbar + ACAM) FPGA hard block for FC layers and one head
of textbook attention, and how NL-DPE compares with DSP-based heads and with Azure-Lily; for a paper. Owned by
Ruthwik since 2026-12-14 (taken over from a collaborator whose folders, `/mnt/vault0/jiajunh5/...`, are not
maintained: never depend on them).

## Where plans and status live
**`jojo-track/`** (submodule, branch `nifa`): `idea.md` (the project), `tracker.md` (open and archived items),
`planner.md` (backlog), `open/<item>/{plan,status}.md`. Every plan, status entry and decision goes there, never in
this repository. The collaborator's records (`LEDGER.md`, `memory.md`, `docs/atlas_*`, `dsp_study/exp.md`,
`dsp_study/design_notes.md`, the `PLAN.md` files) are in `jojo-track/archive/legacy-records/files/<old path>`; a
code comment that cites "exp.md D15", "LEDGER", "design_notes.md" or "PLAN.md" means that archived file.

## Threads and their state (2026-12-14)
| thread | code | state |
|---|---|---|
| Stage 1: crossbar-size DSE | `rtl/`, `sim/legacy/`, `dse/stage1/`, `dse/results/stage1/` | done, frozen (90 VTR builds, 2026-10-23/26) |
| ATLAS flow | `atlas/` (submodule, branch `Max`) | GEMM and GEMM + fused ReLU through Catapult and SCVerify cosim (2026-11-26, 0 errors in 8 frames); VTR not run; DIMM / softmax / activation IPs not started |
| dsp_study: DPE-based vs DSP-only vs Hybrid head | `dsp_study/` | sweep at n = 2048 done (78 points × 3 seeds); accuracy on real weights done; open: R5 (DSP-only Fmax 88.7 → 50.5 MHz from d_model 256 to 384), the "similar accuracy" limit, ACAM decision trees (D42) |
| Stage 2: share of the FPGA in DPE tiles | `dse/stage2/`, `dse/results/stage2/` | on hold since 2026-11-05 (312 VPR runs; F barely moves, cannot rank tiles); needs a redesign |
| Simulator for larger workloads | `sim/` | works; DIMM job ~20 cycles short per job vs the legacy model (`jojo-track/planner.md`) |

## Layout
- `rtl/` the head's RTL: twins `sim/` (behavioral `dpe`) and `vtr/` (bare `dpe`), `tb/`, `oracle/`, `spec/`, `tools/`.
- `sim/` the simulator (`core.py`, `kernel.py`, `schedule.py`, `tests/`); `sim/legacy/` the RTL-exact one behind the
  published results.
- `dse/` `space.py` (sizes and shapes, shared), `vtr/` (arch XMLs and the VTR flow, shared), `smoke.sh`, `stage1/`
  (scripts, `docs/experiment.md`), `stage2/`, `results/stage1|stage2/`.
- `dsp_study/` the side study (`README.md`, `scripts/`, `tb/`, `dpe|dsp|hybrid/`, `results/`).
- `atlas/` ATLAS (`itsruthwik/atlas`); `jojo-track/` the tracker; `work/` runs and logs, gitignored.
- `local/` gitignored, never committed: data that must not be in git and files taken out of it, at their old
  repository paths. `local/dsp_study/` holds the BERT-Large ACAM data that `dsp_study/acam_dt.py` reads (its three
  tests SKIP without it); `local/sim/gemm.py` (dead stub), `local/sim/legacy/demo.ipynb`, `local/dsp_study/image.png`.
  A fresh clone has no `local/`: copy it from the owner's machine when needed.

## Session start
1. `jojo-track/tracker.md` and the `status.md` of each open item.
2. `git status`, `git log --oneline -5`, `git submodule status`.
3. `bash dse/smoke.sh` after touching the simulator or DSE scripts (2 min): `sim/` tests, RTL gates, the legacy tests,
   stage 1 re-priced against the frozen results. It calls `python3`: the system one has no numpy, so put a Python with
   numpy (and matplotlib for the figures) first on `PATH`. RTL gates alone: `python3 rtl/tools/check_twins.py;
   python3 rtl/tools/lint_rtl.py; python3 rtl/tools/check_head_params.py`.

## This machine (`en4230429l`)
- VTR (with yosys) at `$VTR_ROOT` = `/mnt/vault0/rsunketa/vtr-vtr` (`build/bin/yosys`). Some scripts fall back to the
  collaborator's VTR path if `VTR_ROOT` is unset: always set it.
- Catapult: `MGC_HOME=/home/tools/siemens/catapult/Mgc_home`, `$MGC_HOME/bin` on `PATH`,
  `$MGC_HOME/pkgs/dcs_gcc/gcc-13.4.0/lib64` on `LD_LIBRARY_PATH`, license from `SALT_LICENSE_SERVER`. Questa:
  `/opt/siemens/questasim/linux_x86_64`. iverilog in `/usr/local/bin`.
- 32 cores, 62 GB RAM (often < 10 GB free: other users' jobs), `/mnt/vault0` 91 % full. VPR peaks: 5–20 GiB for a
  DPE-based head, ~60–75 GiB for DSP-only d_model 768 (does not fit here). `vtr_dse.py --self-test` waits forever
  when < 12 GiB is free.
- SSH to GitHub fails (host key not verified); HTTPS works. `atlas/` is not checked out in this clone and
  `atlas/.venv` does not exist (`make setup`, only on the owner's go).

## Rules
These were set while the collaborator ran the project; they stand until the owner revises them (open decision D4 in
`jojo-track/open/repo-cleanup/plan.md`).
- **Runs.** `export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/work/tmp`; every run file under `work/`. A VTR run, or any
  long run, starts only on the owner's explicit go (a message about run settings is not a go), in the background, not
  polled; kill a process only by an explicit PID. Long runs: `setsid nohup ... >> log 2>&1 < /dev/null &`. An iverilog
  launch needs the owner's approval (RTL verification is small: 64×64 crossbars). Paths handed to VTR are absolute.
- **The agent cannot** `rm`, `mv`, `git rm`, `git checkout --` or `git push`, and never force-pushes. To delete or
  move: a script with a dry run and `--go` for the owner. The owner pushes. Commit only when asked; submodules
  bottom-up (the submodule's commit, then the gitlink here), pushed in the same order.
- **RTL.** The twins are two hand-maintained files: no `ifdef` single source, no generated copy; shared edits go in
  both; `check_twins.py` gates the pair. Weights are preloaded at zero simulated time, never strobed. No runtime
  products (`a*b`, `idx % N`, `x[i*W +: W]`) in datapaths (`lint_rtl.py`). Fix VTR problems by editing the RTL only;
  the flow is a black box read through pass/fail, Fmax, critical path and resources. Gate every VTR result on the
  crossbar count. Per module: spec → oracle → model → RTL → GATE 2 on 64×64 → a VTR smoke of the module alone →
  composition.
- **Simulator.** Edit `core.py`, `kernel.py`, `schedule.py` only on the owner's go. General and simple, camelCase,
  the RTL's parameter names (`N_E`, `B_kv`). Target: within 10–15 % of the RTL's cycles, not equality; generality over
  workloads and operators. `sim/legacy/` is frozen apart from path fixes.
- **ATLAS.** Edits inside `atlas/` and its submodules go on each repository's `Max` branch, bottom-up (hls4ml-gemm or
  gemm-ip-gen, then atlas with its gitlinks, then the gitlink here); keep `atlas/.gitmodules` as upstream has it. Our
  code in a subfolder of each module it extends (the IP target in gemm-ip-gen `src/targets/nldpe/`); passes through
  hls4ml's public API and the config's `Flows`. The target is invoked as `tensor_slice` is:
  `ATLASConfig.Model: {Target: nldpe, Rows: R, Cols: C}` via `run_atlas_flow.py --config`. Atlas's chain as it is
  (convert → write → gemm-ip-gen → build); our IP is a gemm-ip-gen target, never a bypass. Our oracle (`rtl/oracle/`)
  is the only reference; nothing is compared with Keras. 8-bit codes at NL-DPE nodes; no bias; a GEMM with $M > 1$
  rows is the multi-pass GEMM $[M, K, N]$; fuse a GEMM with its ReLU when $K \le R$, else the ReLU runs in soft logic.
  **Our RTL is always copied from `rtl/`, never rewritten without the owner's approval.** VTR runs an auto layout on
  `dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml`. HLS is Catapult. No IP code before its design doc.
- **Docs first.** A parameter, workload or metric enters code only after it is in `dse/stage1/docs/` or `rtl/spec/`.
  The attention row is a *head*, not a layer. Hardware numbers (cycles, Fmax, area) are estimates until a run backs
  them; say which run.
- **Results.** `dse/results/` and `dsp_study/results/` are frozen data. The run folders behind them are gone, so the
  committed tables are the only record. `dse/stage1/run_all.sh` rewrites `dse/results/stage1/` in place: rehearse on a
  copy (`DSE_RESULTS=/abs/path/to/copy`); restore a clobbered file with `git show HEAD:<path> > <path>`. Say "old" for
  the 40-bit design and "pre-bit-plane" for the RTL before 2026-10-22, never "v2".

## The experiment in numbers (stage 1)
- 9 configs: $R \in \{64, 128, 256, 512\}$, $C \in \{64, 128, 256\}$, $C \le R$, so $I = \min(R, C) = C$. The crossbar
  takes one bit plane of its $R$ rows per cycle and drains one plane of its $C$ columns; $P = 8$ planes; load 0–7, fire
  1–8, ACAM at 9, drain 10–17: a pass alone takes 18 cycles, passes start every 10 (`rtl/spec/xbar.md`). 64×64 is the
  RTL's validation size; the VTR smokes run at 128×64.
- FC: four GEMMs $(K, N) \in \{(512,128), (2048,256), (256,512), (512,512)\}$, batch 1. Attention: one head, six shapes
  (`dse/space.py`), the fixed mapping $P_{proj} = 1$, $N_E = d$, $N_{EP} = 2d$, $N_{EXP} = 2$, $N_{OC}$ by the floor
  rule, $B_{kv} = 16$, $X_S = 16$, $B_q = S = \min(n, I)$.
- Cycles: the simulator's, $T = t_{done} - t_{start}$. Energy: frozen per-operation prices (`sim/nl_dpe.json`). Area:
  $(\mathrm{CLB} + \sum W H + 2\,\mathrm{mem}) \times 66{,}117$ MWTA from VPR's counts; tile $H = \lceil \max(R + 7, C
  + 5)/60 \rceil$, no DAC. Fmax: VTR, mean of seeds 11/13/17 at channel width 300 (FC-2048x256@512×64: seeds 11/31/47).
- Fronts: FC 512×256 alone; attention 128×64 → 256×64 → 512×64 → 256×128 → 512×256; across the families 512×64 ($d$
  0.383) and 256×64 (0.390). Pages: `dse/results/stage1/{adp/dse_results.html, edap/dse_results_edap.html,
  workload/dse_workload_analysis.html}`. The C = 64 front is no evidence that R matters (cycles within 0.2 %, Fmax gaps
  inside the 7 % seed noise): say "C = 64; R not resolved; 128×64 the smallest".

## dsp_study essentials
Three heads: DPE-based (stage-1 RTL), DSP-only, Hybrid (the DPE projections + the DSP DIMM and softmax, the same files
byte for byte; only `hybrid/attention.v` is glue; gate `scripts/check_modules.py`). Builds by `scripts/build.py`
(synthesis once, VPR per seed 11 → 13 → 17 from the cache; resume = the same command). Every head is sized so its
busiest block type is at most 90 % used (D15); a point's Fmax is the mean of its three seeds (D17). The measure is the
GAIN over DSP-only = DSP ADP / head ADP (D28). State: `python3 dsp_study/status.py`. Tests: `dsp_study/tb/test_*.py`
(178; two of them start iverilog). `scripts/mapping.py` must mirror every RTL guard.

## ATLAS essentials
Setup: `git submodule update --init atlas`, then `git -C atlas config submodule.gemm-ip-gen.url
git@github.com:itsruthwik/gemm-ip-gen.git` (private), `git -C atlas submodule update --init --recursive`, each of
`atlas`, `atlas/gemm-ip-gen`, `atlas/hls4ml-gemm` on `Max`, then `cd atlas && make setup` (with `PIP_CACHE_DIR` and
`TMPDIR` under `work/`). Example: `atlas/example/nldpe/mlp_flow/` (`./run.sh`; `output/` in git = one complete
Catapult run). Tests: `cd atlas && .venv/bin/python -m nldpe.test_passes|test_graph_check|test_csim|test_rtl
--out-dir <absolute work folder>`. Next step: VTR of `output/rtl/myproject_vtr.v` (gate: 6 `dpe` blocks).

## Pitfalls (each cost real time)
- Parmys aborts on a depth-1 memory and on arrays with 1 write / many reads; Yosys collects a 2-D register array
  written in a clocked loop into one many-port memory (use one wide register). `vtr_dse.py --elab-only` lists inferred
  memories before a long run.
- Yosys accepts an out-of-range part select (`t[LW-1:0]` at `LW = 0`) and makes it undef; iverilog rejects it. Before
  a build at a new size: iverilog elaboration, and grep the elaboration log for "out of bounds".
- `equivalent="full"` on the crossbar tile's data pins makes VPR abort after routing: the arch XMLs say `"none"`.
- A VTR run folder name includes the hash of circuit + arch XML: any RTL edit, even a comment, renames every folder.
- Icarus: part-select assigns into one shared vector make DIMM cases take > 25 min (give each element its own net);
  `rtl_gate2.py` reuses a compiled testbench (`.ok` stamp): use a fresh `--work` after an RTL edit.
- Fusing changes values: fused $\mathrm{trunc8}(\max(s,0))$, unfused $\max(\mathrm{trunc8}(s),0)$. Row tiles add
  modulo 256.
- hls4ml: `compile()` rewrites the project (`gemm_config.json`, `build_lib.sh`); `trace()` rebuilds the library; a
  Dense's weights are stored $N \times K$, an EinsumDense's $K \times N$; a relative `OutputDir` lands in
  `atlas/outputs/`. atlas's `.gitignore` has `configs*` (new config files need `git add -f`).
- Catapult reads `ac_blackbox().verilog_files(...)` relative to the C++ header's folder, and Questa runs in the project
  folder: name cores and hex files by absolute path. The cosim check is SCVerify's comparison and error counts, not
  `rtl_cosim_results.log` (the testbench writes the C outputs there too).
- `sim/kernel.py` imports `core` and `utils` by name: put `sim/` on `sys.path` to import it.
