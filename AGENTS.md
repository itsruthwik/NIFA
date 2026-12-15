ASK USER BEFORE EDITING THIS FILE.

## The project in one line
Which crossbar size $R \times C$ makes the best NL-DPE (crossbar + ACAM) FPGA hard block for FC layers and one head
of textbook attention, and how NL-DPE compares with DSP-based heads and with Azure-Lily; for a paper. Owned by
Ruthwik since 2026-12-14 (taken over from a collaborator whose folders on the shared machine are not maintained:
never depend on them).

## Layout
- `dpe/` the NL-DPE block: `rtl/` (`dpe_nldpe.v` behavioral, `dpe_blackbox.v` the VTR port contract), `spec/xbar.md`,
  `tb/` (`tb_dpe.v`, `run_dpe.py`: the RTL against the model), `utils/nldpe.py` (the block model: function, timing,
  cost) with `utils/nl_dpe.json` (every number about the block) and `utils/nldpe_ref.py` (the value oracle of one
  pass). No Python packages here.
- `vtr/` `arch/` (one arch XML per size, from `gen_arch.py`), `clock.sdc`, `space.py` (crossbar sizes and workload
  shapes, defined once), the flow (`smoke.py`, `vtr_dse.py`, `dse_resume.py`, `dse_watch.py`, `run_vtr.py`); runs
  write under `work/vtr/`; needs `VTR_ROOT`.
- `sim/` the Python simulator (`core.py`, `kernel.py`, `schedule.py`, `utils.py`, `tests/`); `sim/legacy/` the
  RTL-exact model (`framework/`, `models/`, `platform/`, `tests/`, `f2_check.py`).
- `rtl/` the modules built on the block: twins `sim/` and `vtr/`, `tb/`, `oracle/` (the numpy oracles of the modules),
  `spec/`, `tools/` (the gates).
- Imports are package paths from the repository root.
- `atlas/` ATLAS (`itsruthwik/atlas`); `jojo-track/` the tracker; `work/` runs and logs, `runs/` scratch, both
  gitignored.
- `local/` gitignored, never committed: data that must not be in git and work taken out of it, at their old
  repository paths. `local/dse/` (the crossbar-size DSE: `stage1/` with `docs/experiment.md`, `stage2/`) and
  `local/dsp_study/` (the DSP comparison study, with the BERT-Large ACAM data `acam_dt.py` reads); neither is
  updated to the current layout. Also `local/sim/gemm.py`, `local/sim/legacy/demo.ipynb`,
  `local/legacy-instructions.md` (the collaborator's working rules). A fresh clone has no `local/`: copy it from the
  owner's machine when needed.

## Working conventions

- **Work tracking:** `jojo-track/idea.md` holds the project's threads and their state; `jojo-track/tracker.md` is the master list; `jojo-track/planner.md` holds the backlog. Each item under `jojo-track/open/` or `jojo-track/archive/` contains `plan.md` (goal, scope, steps) and `status.md` (newest-first log).
- **Plan maintenance:** Keep step markers current (`[ ]` → `[~]` → `[x]`). Record plan changes and their rationale in `status.md`.

### Task and phase logic

- All references to "Items", "Tracks", "Phases", "Tasks", and "Verification Protocols" belong to the
  local jojo-track workflow (`jojo-track/README.md`).
- These concepts MUST NOT appear in git commits, public documentation, or architectural descriptions.
- `plan.md` and `status.md` under `jojo-track/` are local orchestration artifacts.

### Source control

- Commit freely on local only feature branches without asking.
- Get user approval before touching any branch that is on remote.
- Write plain imperative commit messages describing functional or architectural changes. No conventional-commit prefixes or scopes.
- Keep local workflow rules, tracking terminology and workspace artifacts out of commit messages.
- Never include session trailers or links in commits or PR descriptions. Add Co-Authored by line.

### Workspace isolation

- All file writes, temporary artifacts and command executions must stay within the project root.
- Never use `/tmp/` or external scratch directories. Use workspace-local `runs/` for temporary storage, overriding default scratchpad locations.

### Development workflow

- **Design drives tests, not vice versa.** Follow Red → Green → Refactor. Adapt verification to intended changes, never the reverse. Record intentionally broken tests and their causes in `status.md` for later rewrite. Unexplained failures are bugs; new behaviour requires new tests.
- **Keep testing lean.** Test only distinct, lasting behaviour; avoid redundant cases, seeds and infrastructure.

### Code quality

Apply to all new and touched files.

- **Complete changes.** Remove obsolete features and all associated code, tests, configuration, scripts and documentation together. Record removed tests in `status.md`. Renames and moves update every reference without compatibility shims or dual paths. Grep obsolete identifiers before committing.
- **No unnecessary code or duplication.** Keep only what is used. Maintain one source of truth for constants, rules, bounds and documentation.
- **Readable code.** Use descriptive names, logical grouping, whitespace and readable expressions. Comment non-obvious logic where it occurs, explaining why rather than what. Keep comments concise; longer explanations belong in docstrings or docs. Historical context and work logs belong in `status.md`.
- **Keep documentation accurate.** Every referenced path and identifier must exist.