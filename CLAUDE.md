# CLAUDE.md — NIFA: the NL-DPE FPGA hard-block study (branch `nifa++`)

## The project in one line
Which crossbar size $R \times C$ makes the best NL-DPE (crossbar + ACAM) FPGA hard block for FC layers and one head
of textbook attention, and how NL-DPE compares with DSP-based heads and with Azure-Lily; for a paper. Owned by
Ruthwik since 2026-12-14 (taken over from a collaborator whose folders, `/mnt/vault0/jiajunh5/...`, are not
maintained: never depend on them).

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

## Working conventions

- **Project context:** `local/project/` contains the product definition, tech stack, workflow and style guides.
- **Work tracking:** `jojo-track/idea.md` holds the project's threads and their state; `jojo-track/tracker.md` is the master list; `planner.md` holds the backlog. Each item under `open/` or `archive/` contains `plan.md` (goal, scope, steps) and `status.md` (newest-first log).
- **Plan maintenance:** Keep step markers current (`[ ]` → `[~]` → `[x]`). Record plan changes and their rationale in `status.md`.

### Task and phase logic

- All references to "Items", "Tracks", "Phases", "Tasks", and "Verification Protocols" belong to the
  local jojo-track workflow (`jojo-track/` plus [local-docs/project/workflow.md](local-docs/project/workflow.md)).
- These concepts MUST NOT appear in git commits, public documentation, or architectural descriptions.
- `plan.md` and `status.md` under `jojo-track/` are local orchestration artifacts.

### Source control

- Commit freely on local only feature branches without asking.
- Get user approval before touching any brnahc that is on remote.
- Write plain imperative commit messages describing functional or architectural changes. No conventional-commit prefixes or scopes.
- Keep local workflow rules, tracking terminology and workspace artifacts out of commit messages. Never include session trailers or links in commits or PR descriptions.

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