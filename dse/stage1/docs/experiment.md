# v3 experiment: crossbar-size DSE on NL-DPE (FC + attention)

Status: 2026-10-26, the results of the bit-plane RTL (the DSE sweep of 2026-10-23/26) are in §8–§9. First written
2026-10-14 as a draft for review. The user decided on 2026-10-14:
- the folder is `v3/` (on `main`; since 2026-11-03 the branch `nifa++` lays it out as `rtl/`, `sim/`, `dse/`);
- $n$ is fixed at build time;
- an attention row is one head: the Q / K / V projections and the attention core. It is built from general modules
  (GEMM, tiled DIMM, online softmax; `architecture.md`) and has no output projection;
- `dse_v2` step 7 and `simnext` are frozen;
- the mapping search of §4 is adopted, including the $P_{proj}$ RTL work;
- every crossbar pass uses only the rows and columns in use, at most $I = \min(R, C)$ for a conversion;
- the tiled DIMM is cut into slices of 16 crossbars. This is fixed, not searched.

Writing this document needed no run. Every number is quoted from a named earlier run or derived from the formulas
here; model-only figures are marked as such. Module structure: `architecture.md`. Earlier parameter measurements,
made on an earlier layer model: `mapping_tiling.md`.

## 1 Question

Which crossbar size $(R, C)$ makes the best NL-DPE FPGA for FC layers and for textbook attention, when every
(config, workload) runs on its best mapping? The metric is $\mathrm{EDAP} = E \cdot D \cdot A$ per (config,
workload), ranked per family (§5).

## 2 Design space

$$
\text{point} = (R, C) \times \text{workload}, \qquad \text{row} = \text{point} \times \text{picked mapping}
$$

The config and the workload are given (§2.1, §3). The mapping is the only free choice inside a point (§4). Shape,
config and mapping are all build-time parameters, so each row is one VTR circuit.

### 2.1 Configs

- **9 configs (user, 2026-10-23: 64×64 added to the eight of 2026-10-22):** $R \in \{64, 128, 256, 512\}$,
  $C \in \{64, 128, 256\}$, $C \le R$, so $I = \min(R, C) = C$. The 1024-row arrays and 128×256 left with the
  row-parallel tile rule (§5.1): every config has $C \le R$, and the COFFE local-crossbar sweep stops at $R = 512$.
  - 64×64 is also the size of the RTL's functional validation (GATE 2; the square-array branch of the DIMM, the adders
    in logic). It was validation-only until 2026-10-23.
  - The VTR smoke point is 128×64 since 2026-10-23 (user: the smallest array with the add in the crossbar's rows,
    $R = 2C$, the same $I$ as 64×64); it was 256×128 until then (that smoke of the trimmed bit-plane RTL was stopped in
    ABC).
  - Until 2026-10-22: $R \in \{128, 256, 512, 1024\} \times C \in \{64, 128, 256\}$, 12 configs (the results of
    §8–§9 as of 2026-10-16).
- Arch XMLs: `dse/vtr/arch/nl_dpe_{R}x{C}_auto.xml` (`dse/vtr/gen_arch.py`, `--check`): the row-parallel tiles, no swappable
  pins (VPR's post-route pin fix-up aborts on them, 2026-10-23). v2's XMLs (the pre-bit-plane port and the legacy
  tiles) served the 2026-10-16 run and left the tree on 2026-10-23 (user: one folder, one set of result files).
  The auto layout grows the grid to fit the circuit. The area is a resource sum (§5), so grid growth does not enter
  the metric.
- Platform constants: the row-parallel interface, $R$ bits in and $C$ bits out per cycle as bit planes, `P` = 8 planes
  per window, a pass every 10 cycles (`rtl/spec/xbar.md`). The pre-bit-plane design loaded 5 bytes per cycle (`BUF` = 40,
  gone since 2026-10-22). §8's rows are the bit-plane head's (the sweep of 2026-10-23/26).

### 2.2 Row unit

- **FC**: one GEMM $(K, N)$, batch $M = 1$.
- **Attention**: one head of textbook attention, $O_8 = \mathrm{softmax}(QK^\top 2^{-5})\,V$ (`architecture.md`
  §1–§2). A row contains:
  - the Q / K / V projections: three GEMMs ($K = d_m$, $N = d$), times $P_{proj}$ copies;
  - the attention core: the QK DIMM, the online softmax, the PV DIMM and the softmax accumulator;
  - the tiling controller.

  There is no output projection, residual add, LayerNorm or FFN. $V > 1$ shows up inside an attention row, in the
  projections.

## 3 Workloads

### 3.1 FC (snapshot from the 2026-10-10 run; re-synthesized with the bit-plane RTL, user 2026-10-23)

| shape $(K, N)$ | provenance |
|---|---|
| (512, 128) | Round-1 `fc_512_128`, the BERT-Tiny FFN ($d_{ff}$ 512 × $d_m$ 128) |
| (2048, 256) | Round-1 `fc_2048_256`, a large FFN-scale projection |
| (256, 512) | Round-1 `fc_256_512`, dense output-projection scale |
| (512, 512) | Round-1 `fc_512_512`, a large dense projection |

- Results reused (user, 2026-10-13):
  - 48 VTR rows (seeds {11, 13, 17}, all ok) and 48 priced rows (used extent). Since 2026-10-22 the priced FC rows
    are the 36 on the 9 configs (§2.1; 32 on the eight of 2026-10-22);
  - files: v2's `vtr_results.csv`, `dse_v2.csv`, `ranking_fc.json`, kept as locked copies in `sim/legacy/tests/ref/`
    (the regression reference of `testFcRows.py`); the FC results of this experiment are
    `dse/results/stage1/new/fc_vtr_results_new.csv` (the 36 builds of the sweep of 2026-10-23/26) and
    `dse/results/stage1/new/fc_priced_results_new.csv` (the v3 model's rows on them, `dse/stage1/fc_rows.py`). The 48 FC rows of
    v2's VTR table, the results until then, are `dse/results/stage1/old/fc_{vtr,priced}_results_old.csv` (the results layout of
    2026-11-02: `new/` live, `old/` frozen; `dse/stage1/README.md`).
- The snapshot stayed valid while the FC shapes, `gemm_top`, the prices and the area formula were unchanged. The
  bit-plane pass changes `gemm_top` (`rtl/spec/gemm.md`), so the 36 FC builds of the 9 configs are synthesized again with
  the new RTL and the row-parallel arch XMLs (user, 2026-10-23), next to the 54 attention builds (done: the sweep of
  2026-10-23/26, §6). v2's rows stay the
  regression reference of the model's energy and area (`testFcRows.py`).
- Optional open item: these are the Round-1 FC shapes, not the FFNs of the six attention models.

### 3.2 Attention: six shapes (user, 2026-10-13)

The rules, the reason for each shape, primary and backup sources, rejected candidates and references are in
Appendix A.

| # | model | application | heads | $n$ | $d_m$ | $d$ | $n$ from |
|---|---|---|---|---|---|---|---|
| 1 | ViT-B/16 | image | 12 | 256 | 768 | 64 | ViTA [1]: 256 patches |
| 2 | DeiT-T | image | 3 | 256 | 192 | 64 | HG-PIPE [2], ViTA [1]: 196 patches + class token = 197 → 256 |
| 3 | BERT-base | text | 12 | 128 | 768 | 64 | FQ-BERT [5], multi-FPGA [6]: 128 |
| 4 | BERT-Tiny | text | 2 | 128 | 128 | 64 | the GLUE length of [5, 6] (by analogy) |
| 5 | JetFormer-150P | jet tagging | 2 | 32 | 64 | 32 | JetFormer [14], FPGA build [15]: 30 particles + class token = 31 → 32 |
| 6 | JetFormer-JetClass | jet tagging | 8 | 128 | 128 | 16 | JetFormer [14] code: 128 particles + class token = 129 → 128 (GPU only, flagged) |

A row computes one head; the "heads" column only describes the model.

Derived sizes per shape, from $n$, $d$, $d_m$ and the config:
- $S = \min(n, I)$, $R_b = n/S$, $B = n/B_{kv}$;
- $V = \lceil d_m/R \rceil$; $H = \lceil d/C \rceil = 1$ on every row.

| shape | $R_b$ at $I$ = 64 / 128 / 256 | $B$ | $V$ at $R$ = 128 / 256 / 512 / 1024 |
|---|---|---|---|
| ViT-B/16 | 4 / 2 / 1 | 16 | 6 / 3 / 2 / 1 |
| DeiT-T | 4 / 2 / 1 | 16 | 2 / 1 / 1 / 1 |
| BERT-base | 2 / 1 / 1 | 8 | 6 / 3 / 2 / 1 |
| BERT-Tiny | 2 / 1 / 1 | 8 | 1 |
| JetFormer-150P | 1 ($S$ = 32 on every config) | 2 | 1 |
| JetFormer-JetClass | 2 / 1 / 1 | 8 | 1 |

This gives 72 attention points, 21 of them with $V > 1$: ViT-B/16 and BERT-base 9 each, DeiT-T 3. The domain checks
all hold: $d \ge B_{kv} = 16$, $8 \le S \le I$, and $B_{kv} \le \min(n, I)$.

## 4 Mapping

**Definition.** A mapping is the set of values of the head top's parameters that are neither shape
(`NSEQ, DM, D`) nor config (`R, C, BUF, P`). The top `att_head` (`architecture.md` §4.7) has the parameters
`NSEQ, DM, D, BKV, R, C, BUF, P, N_EXP, N_E, N_EP, N_OC, P_PROJ, X_S`. Whatever the modules derive is not a choice.

**Decision (user, 2026-10-15): one fixed mapping for every attention shape, no search.** Each parameter is set by a
rate rule: a stage keeps up with its producer and its consumer, with as few resources as that needs. There is no
candidate sweep, no pick rule and no calibration VTR. The functional verification already done covers these builds:
the model is pinned to the RTL by the gates, and every build is inside every module's domain.

### 4.1 FC

There is no free parameter:
- $V = \lceil K/R \rceil$ row tiles and $H = \lceil N/C \rceil$ column tiles;
- one copy;
- used pass extent (P29).

So the FC mapping space has exactly one point, and that point is the snapshot.

### 4.2 Attention: the fixed mapping

| parameter | value | rule | the alternatives (head model, 72 rows, 2026-10-15) |
|---|---|---|---|
| $P_{proj}$ | 1 | The configuration the head's VTR smoke synthesized (user, 2026-10-15: no further VTR runs before the DSE). | 2 or 4 copies shorten the front phase (at $N_E = d$, 1 copy cost +41–48 % cycles against 4), but they were never synthesized |
| $N_E$ (QK farm) | $d$ (2026-10-23; $2d$ before) | One QK group per wave. The QK DIMM holds 0.2–14.5 % of the head's critical path (median 0.9 %), so $d$ fewer crossbars and half the QK slices cost +0.7–7.1 % cycles (median +2.0 %; the model on the 48 builds) and remove about a third of the QK DIMM's logic (user, 2026-10-23, with the DIMM revision of `rtl/spec/dimm.md` §10 item 11). | $2d$: the configuration the 2026-10-15/16 VTR runs synthesized |
| $N_{EP}$ (PV farm) | $2d$ | With $d$ the accumulator would need $N_{OC} \le N_{EP}/16$, below the floor rule, and the PV $\log P$ staging overruns at $I = 64$. | — |
| $N_{EXP}$ | 2 | The smallest power of two whose EXP stage keeps up with the score stream. | 4: −6 % cycles (median), but outside the RTL on 20 of the 72 rows (the PV $\log P$ write rate) |
| $N_{OC}$ | the floor rule, 2–8 | The smallest group that keeps up with the score stream (`architecture.md` §5.2). | — |
| $B_{kv}$ | 16 | The only value legal on every row. | 8 or 32: 0 to +8 % cycles |
| $X_S$ | 16 | User 2026-10-14; it bounds fan-out. | 8 or 32: cycles change by at most 1.5 %; the effect is on Fmax and CLB only |
| $B_q$ | $S$ | One query block per run. | — |

Crossbars per row ($H = 1$):

$$
N_{xbar} = \underbrace{3V + 3}_{\text{projections}} + \underbrace{2d + 2d + (2 + 2) + 2 N_{OC}}_{\text{QK, PV, softmax, accumulator}}
$$

For example BERT-Tiny at 128×128 ($V = 1$, $d = 64$, $N_{OC} = 6$): 6 + 128 + 128 + 4 + 12 = 278, the count VTR
placed. `rtl/tools/check_head_params.py` evaluates `att_head.v` for all 54 builds (48 on 2026-10-22/23, 72 until 2026-10-22): every instance's parameters and the
crossbar count equal the simulator's (2026-10-15, ALL PASS, with a negative control).

**How sensitive the metrics are to these knobs**, one at a time over the 72 builds of the 12 configs (2026-10-19; not yet re-run on the 8 configs and the row-parallel tiles), with the closed forms behind it:
`dse/stage1/docs/mapping_sensitivity.md` (`dse/stage1/mapping_sensitivity.py`). In short: energy and crossbar area are
mapping-invariant ($B_{kv}$ apart, $\pm 5\,\%$), the fixed mapping sits at the stream floor, and $P_{proj}$ is the
one knob with a large effect on the cycles (−35 % median at 4 copies), larger on the large arrays.

**Outside the mapping (not built):** $S < I$ (each run would re-stream K and V); a row split $V' > V$ or Q / K / V
column packing; more than one head per row or an output projection; runtime $n$ (build-time $n$, 2026-10-14).

### 4.3 The rows

54 builds: the six shapes × the 9 configs (48 on the 8 configs of 2026-10-22, 72 on the 12 configs until then), each one `att_head` build with
the mapping above. Every one is inside every module's domain (head model, 2026-10-15; rechecked 2026-10-22 on the 8
configs and 64×64).

### 4.4 Latency model (for reading the results)

**Query tiles and the three phases (user, 2026-11-02: "the total latency is fill + num of query tiles * cycles per
query tile + drain").** A head computes its $n$ queries $S = \min(n, I)$ at a time; each group is a **query tile**
(the RTL's run, §3: $R_b = n/S$ of them, so doubling $I$ halves them until $S = n$; a smaller $S$ would fill fewer of
the $I$ lanes, `mapping_tiling.md`). A query tile sweeps all $n$ keys in $B = n/B_{kv}$ **key blocks** of
$B_{kv} = 16$ keys: per key block $QK^T$ makes the $S \times B_{kv}$ scores, the online softmax turns them into
probabilities, PV multiplies them by the block's $B_{kv}$ rows of $V$, and the output rescale adds the result into the
tile's output. The four stages work on consecutive key blocks at once, so their cycles overlap and do not add up;
three phases follow one another and do:

$$
T = \text{fill} + R_b\, T_{tile} + \text{drain}
$$

- fill: from the head's start to the first $QK^T$ job: the first query tile's $S$ tokens are projected first, one per
  projection pass.
- $R_b\, T_{tile}$: from the first $QK^T$ job's start to the last one's end, the query tiles one after another; the
  cycles per query tile $T_{tile}$ are that span over $R_b$ ($B$ key blocks each, one per block period).
- drain: from the last $QK^T$ job's end to `done`: the last key block's softmax, PV and rescale, then the output.

$T_{tile}$ follows the throughput per crossbar, $W$ = the values one crossbar converts per cycle with its passes back
to back, $I \div$ the cycles per pass (an attention pass converts $I$ values; the workload page's throughput analysis,
user 2026-11-02): $W = I/10$ in the bit-plane design, $W = I / (\lceil I/5 \rceil + 8) < 5$ with the 40-bit port. A
tile of twice the queries keeps its cycles where $W$ doubles and takes longer where it does not. ViT-B/16
($n = 256$) at $I$ = 64 / 128 / 256 has 4 / 2 / 1 query tiles of 64 / 128 / 256 queries, 16 key blocks each (cycles;
$T_{tile}$ rounded to the cycle):

| ViT-B/16 | query tiles | fill | cycles per query tile | drain | $T$ |
|---|---|---|---|---|---|
| bit-plane, 128×64 | 4 | 689 | 2,883 | 335 | 12,554 |
| bit-plane, 256×128 | 2 | 1,321 | 2,902 | 643 | 7,768 |
| bit-plane, 512×256 | 1 | 2,600 | 2,890 | 509 | 5,999 |
| 40-bit port, 128×64 | 4 | 2,230 | 5,307 | 938 | 24,395 |
| 40-bit port, 256×128 | 2 | 7,733 | 8,054 | 1,708 | 25,549 |
| 40-bit port, 512×256 | 1 | 28,468 | 13,674 | 3,110 | 45,252 |

`dse/stage1/attn_phases.py` measures the phases from the simulator's step log (its $QK^T$ jobs) on every build of both DSEs,
each at its priced row's mapping: the bit-plane design on this tree's simulator, the 40-bit port's on the simulator at
`958ce53` (the old critical paths' commit, `dse/stage1/data.py`); $T$ equals the priced row's on all 54 + 72 builds [model,
2026-11-02]. The workload page shows them for its largest and smallest head (`dse/stage1/workload_page.py`). Names before
2026-11-02: the fill was the "front" and the query tiles the "core"; the pre-bit-plane formula below called its drain
"fill".

**The bit-plane pass (2026-10-22; pinned to the bit-plane RTL by GATE 2 on 2026-10-23; §8's cycles).** Every crossbar pass takes 10
cycles back to back on every array, and every stream moves a window in 8 cycles. Measured on the model's 48 builds
[model, 2026-10-22]:
- fill: the X stream, one token per pass period per copy: the first query tile's $S$ tokens take $10 S / P_{proj}$
  cycles, all $n$ tokens $10 n / P_{proj}$ ($n = 128$: 1,279);
- the query tiles: $R_b B$ key blocks. A block needs at least the score stream, $8 S B_{kv} / I$ cycles (one plane per cycle into
  the online softmax; 128 at $S = I$). On most builds the E5 credit loop sets the block period instead: the PV DIMM
  holds two $\log P$ blocks, so a block's tile waits for the PV job of the block two before (171–175 cycles per
  block at $S = I$, $d = 64$). A third slot would cut 0–16.2 % of the cycles (median 8.4 %; `LEDGER.md` Needs you 26);
- the array's rows no longer change the time, except through the GEMM tree's depth (one cycle per level): $T$
  depends on $I = C$. Example: ViT-B/16 takes 12,481 / 7,347 / 5,708 cycles at $C$ = 64 / 128 / 256, whatever $R$
  ($N_E = 2d$; at $N_E = d$, §8's rows: 12,545–12,562 / 7,767–7,769 / 5,999–6,000).

**Until 2026-10-22 (the pre-bit-plane pass).** This first-order model explained the cycles (checked on the 72 rows,
2026-10-15):

$$
T \approx \underbrace{\frac{S\, T_p}{P_{proj}}}_{\text{fill}} + \underbrace{R_b B \cdot \max\!\Big(\Big\lceil \frac{S B_{kv}}{5} \Big\rceil,\ T_{QK},\ T_{PV},\ T_{EXP},\ T_{ACC}\Big)}_{\text{query tiles}} + \text{drain}, \qquad T_p = \max\!\Big(\Big\lceil \frac{\min(d_m, R)}{5} \Big\rceil + 8,\ \Big\lceil \frac{8C}{40} \Big\rceil + 1\Big)
$$

- fill: the first query tile's $Q$ through the projections; exact to within 80–140 cycles. $T_p$ is a projection copy's
  row period: the X load of $\min(d_m, R)$ rows, or the GEMM's drain of all $C$ columns (2026-10-18), whichever is
  longer; the drain wins where $d_m$ is small and $C$ large (JetFormer-150P at $C \ge 128$, every shape at
  $C = 256$ with $d_m \le 128$).
- the query tiles: $R_b B$ key blocks, each at least the score stream $\lceil S B_{kv}/5 \rceil$ (one pre-bit-plane port into the online
  softmax). The mapping above keeps every stage at that floor on most rows: the measured block period is 1.02× the
  estimate (median). Summed, the core's floor is about $n^2/5$ cycles, whatever the crossbar size.
- With $P_{proj} = 4$ the fill was 3–45 % of the cycles (median 15 %) and the query tiles 30–92 % (median 67 %); at
  the fixed $P_{proj} = 1$ the fill is about 4 times longer.

## 5 Metrics

| quantity | definition |
|---|---|
| cycles $T$ | The v3 model: the composition of the module models (`architecture.md` §6). Each module is pinned to its RTL at its gate, and the head's events equal the RTL on 64×64 (gate H, `architecture.md` §7). Compute cycles, cold, weights preloaded (user, 2026-10-15): $T = t_{done} - t_{start}$, the head's `done` in the model and in the RTL. `done` comes two cycles after the last run's last $O_8$ plane leaves the accumulator on E9 ($t_{o8} + 2$). There is no O read-out: the head outputs the final $O_8$ values as they are computed (`o_v`, `o_d`: one plane window of $N_{OC} I$ values per wave) and the O projection reads them (user, 2026-10-15: the old read-out was set by the pre-bit-plane port, not by the crossbars or the mapping; `acc_spec.md` §10 item 7). **Since 2026-10-22** the models follow the bit-plane pass (`rtl/spec/xbar.md`), pinned to the bit-plane RTL by GATE 2 on 2026-10-23; §8's cycles are these. |
| energy $E$ | Frozen per-operation prices (`cost.py` + `Platform("nl_dpe", rows=R, cols=C)`), counted per module: crossbar passes, CLB adds and compares, memory bytes. **The pass price (user, 2026-10-17):** the whole array fires on every pass, so the $R \times C$ cells, the ACAM on every column, the output buffer and the output drain are charged in full; only the rows in use are read, so the input-buffer bytes and the input port words follow `ROWS_USED` (P29). Until that date every pass was priced as the full array on both sides, which overcharged the input side of every conversion pass on $R > C$ arrays and of every GEMM pass with $K < R$ (attention energy fell by 6 % at 128×64 and 41 % at 1024×64; `sim/legacy/platform/prices.py`). The DIMM counts one pairing add per product and one compare per narrowed output; FIFO words count as memory bytes, written once and read once (v2's ledger, 2026-10-15). CLB selects are not priced. Weight programming is excluded (setup). **The port traffic (user, 2026-10-23):** the crossbar's port is $R$ bits in and $C$ bits out per cycle, so a pass moves $P$ planes of the rows in use in and $P$ planes of every column out, priced per bit (`rtl/spec/xbar.md` §6); until then 40-bit port words. |
| area $A$ | $(clb + \sum_{wc} W H + 2\, mem) \times 66{,}117$ MWTA. The counts come from VPR (the largest over the seeds); each used cell is priced at the routing-aware CLB tile (2239 µm²). $W H$ is the crossbar tile of §5.1. The simulator predicts the crossbar count, which must equal VPR's (it does on all 90 builds of §8), and the memory blocks, an estimate: VPR's count is the reference (user, 2026-10-26). |
| Fmax | VTR, the mean over seeds {11, 13, 17}. Route channel width 300. SDC = `clock.sdc` (I/O-excluding). One exception: FC-2048x256@512×64, seeds 11, 31 and 47 (§9.6 item 7). |
| latency | $D[\mathrm{ns}] = T \cdot 1000 / F_{max}[\mathrm{MHz}]$ |
| EDAP | $E[\mathrm{pJ}] \cdot D[\mathrm{ns}] \cdot A[\mathrm{mm}^2]$ per row |
| notation | One for every metric (user, 2026-10-17): per workload, $s_X(c) = X(c) / \max_{c'} X(c')$, so the worst config scores 1 and lower is better; $G_X$ = the geometric mean of $s_X$ over the family's workloads, for $X \in \{A, D, E, ADP = A \cdot D, EDAP = E \cdot D \cdot A\}$. Every config of a workload is divided by the same number, so the ranks and the Pareto fronts do not depend on the normalizer; the cross-family distance $d$ does. Until 2026-10-17 the EDAP view used best ÷ EDAP (higher is better) and measured $d$ from $(1 - G_{FC}, 1 - G_{ATT})$. |
| ranking | **Latency vs area (user, 2026-10-16), replacing the EDAP ranking:** per family, each config's point $(G_A, G_D)$ and the Pareto front (no other config lower on both). Across the families (user, the same day): the point $(G_{ADP}^{FC}, G_{ADP}^{ATT})$, the Pareto front of that plane and circles of equal distance $d = \sqrt{(G_{ADP}^{FC})^2 + (G_{ADP}^{ATT})^2}$ from the origin (`dse/stage1/rank.py`, `adp/latency_area.json`). **The cross-family score** (user, 2026-10-28): $g = \sqrt{G_{ADP}^{FC}\, G_{ADP}^{ATT}}$, the geometric mean of a config's two scores, each family weighted ½; ranked ascending (`dse/stage1/results_page.py` `geo_rows`). Unlike $d$, its order does not depend on the normalizer, and its first config is always on the front. $d$ divides each family by its worst config; FC's worst is 13× its best and attention's 3×, so $d$ weighs a loss in attention about 4.4× a loss in FC. With FC weighted $w$ ($G_{ADP}^{FC\,w}\, G_{ADP}^{ATT\,(1-w)}$), the first pick flips between 512×128 and 512×64 at $w$ = 40.2 % (`flip_weight`); one geometric mean over the 10 workloads ($w$ = 4/10) ties them. **Unnormalized, on the workload page** (user, 2026-11-02: "sqrt(ADP of FC, and ADP of attention) then rank not the normalized score"): per family $ADP$ = the geometric mean of $A \cdot D$ over its workloads, in mm²·µs, and the configs ranked by $\sqrt{ADP^{FC}\, ADP^{ATT}}$, ascending (`dse/stage1/workload_page.py`); the order is $g$'s, as the two differ by one constant (the geometric means of each family's worst values). The EDAP view stays beside it (`edap/ranking_*.json`): rank by $G_{EDAP}$; across the families the point $(G_{EDAP}^{FC}, G_{EDAP}^{ATT})$ and its $d$. |
| reported beside | $G_E$ (beside the fronts, not part of them); the crossbars; the share of the cycles spent streaming the projections (§9). |
| breakdowns | **(user, 2026-10-27.)** Per family and config, a stacked bar whose height is the config's value relative to the lowest config's, the ratio of their $G$ values ($G_A$ for area, $G_E$ for energy, $G_D$ for latency; the lowest bar is 1), split by part: area into crossbar tiles, CLBs and memory blocks; energy into the DPE passes, the CLB adds and compares, the passes' port traffic and the memory bytes; latency into the critical path's four stages, GEMM (the Q/K/V projections, with the head's start), $QK^T$ (the QK DIMM), softmax (the online softmax and its o-carry accumulator) and PV (the PV DIMM). A part's share is the geometric mean of its per-workload shares, scaled so the parts sum to 100 %, for both families alike. A part that is 0 on a workload has a geometric mean of 0; the split then records on how many workloads it is absent and its geometric mean where present (FC's CLB adds where $V = 1$; the PV stage, which the critical path never waits on for some heads). Until 2026-10-27 the bars were 100 % each, FC's parts were the share of the total summed over its shapes, and the critical path was shown by kind of wait and by module. Below each family's figure a table gives each config's resource counts, the geometric mean over the family's workloads of VPR's CLBs, crossbars (DPEs) and memory blocks (BRAMs) (user, 2026-10-27; a count that is 0 on some workload has a geometric mean of 0, as above). **The workload page (user, 2026-11-02)** splits an attention head's latency into §4.4's three phases instead, fill, query tiles × cycles per query tile and drain, in cycles: the stages run at once, so their cycles do not add up, and the phases follow one another. |

### 5.1 The crossbar tile (user, 2026-10-22; the buffers and the DAC, 2026-10-27)

Each crossbar gets one data pin per row in and one per column out, so it can load $R$ bits and drain $C$ bits per
cycle. It also keeps today's 7 control inputs and 5 status outputs. Its tile is sized for those pins and for its area.
Every cell is charged at the routing-aware CLB tile, 2239 µm², which includes the cell's switch box and connection
boxes, so the block's logic fills whole cells:

$$
H = \Big\lceil \frac{\max(R + 7,\ C + 5)}{60} \Big\rceil, \qquad
W = \Big\lceil \frac{A_{logic} + A_{xbar}}{2239\,H} \Big\rceil, \qquad
A_{tile} = W H \times 66{,}117\ \text{MWTA}
$$

- **60 pins per tile row:** the CLB's 60 inputs per tile. In the staged XMLs, VPR spreads the pins evenly over the
  tile's sides (`pinlocations pattern="spread"`), with the CLB's Fc (in 0.15, out 0.10, clock 0) and switch blocks at
  every location.
- **$A_{logic}$** (user, 2026-10-27): the cells and the ACAM with its XOR, at the per-unit areas of
  `nl_dpe/area_power.py` (on `main`), plus two buffers:
  - the input buffer holds one plane, $R$ bits;
  - the output buffer holds the $C$ outputs of $P = 8$ bits.

  A buffer bit costs 0.1729 µm²: `area_power.py`'s 0.0003542 mm² per 256 entries, with an entry of 8 bits (the
  NL-DPE paper). There is no DAC: it is under 1 % of the area and power (user). Until 2026-10-27, $A_{logic}$ was
  `area_power.py`'s formula: two buffers of $\max(R, C)$ entries, and the DACs ($4C$).
- **$A_{xbar}$:** the local input crossbar for $R + 7$ inputs, from COFFE's row-parallel sweep
  (`coffe_flow_22nm/sweep_summary_full.csv` on `main`, column `total_um2`; COFFE `ecde3ef`, `-a 1 -d 2 -hi 100`, TensorSlices
  22 nm constants). It is 221.17 / 679.79 / 2,080.09 / 7,269.62 µm² at $R$ = 64 / 128 / 256 / 512, and depends on $R$
  only.
- **Known approximation:** COFFE's constants assume channel width 320; VTR routes at 300.
- **Constants:** `sim/legacy/platform/nl_dpe_tile.json`; code: `sim/legacy/platform/area.py` `footprint`.

| array | logic + crossbar (µm²) | $H$ | $W$ | cells | used | legacy cells |
|---|---|---|---|---|---|---|
| 64×64 | 11,424 | 2 | 3 | 6 | 85 % | — |
| 128×64 | 12,615 | 3 | 2 | 6 | 94 % | 5 |
| 128×128 | 24,528 | 3 | 4 | 12 | 91 % | 11 |
| 256×64 | 15,479 | 5 | 2 | 10 | 69 % | 6 |
| 256×128 | 28,833 | 5 | 3 | 15 | 86 % | 12 |
| 256×256 | 55,543 | 5 | 5 | 25 | 99.2 % | 24 |
| 512×64 | 23,596 | 9 | 2 | 18 | 59 % | 8 |
| 512×128 | 39,834 | 9 | 2 | 18 | 99 % | 15 |
| 512×256 | 72,310 | 9 | 4 | 36 | 90 % | 30 |

**The 2026-10-27 buffers change one tile.** 512×128 drops from 3 × 9 = 27 cells to 2 × 9 = 18. Its block needed
2.04 columns of its 9-cell height and now needs 1.98, so 1.2 % more block area would bring the third column back. The
other eight tiles keep their shape; their block area falls by 0.7–5.1 %. The DSE's 512×128 builds were placed and
routed on the 3 × 9 tile (§8).

**Why the tall, narrow arrays grow most.**
- The pins set the height.
- The area then needs just over a whole number of columns: 1.17 at 512×64 and 1.38 at 256×64.
- So the last column is mostly empty.
- At $R = 512$ the local crossbar adds 45 % to the 512×64 logic, because it grows about as $R^2$.

At 512×64, the 18-cell tile holds 10.5 cells of block: 7.3 cells of logic and 3.2 of local crossbar.

**Legacy rule** (until 2026-10-22: the tiles of v2's arch XMLs).
- The tile was the logic alone, rounded to the nearest cell, with no local crossbar. Some tiles were therefore smaller
  than their logic: 128×64 had 5 cells, 11,195 µm², for 12,198 µm² of logic.
- The regression tests against v2 keep this rule (`area.footprint(..., rule="legacy")`).

## 6 Procedure

The module work and its gates are in `architecture.md` §7–§8. The experiment's own steps:

1. **FC:** the v3 model reproduces the 48 snapshot rows' energy and area; its cycles follow the bit-plane closed form
   (2026-10-22). The 36 FC builds were synthesized again with the bit-plane `gemm_top` in the sweep of 2026-10-23/26.
2. **Attention, model ↔ RTL:**
   - the module gates and the head gate of `architecture.md` §7, on 64×64 with small corpora (a full iverilog launch
     needs your approval);
   - one $R \ne C$ case for the softmax extent (your approval);
   - values = `attention_ref.head_stages`, stage `O8`.
3. **The 72 builds (§4.3):**
   - the model's compute cycles, energy, crossbar count and memory-block prediction for each build (done 2026-10-15:
     `dse/stage1/attn_rows.py`, then `att_rows.py`);
   - VTR, on your go: the launch plan below;
   - pricing: area, latency and EDAP per build from the VTR counts (`dse/stage1/attn_rows.py --vtr`; the FC rows the same way
     with `dse/stage1/fc_rows.py --vtr`).
4. **Figures**, per family (FC: the 48 snapshot rows; attention: the 72 builds), as v2's `rank_dse.py`, `plot_dse.py`
   and `plot_pareto_family.py` (matplotlib):
   - **geomean ranking** (§5 notation, since 2026-10-17): rank by $G_{EDAP}$, lower is better. One figure with four
     panels: the R × C map of $G_{EDAP}$; the per-workload EDAP scores in rank order with $G_{EDAP}$; $G_{EDAP}$ per
     config; $G_E$, $G_D$ and $G_A$. The raw data only (you, 2026-10-16): each build's Fmax is the mean of its three
     seeds; no seed resampling;
   - **Pareto front:** x = $G_D$, y = $G_E \cdot G_A$, with iso-EDAP lines (slope −1 in log-log, so their order is
     the ranking), the 2-cost front and the 3-cost (E, D, A) front.
   - **Done 2026-10-16** (your go). First as the EDAP ranking above: `dse/stage1/rank.py` (ported from v2's `rank_dse.py`;
     the FC ranking reproduces v2's to $4 \times 10^{-16}$), `ranking_{fc,attention,cross}.json`,
     `figures/dse_{fc,attention,pareto,cross}.{png,pdf}` (attention #1 128×64, FC #1 512×128; $G_{EDAP}$ = 0.150 and
     0.152 in the §5 notation, $G$ = 1.000 and 0.829 in the old best ÷ EDAP one). Then, after your decisions the same day, as latency vs area (§5 ranking row): `latency_area.json`,
     `figures/dse_la.{png,pdf}` (three panels), `dse_la_{fc,attention}.png`, `dse_adp_cross.png`, and the results page
     (`dse/stage1/results_page.py`). The final results are in §8; why the two families differ, in §9 (`dse/stage1/breakdown.py`,
     `breakdown.json`). The 16 builds of the $d = 64$ shapes at $C = 64$ are priced from VPR's memory count (5–8
     blocks above the prediction; you).

**Launch plan (VTR of the 72 builds; nothing runs before your go):**

| item | plan |
|---|---|
| what | the 72 builds, the final RTL (fixed DIMM, no O reader), the fixed mapping from `head_params`; the smokes' VTR set-up (VTR twins + the smoke's parameter wrapper, the config's arch XML, channel width 300, `clock.sdc`); seeds {11, 13, 17} |
| driver | `dse/vtr/vtr_dse.py` (in `vtr/` until 2026-10-17; `--self-test`: fake tools, ALL PASS; 6 of 6 injected bugs caught) |
| per build | circuit (its sha256 names the run folder) → elaboration check (Yosys: the top, crossbars = the simulator's, memory list = the simulator's, legal memory shapes; a failure stops the build; Yosys's result is cached, the check is recomputed on every run) → one synthesis (Parmys + ABC, `-end abc`) → VPR per seed on that netlist (byte-identical to the full flow's VPR input, checked on the accumulator and head smokes) → checks per seed (flow OK, Fmax > 0, crossbars and memory blocks = the simulator's) |
| result | per build: Fmax = the mean of the passing seeds, each seed's Fmax kept in the CSV; CLB, memory, crossbars, I/O = the largest; notes |
| workers | 36, memory-guarded. The head smoke peaked at 0.68 GB (Yosys elaboration), 3.0 GB (Parmys, 2 min), 1.0 GB (ABC, 3.6 h) and 8.1 GB (VPR, 22 min); 125 GB in the machine. Each tool process reserves its expected peak: elaboration 2, Parmys 6, ABC 1.5, VPR 12 GiB (about 1.5× the smoke; v2's VPR peaks grew with the grid, 2.4–8.2 GiB), raised during the run to 1.25× the largest peak measured. A process starts when the reserves of the running ones plus its own fit in the memory available at the start less 16 GiB, and the machine has its reserve + 16 GiB free. Syntheses start at least 60 s apart and never while a VPR waits; at most 12 VPRs at once; per-process cap 48 GiB (v2's, via `prlimit`); no timeout |
| order | the 72 elaboration checks first; then the syntheses, largest first (the simulator's memory bits); a waiting VPR seed before a waiting synthesis |
| time | about 350 CPU-hours [estimate]. ABC grows about with the square of the netlist size (43 runs of v2 and v3; the driver test's 53 MB netlist: 52 min; the head smoke's 99 MB: 3.6 h), so the $I = 256$ builds may take 11–16 h each if their netlists are about 1.6× the smoke's, as in v2; 216 VPR runs of 7–25 min. Wall about 12–17 h, set by the largest build's ABC [estimate] |
| storage | run folders `work/vtr/dse/<build>_<hash>/` (circuit, elaboration, `synth/`, `s11/`, `s13/`, `s17/`); results `dse/results/stage1/new/attn_vtr_results_new.csv` (`dse/results/attn_vtr_results.csv` until 2026-11-02, `vtr_att_72.csv` until 2026-10-17); log `work/dse/vtr_dse.log` (one timestamped line per event). About 2–6 GB per build, 0.3–0.5 TB in all [estimate], 1.2 TB free; checked at start |
| resume | the same command skips every finished step of the same circuit |
| driver test | the elaboration check of all 72 builds (Yosys only, about 5 min at 36); one small build (JetFormer-150P, 128×128) end to end with its 3 seeds; the same command again (every step skipped, the CSV row and folders in place). Elaboration result (2026-10-15): crossbars equal on all 72; the memory lists found two simulator bugs (the DIMM's two bank kinds of one shape counted once, and depths not rounded to the RTL's address fields; fixed, 18 predictions at $I = 256$ rose by 14–56 blocks) and one RTL issue: with $V > 1$ (21 builds) `gemm_top`'s reduction `tree` array is inferred as a many-port memory (24 × 32 bits with 5 read / 12 write ports at $V = 2$, up to 128 × 32 with 149 / 128 at $V = 6$), which the simulator does not have. Fixed the same day (you): the tree is one wide register in both twins; the 64×64 head check with $V = 3$ passed (every event) and the elaboration check passes on all 72 builds |
| then | pricing (step 3), figures (step 4) |

**The run (2026-10-23 21:26 to 2026-10-26 01:55, 52 h 28 min; your launch):** the 90 builds of the 9 configs (54
attention, 36 FC) with this driver, seeds 11, 13 and 17. The table above is the plan of the 2026-10-15/16 run of 72
builds, kept for its set-up.
- **Two Parmys failures.** JetFormer-150P at 256×256 and 512×256 held a depth-1 memory (the accumulator's so plane at
  $W = 1$). The RTL fix makes it a register; the two builds were re-run (restore point `5a4d4a8`).
- **Three killed VPR seeds.** Seeds of 256×256 and 512×256 heads (17.6–18.7 GiB and 3–8 h each) were killed by the
  server's RAM watchdog. `dse/vtr/dse_resume.py` redid them from their netlists, VPR only.
- **One build mostly unroutable.** FC-2048x256@512×64 failed to route at channel width 300 on 4 of 5 seeds; 15 more
  seeds ran in parallel (§9.6 item 7).
- **Pricing.** `dse/stage1/run_all.sh` priced every build on 2026-10-26: the priced rows, the energy check, the rankings,
  the breakdown, the config tables, the figures and the pages.

## 7 Open (for your review)

1. (resolved 2026-10-15: $N_{EP} = 2d$ in the fixed mapping, §4.2.)
2. (dropped 2026-10-15: the calibration VTR; there is no pick rule.)
3. (resolved 2026-10-15: VTR on the 72 builds.)
4. **FC shapes** (optional, carried): Round-1 shapes vs the six models' FFNs.
5. (done 2026-10-15: the $R \ne C$ softmax case, 1/1.)
6. **The simulator for sensitivity studies** (your idea, 2026-10-16): the assumptions of §9.6 are fixed in the code
   today, and CLB count and Fmax exist only from VTR. Proposal in LEDGER Needs you 19.

## 8 Results (2026-10-26: the bit-plane RTL, 9 configs; re-priced 2026-10-27)

The rows are the bit-plane head and the bit-plane GEMM as the DSE sweep of 2026-10-23 to 26 synthesized them (§6):
54 attention builds (6 shapes × 9 configs) and 36 FC builds (4 GEMMs × 9 configs) on the row-parallel arch XMLs,
priced on 2026-10-26 by `dse/stage1/run_all.sh` and re-priced on 2026-10-27 for the tile logic of §5.1.
- **512×128 since 2026-10-27:** its tile is 2 × 9 cells (was 3 × 9), but its 10 builds were placed and routed on the
  3 × 9 tile. Its CLB, memory and crossbar counts and its Fmax come from those runs, with no re-run (user,
  2026-10-27: "I dont think the VTR results of 512x128 will change much"). Only its tile area is re-priced: −20.0 to
  −26.5 % on its FC builds and −4.7 to −4.9 % on its attention builds. The other eight configs' rows are unchanged.
- **Cycles:** the bit-plane models (§4.4), pinned to the RTL by GATE 2 (2026-10-23).
- **Energy:** the frozen prices, the crossbar port priced per bit (§5).
- **Area:** VPR's CLB, crossbar-tile and memory-block counts (the largest over the seeds), the tiles of §5.1. VPR
  placed exactly the model's crossbar count on all 90 builds.
- **Fmax:** the mean of seeds 11, 13 and 17 on 89 builds. FC-2048x256@512×64 routes on 6 of 20 seeds at channel
  width 300; its Fmax is the mean of seeds 11, 31 and 47 (§9.6 item 7).

Every score is the config's value ÷ the worst config's value on the workload, geometric mean over the family's
workloads (§5): lower is better, and the worst config scores 1. $G_{ADP}$ is the geometric mean of the per-workload
ADP scores, not $G_A \cdot G_D$ (the two agree only where one config is the worst in both on every workload, as
64×64 is in FC). The $G$ values are relative to the worst of these 9 configs, so they do not compare with earlier
runs' values.

### 8.1 FC

| config | $G_A$ | $G_D$ | $G_E$ | $G_{ADP}$ | front |
|---|---|---|---|---|---|
| 512×256 | 0.161 | 0.472 | 0.198 | 0.076 | yes |
| 512×128 | 0.167 | 0.494 | 0.189 | 0.082 | |
| 256×256 | 0.240 | 0.513 | 0.291 | 0.123 | |
| 512×64 | 0.242 | 0.569 | 0.231 | 0.138 | |
| 256×128 | 0.256 | 0.548 | 0.271 | 0.140 | |
| 256×64 | 0.286 | 0.668 | 0.312 | 0.191 | |
| 128×128 | 0.482 | 0.716 | 0.500 | 0.345 | |
| 128×64 | 0.487 | 0.806 | 0.541 | 0.392 | |
| 64×64 | 1.000 | 1.000 | 1.000 | 1.000 | |

- **The front is 512×256 alone:** the smallest area and the lowest latency at once.
- **Every FC build is one pass** of 19–24 cycles ($19 + \lceil \log_2 V \rceil$, §9.3), so the latency differs mostly
  through Fmax: 165.8–450.6 MHz over the 36 builds. The config means range from 226 MHz at 64×64 (60 crossbars on
  average) to 414 MHz at 512×256 (2.2).
- **Area falls as the array grows**, at every step in $R$ and in $C$.
- **Energy falls at every step in $R$ and from $C$ = 64 to 128.** At $R$ = 256 and 512, $C = 256$ costs 5–7 % more
  than $C = 128$. The lowest energy is at 512×128 ($G_E$ 0.189), then 512×256 (0.198).

### 8.2 Attention

| config | $G_A$ | $G_D$ | $G_E$ | $G_{ADP}$ | front |
|---|---|---|---|---|---|
| 128×64 | 0.271 | 0.921 | 0.761 | 0.332 | yes |
| 256×64 | 0.282 | 0.904 | 0.800 | 0.339 | yes |
| 512×64 | 0.305 | 0.882 | 0.888 | 0.358 | yes |
| 64×64 | 0.282 | 0.969 | 0.868 | 0.364 | |
| 256×128 | 0.491 | 0.739 | 0.827 | 0.484 | yes |
| 512×128 | 0.501 | 0.758 | 0.918 | 0.506 | |
| 128×128 | 0.521 | 0.774 | 0.905 | 0.538 | |
| 512×256 | 0.960 | 0.716 | 0.977 | 0.915 | yes |
| 256×256 | 1.000 | 0.751 | 0.996 | 1.000 | |

- **The front has five configs**, from the smallest area to the lowest latency: 128×64 → 256×64 → 512×64 → 256×128 →
  512×256.
- **The head gets faster as $I = C$ grows,** but its soft logic grows faster:

  | $C$ | cycles (mean over the shapes) | CLBs (config means) | Fmax, MHz (config means) |
  |---|---|---|---|
  | 64 | 6.3k | 14.6k–15.2k | 103–113 |
  | 128 | 4.3k | 26.2k–28.5k | 96–101 |
  | 256 | 3.3k | 50.9k–55.2k | 78–82 |

  So by ADP the four $C = 64$ configs lead (0.332–0.364), then $C = 128$ (0.484–0.538), then $C = 256$
  (0.915–1.000).
- **At a fixed $C$ the rows hardly change the head.**
  - The cycles agree within 17 cycles (ViT-B/16 at $C = 64$: 12,545–12,562).
  - The arrays with $R \ge 2C$ have the same CLB count within 0.5 %. The square arrays carry 4–9 % more (15.2k at
    64×64, 28.5k at 128×128, 55.2k at 256×256), because their DIMM adds in logic. From $R = 2C$ the add runs in the
    crossbar's rows (`rtl/spec/dimm.md` §10 item 11).
  - The tile grows with $R$, so the area does too. Fmax rises slightly with $R$ at $C = 64$ (108.8 MHz at 128×64,
    113.4 at 512×64), so 512×64 has the lowest latency of the $C = 64$ configs.
- **Energy:** $G_E$ runs from 0.761 at 128×64 to 0.996 at 256×256. The passes depend on $I$, their price on $R \times C$
  (§9.4).

### 8.3 Across the families

The point ($G_{ADP}$ in FC, $G_{ADP}$ in attention), ordered by the distance $d$ from the origin:

| # | config | FC $G_{ADP}$ | attention $G_{ADP}$ | $d$ | FC $G_E$ | attention $G_E$ | front |
|---|---|---|---|---|---|---|---|
| 1 | 512×64 | 0.138 | 0.358 | 0.383 | 0.231 | 0.888 | yes |
| 2 | 256×64 | 0.191 | 0.339 | 0.390 | 0.312 | 0.800 | yes |
| 3 | 256×128 | 0.140 | 0.484 | 0.504 | 0.271 | 0.827 | |
| 4 | 512×128 | 0.082 | 0.506 | 0.513 | 0.189 | 0.918 | yes |
| 5 | 128×64 | 0.392 | 0.332 | 0.514 | 0.541 | 0.761 | yes |
| 6 | 128×128 | 0.345 | 0.538 | 0.639 | 0.500 | 0.905 | |
| 7 | 512×256 | 0.076 | 0.915 | 0.919 | 0.198 | 0.977 | yes |
| 8 | 256×256 | 0.123 | 1.000 | 1.008 | 0.291 | 0.996 | |
| 9 | 64×64 | 1.000 | 0.364 | 1.064 | 1.000 | 0.868 | |

- **The front**, from the best in FC to the best in attention: 512×256 → 512×128 → 512×64 → 256×64 → 128×64.
- **512×64 and 256×64 are the closest to the origin,** 1.6 % apart in $d$: a tie.
  - 512×64 has the lower FC ADP and energy (0.138 and 0.231, against 0.191 and 0.312).
  - 256×64 has the lower attention ADP and energy (0.339 and 0.800, against 0.358 and 0.888).
- **512×128 and 128×64 tie in fourth place,** 0.001 apart in $d$. The 2026-10-27 tile moved 512×128 from 0.543
  (fifth) to 0.513; the front's five configs are unchanged.
- **The cross-family score $g = \sqrt{G_{ADP}^{FC} G_{ADP}^{ATT}}$** (§5, user 2026-10-28) ranks 512×128 first
  (0.204), then 512×64 0.222, 256×64 0.255, 256×128 0.261, 512×256 0.264, 256×256 0.351, 128×64 0.361, 128×128 0.431
  and 64×64 0.603. $d$ ranks 512×64 and 256×64 first because it weighs attention about 4.4× FC (§5). 512×128 stays
  first while FC weighs more than 40.2 %; over the 10 workloads (FC 4/10) it ties 512×64 (0.2446 and 0.2442). The page
  tables $g$ below the cross-family figure.
- **The EDAP view** (energy included) orders the cross plane 256×64 ($d$ 0.279), 512×64 (0.321), 128×64 (0.331).
  Per family it ranks 512×256 → 512×128 → 512×64 first in FC and 128×64 → 256×64 → 64×64 → 512×64 first in attention.
  Since 2026-10-27, its FC front ($G_D$ against $G_E \cdot G_A$) is 512×256 and 512×128 (was 512×256 alone), and
  512×128 ranks sixth in attention, above 128×128.

### 8.4 Against the earlier runs

- **2026-10-22** (the 2026-10-16 run's pre-bit-plane cycles at $N_E = 2d$, re-priced with the row-parallel tiles, 8
  configs):
  - FC front 512×256 → 256×256 → 256×128 → 256×64 → 128×128 → 128×64;
  - attention front 128×64 alone;
  - cross front 128×64 and 256×128.
- **2026-10-16** (12 configs, the legacy tiles):
  - FC front 512×128 → 256×128 → 256×64 → 128×64;
  - attention front 128×64 alone;
  - cross front 256×128, 256×64 and 128×64.
- **What changed:**
  - **FC collapses to one config.** The bit-plane pass makes every FC build one pass of 19–24 cycles; the pre-bit-plane
    pass took 52–147 cycles, growing with $R$ and $C$. So a large array no longer pays in latency.
  - **Attention's front widens from one config to five.** The bit-plane head gets faster with $I$. Before, the core was
    bound by the pre-bit-plane score stream, about $n^2/5$ cycles whatever the array.
  - **The cross front moves to $C = 64$** with $R$ = 512 and 256.

Files: `dse/results/stage1/adp/latency_area.json`, `edap/ranking_{fc,attention,cross}.json`, `breakdown.json`,
`critical_path.json`, `attn_config_table.md`. Figures: `adp/dse_la.pdf` (the three panels for a paper),
`adp/dse_la_{fc,attention}.png`, `adp/dse_adp_cross.png`, `adp/dse_critical_path.png`,
`edap/dse_{fc,attention,pareto,cross}.{png,pdf}`. Pages: `adp/dse_results.html`
(https://claude.ai/artifact/KiVh2rqfLT4ifXSiCMxbeR) and `edap/dse_results_edap.html`
(https://claude.ai/artifact/Bav6WbouBVykbYQ2sMhN12), both private.

## 9 Why attention and FC differ

**In short.** FC rewards large crossbars. A larger array holds more weights per tile, so a layer needs fewer tiles,
less area and less energy. With the one-pass bit-plane GEMM it also needs a shallower adder tree, and Fmax rises.

Attention's crossbar count is set by the mapping, not by the array size, and each crossbar works on an $I \times I$
window ($I = \min(R, C) = C$):
- a wider window (larger $C$) shortens the head but about doubles its soft logic;
- a taller array (larger $R$ at the same $C$) adds tile area and energy per pass but no work.

The counts below are means over each family's workloads. The area and energy shares are the splits of
`dse/stage1/breakdown.py` (§5, breakdowns: the geometric mean of each part's share over the family's shapes, scaled to
100 %; a part that is 0 on a shape has a geometric mean of 0), all in `dse/results/stage1/breakdown.json`. The page draws
each split as a bar of the config's $G$ over the lowest config's (user, 2026-10-27): FC area runs from 1 at 512×256 to
6.2× at 64×64, FC energy from 1 at 512×128 to 5.3×, attention area from 1 at 128×64 to 3.7× at 256×256, attention
energy from 1 at 128×64 to 1.31× at 256×256.

### 9.1 Architecture: what the crossbars do

- **FC** is a weight-stationary GEMV ($M = 1$). The crossbars store the weight matrix $W$ ($K \times N$) in
  $V \cdot H = \lceil K/R \rceil \lceil N/C \rceil$ tiles: 1 to 128 per build, 60 on average at 64×64 and 2.2 at
  512×256. One pass computes the layer. A registered bit-serial mod-256 tree in CLBs adds the $V$ row tiles of each
  column, plane by plane (`rtl/spec/gemm.md`).
- **Attention** multiplies activations by activations ($QK^T$, then $PV$), so neither operand can stay in a crossbar.
  - The tiled DIMM uses the crossbars as element-wise EXP / LOG converters with identity weights, one $I$-wide window
    per pass.
  - The crossbar count follows the head dimension and the fixed mapping (§4.2: $N_E = d$, $N_{EP} = 2d$, ...): 62–65
    crossbars for $d = 16$, 114 for $d = 32$, 214–251 for $d = 64$. The config means are 173–188, nearly the same at
    every array size.
  - Of a conversion crossbar's cells, $I^2 / (R C)$ are in use: 100 % at the square arrays, 50 % at 128×64, 12.5 % at
    512×64.

### 9.2 Area breakdown (VPR counts, the row-parallel tiles)

| config | tile cells | FC: crossbars (mean) | FC: tile / CLB share | attention: crossbars (mean) | attention: tile / CLB / memory share | attention CLBs (mean) |
|---|---|---|---|---|---|---|
| 64×64 | 6 | 60 | 44 / 56 % | 188 | 6.5 / 89.9 / 3.5 % | 15,201 |
| 128×64 | 6 | 30 | 45 / 55 % | 180 | 6.5 / 89.8 / 3.7 % | 14,624 |
| 128×128 | 12 | 15 | 46 / 54 % | 178 | 6.7 / 90.7 / 2.6 % | 28,525 |
| 256×64 | 10 | 15 | 65 / 35 % | 177 | 10.3 / 86.1 / 3.6 % | 14,602 |
| 256×128 | 15 | 7.5 | 54 / 46 % | 174 | 8.8 / 88.5 / 2.7 % | 26,233 |
| 256×256 | 25 | 4 | 58 / 42 % | 175 | 7.2 / 90.8 / 2.0 % | 55,216 |
| 512×64 | 18 | 8.5 | 81 / 19 % | 176 | 17.1 / 79.7 / 3.3 % | 14,611 |
| 512×128 | 18 | 4.2 | 60 / 40 % | 173 | 10.2 / 87.1 / 2.7 % | 26,300 |
| 512×256 | 36 | 2.2 | 73 / 27 % | 174 | 10.7 / 87.2 / 2.1 % | 50,889 |

- **FC area is crossbar tiles plus the adder tree** (tiles 44–81 %; until 2026-10-27, by the summed total, 42–79 %).
  - The bit-plane GEMM has no memory blocks.
  - Its tree and output registers grow with $V \cdot N$: 1,803 flip-flops at $V = 4$ for $N = 256$, 16,148 at $V = 32$.
    So CLBs are 56 % of the area at 64×64 (503 CLBs on average) and 19 % at 512×64 (40).
  - Fewer, larger tiles save both. FC area falls from 64×64 ($G_A$ 1.0) to 512×256 (0.161) at every step: unlike the
    2026-10-22 rows, $R = 512$ now costs less than $R = 256$ at every $C$.
- **Attention area is soft logic** (CLB 80–91 %).
  - The CLB count follows the datapath width $I$: about 14.6k at $C = 64$, 26–28.5k at $C = 128$ and 51–55k at
    $C = 256$ (VPR's counts).
  - The tiles add 6.5–17 %, the most at 512×64 (17 %), whose 18-cell tile has 12.5 % of its crossbar cells in use.
    Memory blocks add 2–4 %.
- **Memory blocks:** VPR packs fewer than the simulator predicts on 53 of 54 attention builds (−51 to +2 blocks, −16 to
  0 %). The area uses VPR's count; the prediction is an estimate (user, 2026-10-26).

### 9.3 Latency breakdown ($D = T / F_{max}$)

- **FC: one pass,** $T = 19 + \lceil \log_2 V \rceil$ = 19–24 cycles: the input load (1), the compute (8 planes), the
  drain (1), the tree ($\lceil \log_2 V \rceil + 1$) and the output stream (8).
  - Fmax falls as the tile count grows: 226 MHz on average at 64×64 (60 tiles), 414 at 512×256 (2.2).
  - Eight builds reach 450.6 MHz, the crossbar block's own limit: 2.14 ns pin to pin in the arch XML, plus a
    register's clock-to-Q and setup.
- **Attention:** 619–12,562 cycles per build, set by the passes:
  1. **The projection stream.** One token per pass period through the one GEMM copy ($P_{proj} = 1$; §4.4), so the
     projections end at a median 40 % of the cycles (20–54 %).
  2. **The core.** $R_b B$ key blocks, each at least the score stream ($8 S B_{kv} / I$ cycles; §4.4). It shrinks as
     $I$ grows, and the head with it: ViT-B/16 takes 12.5k, 7.8k and 6.0k cycles at $C$ = 64, 128 and 256.
  3. **Fmax.** 103–113 MHz at $C = 64$, 96–101 at $C = 128$, 78–82 at $C = 256$ (config means; 68.9–128.5 MHz per build),
     set by the 5.6k–69k-CLB soft logic.
- **The config tables and the critical path** (`dse/stage1/config_table.py`, user 2026-10-18; output
  `dse/results/stage1/attn_config_table.md` and, per build, `dse/results/stage1/critical_path.json`). Every number is the
  geometric mean over the six heads unless said otherwise.
  1. *The chain:* each config relative to a reference (default the table's best ADP): area, cycles, Fmax, latency
     $=$ cycles $/$ Fmax, ADP $=$ area $\times$ latency, energy and EDAP $=$ energy $\times$ ADP. The columns multiply
     exactly, because the geometric mean of a product is the product of the geometric means.
  2. *What is inside:* per head the crossbar, CLB and BRAM area and their total (mm², VPR counts as in §9.2), the
     energy (nJ, the priced ledger), the cycles on the head's critical path by kind, the head's cycles $T$ and Fmax.
  3. *The critical path* (`simulator.md` §3.1, traced times). A head's `done` carries the one chain of waits that set
     it, and the segments' cycles add up to $T$ exactly. A segment is labeled by its module (gemm, qk, sm, pv, acc,
     ctrl) and by its kind:
     - *DPE load:* a pass's input planes;
     - *DPE compute:* the $P$ planes, the shift-accumulate, the ACAM and the hand-overs;
     - *DPE drain:* the output planes a consumer takes;
     - *stream:* the plane words between modules and the FIFO reads;
     - *logic:* every other named latency.

     The results page shows the chain at four stages (§5, breakdowns; user, 2026-10-27): GEMM (gemm, with the
     controller's start), $QK^T$ (qk), softmax (sm with the accumulator acc) and PV (pv), as bars of each config's
     latency over the lowest config's ($G_D$ ratio) split by the stages' shares (`dse_critical_path.png`); the kinds
     and modules stay in `critical_path.json` and the config tables. Every share is the geometric mean over the six
     heads, scaled to 100 %.
  - **Results:**
    - *By stage:* at $C = 64$ the $QK^T$ stage holds 62–65 % of the path, the softmax 17 %, GEMM 14–17 % and PV 4 %;
      at $C = 128$ the softmax 48 %, GEMM 37 % and $QK^T$ 14 %; at $C = 256$ GEMM 56 %, the softmax 34 % and $QK^T$
      10 %. PV is absent from the path of 4 of 6 heads at $C = 128$ and 2 of 6 at $C = 256$ (the chain never waits on
      it there), so its geometric mean is 0 at those configs (3–12 % where present). The latency runs from 1.35× the
      lowest config at 64×64 (1.23–1.35× at $C = 64$) through 1.03–1.08× at $C = 128$ to 1.00 at 512×256.
    - *By kind:* DPE compute is 44–66 % of the attention cycles: 64–66 % at $C = 64$, 44 % at $C = 128$, where logic is
      48 %, and 56 % at $C = 256$.
    - *By module:* the QK DIMM leads at $C = 64$ (55–56 %), the accumulator at $C = 128$ (47 %), the projections at
      $C = 256$ (50 %).
    - *FC:* the one pass splits into compute and the output stream (36–41 % each), the tree's logic (8–19 %), and load
      and drain (5 % each).

### 9.4 Energy breakdown

- **The pass price (§5; 2026-10-17):** the whole array fires on every pass (the cells and the ACAM at the full
  $R \times C$, the output buffer and the drain), and only the rows in use are read. On average an attention pass costs:
  - 13.2 pJ at 64×64, 14.7 pJ at 128×64 and 73.7 pJ at 512×256;
  - 18.6 pJ at 512×64, against 24.4 as the full array: a conversion on an $R > C$ array reads $I$ of its $R$ rows.
- **FC:**
  - the DPE passes are 69–91 % of the energy, the port traffic 7–17 % and the memory bytes 0.4–1.9 %. The CLB adds
    (the tree, so only with $V > 1$) are 19–25 % at $R \le 128$ and 0 by geometric mean at $R \ge 256$, where 1 of
    the 4 shapes ($R = 256$) or 3 of them ($R = 512$) has $V = 1$; where present they are 12–16 % (by the summed
    total, until 2026-10-27: passes 68–82 %, adds 6–25 %);
  - the pass count is the tile count, which falls faster than the price rises, so FC energy falls as the array grows.
- **Attention:**
  - the DPE passes are 53–74 % of the energy, the CLB adds and compares 19–41 %, the port traffic 5–8 % and the memory
    bytes 1 % or less;
  - the pass count depends on $I$ only (about 62k at $I = 64$, 31–32k at 128, 16k at 256), so at a fixed $I$ the energy
    rises with $R$: the cells and the ACAM grow with the array, the work does not.

### 9.5 What follows

The two families pull in opposite directions:
- FC goes to the largest array: 512×256 wins area, latency and energy at once.
- Attention goes to the narrow arrays: at $C = 64$ the soft logic is smallest, and the latency a wider window buys
  costs more area than it saves.

Across the families the front holds the five configs of §8.3, closest to the origin at $C = 64$ with $R$ = 512 or 256
(512×64 and 256×64 tie in $d$). The $R = 512$ arrays with wider windows (512×128, 512×256) stay on the front through
their FC scores, and 128×64 through its attention score.

### 9.6 The modeling assumptions behind the difference (each could be revisited)

1. **The fixed attention mapping** (§4.2). The crossbar count does not follow the array size. A mapping that used the
   extra cells of a large array (several windows packed into one crossbar, or more GEMM copies) would change the
   attention ranking.
2. **The pass price:** the whole array fires on every pass (the cells and the ACAM at the full $R \times C$), and only
   the rows in use are read (2026-10-17; before, both sides were priced as the full array). The fixed part, cells plus
   ACAM, is what makes a large array expensive per pass whatever the window.
3. **One projection copy** ($P_{proj} = 1$). The X stream is one token per pass period, so the projections end at a
   median 40 % of the attention cycles.
4. **(Resolved 2026-10-23) The ports.** The cycles, the area and the RTL now all use the row-parallel interface ($R$
   bits in, $C$ out per cycle, as bit planes). Until then the pre-bit-plane ports bounded the score stream (about
   $n^2/5$) and the projection load.
5. **FC is a single GEMV** ($M = 1$), synthesized on its own. Its $K$ activation bits are chip pins, so the
   $K = 2048$ builds sit on a 75 × 75 chip whose I/O ring is full. A batched FC, or one fed from on-chip memory,
   would weigh the latency and the routing differently.
6. **Area and Fmax come from VTR:** VPR's counts and Fmax from the sweep of 2026-10-23/26 on the row-parallel XMLs,
   Fmax the mean of three seeds. Each used grid cell is priced at the routing-aware CLB tile. The crossbar tile follows
   the row-parallel rule (§5.1: whole columns of a pin-set height, so tall, narrow arrays leave a column mostly empty).
   The memory blocks are VPR's count (the model predicts more on 53 of 54 builds).
7. **The crossbar tile's pins at 512×64.**
   - The tile's data pins are not swappable (2026-10-23: VPR's post-route pin fix-up aborted with swappable pins).
   - The tile rule gives each tile row a CLB's 60 pins, spread over the tile's edge: 23.6 input pins per edge spot on
     the 2 × 9 tile of 512×64, the most of the 9 tiles, against 15 per CLB side.
   - Since 2026-10-27, 512×128's tile is 2 × 9 too, with the same 519 input pins (23.6 per spot) and 133 outputs.
     Its builds were placed on the earlier 3 × 9 tile (21.6 per spot), so a re-run on 2 × 9 would meet this density
     for the first time. None is planned (user, 2026-10-27).
   - FC-2048x256@512×64 (16 of these tiles) routes on 6 of 20 seeds at channel width 300. VPR stacks 6–7 of its tiles
     in one column, and the overloaded wires lie along that column (`LEDGER.md` Needs you 27 (f)). The likely reason is
     the narrow tile's pin density with fixed pins; that is not proven inside VPR.
   - Its circuit is the same template and RTL as every FC build. Its Fmax is the mean of seeds 11, 31 and 47, 272.4
     MHz: the first two of 15 more seeds, run in parallel, to finish routing (your pick, made before the results). The
     mean of all six routed seeds is 274.7 MHz, and no rank or front depends on the choice.


---

## Appendix A Attention shapes: rules, sources, rejected candidates

Moved from `v2/experiment/dse/plan.md` §3.1, which stays as the source record. The jet-tagging sources [14–19] were
checked on 2026-10-13; [14], [16] and [17] were read in full text, and [14] and [15] also in their code.

### A.1 Selection rules

1. **Textbook attention only**: $\mathrm{softmax}(QK^\top/\sqrt{d})\,V$ over all $n$ tokens. No window, no score
   bias, no mask. User 2026-10-12: the heads go into a complete model, and an unusual attention scheme multiplies the
   implementation effort. A class token counts as an ordinary token.
2. **$n$ taken to a power of two** (user 2026-10-13): $n$ = the power of two nearest to the paper's token count
   (patches or particles, plus the class token where the model has one). The workload is modeled at that $n$
   directly, with no padding and so no key mask.
3. **$n$ = the length a cited FPGA paper runs the model at** (user 2026-10-12), never picked by us.
   - Where no FPGA paper runs the model (BERT-Tiny), $n$ is the GLUE length of the BERT FPGA papers [5, 6], marked
     "by analogy".
   - Where the length appears only in the paper's code (JetFormer-JetClass), it is marked so.
4. **Models run by FPGA transformer accelerators** [1–7, 14, 15]. Flagged exceptions:
   - BERT-Tiny: no FPGA paper.
   - JetFormer-JetClass: from an FPGA paper, but trained and evaluated on GPU only.
5. **One shape per model** (user 2026-10-12): a model listed twice would count twice in the geomean. Two sizes of
   one family count as two models.
6. **Both $V = 1$ and $V > 1$** appear; $V$ lives only in the projections.
7. **Two shapes per application** (user 2026-10-13): image, text, jet tagging at the LHC. Preferably each shape
   differs from the others.
8. **Inside the core's domain**: $d \ge B_{kv} = 16$, $8 \le S = \min(n, I) \le I$, $B_{kv} \le \min(n, I)$.

### A.2 Why each shape (primary source, then backups)

- **ViT-B/16, $n = 256$**
  - Primary: ViTA's own setting on an edge FPGA (Zynq ZC7020) [1]: "We consider an image dimension (H×W) of 256×256,
    thus giving the sequence length (N) as (H.W)/P² = 256." ViTA counts the patches only, no class token.
  - Model: 12 layers, $d_m$ 768, 12 heads, 16×16 patches [10].
- **DeiT-T, $n = 256$** (user 2026-10-13; DeiT-S was the alternative)
  - Primary: HG-PIPE [2] runs DeiT-tiny on ZCU102 (split into four parts) and on VCK190, with sequence length
    T = 196.
  - Backups: ViTA [1] runs DeiT-T at 224×224 ($N = HW/P^2 = 196$). HeatViT [3] runs DeiT-T on ZCU102. The survey's
    model table lists DeiT-tiny [4].
  - 196 patches + 1 class token [9] = 197 tokens → 256.
  - Model: 12 layers, $d_m$ 192, 3 heads, 16×16 patches [9].
- **BERT-base, $n = 128$**
  - Primary: FQ-BERT [5] (ZCU102 / ZCU111, batch 1): "the length of sentence is set to 128".
  - Backups: the multi-FPGA study [6] uses 128 as the GLUE typical size; the survey lists BERT-base designs [4].
  - COBRA [7] runs BERT-base at 512 on KV260 / ZCU102. With one shape per model, 128 wins (two papers).
- **BERT-Tiny, $n = 128$ (by analogy)**
  - Model: Google's compact BERT [12], $d_m$ 128, 2 heads (heads $= d_m/64$).
  - No FPGA paper on it was found, so $n$ is the GLUE length of [5, 6].
  - Kept for $V = 1$ on every config and for continuity with the earlier DSEs (Round-1 `attention_128_64`, the
    committed 2026-10-10 rows).
- **JetFormer-150P, $n = 32$**
  - Primary: JetFormer [14], an encoder-only transformer for LHC jet tagging (from offline analysis to FPGA
    triggers). §5.2.1: "The JetFormer model trained on the HLS4ML 150P dataset uses a compact architecture with 3
    transformer encoder layers, an embedding dimension of 64, and 2 attention heads". Table 2 runs it at 30 / 50 /
    100 / 150 particles.
  - The parameter counts fit one architecture over Table 2 exactly: $101{,}637 + 6\,(n_p+1)^2$ at $n_p$ = 30 / 50 /
    100 / 150. The $(n_p+1)^2$ term is a score BatchNorm that is defined in `transformer/src/layer.py` but commented
    out of `forward`.
  - Backups:
    - the FPGA build of the same configuration, Wojcicki et al. ICFPT 2022 [15]. Its repository's
      `hls/firmware/defines.h` gives `N_PARTICLES 30`, `N_FEATURES 16`, `N_TRANSFORMER_LAYERS 3`, `N_HEADS 2`,
      `N_EMBEDDED_DIM 64`, and the comment "N_TRANSFORMER uses N_PARTICLES + 1 to account for the hidden class
      tokens". The paper text itself was not read.
    - JetFormer's code default `--num_particles 30`.
    - Laatu et al. [16] run single-head MHA at 32 particles on an Alveo U250 (83 ns, Table 1).
  - 30 particles + 1 class token = 31 tokens → 32; $d = 64/2 = 32$.
- **JetFormer-JetClass, $n = 128$ (flagged)**
  - Primary: JetFormer [14] §5.2.1: "For the JetClass dataset, we scale up JetFormer to a larger configuration with
    10 transformer encoder layers, an embedding dimension of 128, and 8 attention heads", so $d = 16$.
  - The particle count is only in the code: `transformer/jetclass_dataset.py` pads every jet to `maxlen=128`
    (`jetclass_train.py`: `num_particles = 128`). The paper says only "zero-padding is applied as in the
    150-particle dataset".
  - 128 + 1 = 129 tokens → 128.
  - Flagged: this size is trained and evaluated on GPU only.
  - Backup for the head size: ParT [17] on JetClass, $d_m$ 128, 8 heads, "a query dimension of 16 for each head".
- **Textbook check of JetFormer** (`transformer/src/layer.py`, `SelfAttention.forward`):
  - $Q, K, V$ come from bias-free linear maps, followed by `softmax(energy / head_dim ** 0.5)`, with no bias and no
    mask;
  - the class token is prepended as an ordinary token (`transformer/src/net.py`).

### A.3 Rejected candidates

| candidate | why not |
|---|---|
| DeiT-S (256, 64, 384) | The second image model is DeiT-T (user 2026-10-13). |
| BERT-Small (128, 64, 512) | It was in the 2026-10-12 set; dropped for two shapes per application (rule 7). It was the weakest text shape (no FPGA paper). |
| Swin-T | Window attention [1], a relative position bias and a shifted-window mask [13] (rule 1). |
| BERT-base at 512 [7], BERT-Tiny at 512 | One shape per model (rule 5). |
| BERT-Mini ($d_m$ 256) | No FPGA paper; $V > 1$ only at $R$ = 128. |
| edge-LLM decode [8] | One query row against the cached keys, a different shape from the core's runs. |
| JetFormer-tiny ($d_m$ 8, 2 heads, $d$ 4) | The FPGA-deployed JetFormer [14] §4.4: $d = 4 < B_{kv} = 16$ (rule 8). |
| JetFormer-150P at 150 particles | One shape per model; 30 particles is the FPGA build [15]. |
| Laatu et al. MHA [16] | The paper text gives no $d_m$. |
| Jiang et al. b-tagging [18, 19] | Hidden size 64 and 2 heads, 9,135 parameters, but no head dimension. |
| ParT [17] | Interaction matrix $U$ added to the pre-softmax scores as a bias (rule 1); no FPGA build. |
| Linformer [16] | $K$, $V$ projected to $k < n$ rows before the softmax (rule 1). |

### A.4 References

1. ViTA: A Vision Transformer Inference Accelerator for Edge Applications (arXiv 2302.09108). Zynq ZC7020, int8,
   150 MHz. §III-A: ViT-B/16 at 256×256 → $N = 256$. Tables III–IV: ViT-B/16, DeiT-S, DeiT-T, Swin-T at 224×224.
   https://shashanknag.github.io/files/camera_ready_paper.pdf
2. HG-PIPE (arXiv 2407.17879). DeiT-tiny / small; ZCU102, VCK190; T = 196. https://arxiv.org/html/2407.17879v2
3. HeatViT (arXiv 2211.08110). DeiT-T / S / B on ZCU102. https://ar5iv.labs.arxiv.org/html/2211.08110
4. Recent Developments in Transformer Inference Deployment on FPGA Platforms: A Survey (arXiv 2609.01212).
   https://arxiv.org/html/2609.01212
5. FQ-BERT (arXiv 2103.02800). ZCU102 / ZCU111, batch 1, sentence length 128. https://arxiv.org/pdf/2103.02800
6. The Feasibility of Implementing Large-Scale Transformers on Multi-FPGA Platforms (arXiv 2404.16158). Length 128.
   https://arxiv.org/pdf/2404.16158
7. COBRA (arXiv 2504.16269). BERT-base at 512, KV260 / ZCU102. https://arxiv.org/pdf/2504.16269
8. TeLLMe v2 (arXiv 2510.15926). Ternary LLM on an edge FPGA. https://arxiv.org/abs/2510.15926
9. DeiT (arXiv 2012.12877). Ti / S / B = $d_m$ 192 / 384 / 768, 3 / 6 / 12 heads, 12 layers, class token.
   https://arxiv.org/abs/2012.12877
10. ViT (arXiv 2010.11929). Base: 12 layers, $d_m$ 768, 12 heads. https://arxiv.org/abs/2010.11929
11. BERT (arXiv 1810.04805). Base: L 12, $d_m$ 768, 12 heads. https://arxiv.org/abs/1810.04805
12. Well-Read Students Learn Better (arXiv 1908.08962). The compact BERTs, heads $= d_m/64$.
    https://arxiv.org/abs/1908.08962
13. Swin Transformer (arXiv 2103.14030). Window attention, relative position bias, shifted windows with masking.
    https://arxiv.org/abs/2103.14030
14. JetFormer (Zheng et al.; arXiv 2601.17215, January 2026). §3.1 class token, no positional encoding; §5.2.1 the
    150P and JetClass models; Table 2: 30 / 50 / 100 / 150 particles; §4.4 JetFormer-tiny on FPGA (Allo HLS).
    https://arxiv.org/abs/2601.17215. Code: https://github.com/walkieq/JetFormer
15. Accelerating Transformer Neural Networks on FPGAs for High Energy Physics Experiments (Wojcicki, Que, Tapper,
    Luk; ICFPT 2022). Repository: https://github.com/custom-computing-ic/Transformer_Neural_Network_HLS
16. Sub-microsecond Transformers for Jet Tagging on FPGAs (Laatu et al.; NeurIPS 2025 ML4PS, arXiv 2510.24784).
    Single-head MHA, 8–64 particles, U250, 44–140 ns. https://arxiv.org/abs/2510.24784
17. Particle Transformer (ParT; arXiv 2202.03772). JetClass; 8 heads × 16; pair bias $U$.
    https://arxiv.org/abs/2202.03772
18. Low Latency Transformer Inference on FPGAs for Physics Applications with hls4ml (Jiang et al.; JINST 20 P04014,
    arXiv 2409.05207). https://arxiv.org/abs/2409.05207
19. Ultra Fast Transformers on FPGAs for Particle Physics Experiments (Jiang et al.; arXiv 2402.01047). b-tagging,
    15 tracks, 2 heads, 9,135 parameters. https://arxiv.org/abs/2402.01047
