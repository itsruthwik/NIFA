# DSP vs DPE — one attention head, three implementations

Not maintained at present: the scripts predate the move of the VTR flow to `vtr/` and of the legacy simulator to
`core/model/`, and the results in `results/` were removed; their imports and paths are not updated.

The plan and decision log `exp.md` (decisions D1–D50, cited below and in the code), `design_notes.md` and the two
`full_precision/PLAN.md` files are archived in `jojo-track/archive/legacy-records/files/dsp_study/`.

The side study behind one of the paper's primary results: the same attention head, and each of its blocks, built three
ways on one FPGA and compared on resources, Fmax and cycles. **DPE-based** = CLB + NL-DPE crossbars, the stage-1 RTL
as it is. **DSP-based** = CLB + DSPs (`int_sop_4`), EXP and LOG as CLB tables. **Hybrid** = crossbars where weights are
stored (the projections), DSPs for every data × data product, EXP and LOG as CLB tables. Each kernel (projection,
DIMM, softmax) has two implementations, DPE-based and DSP-based. Hybrid is a variant of the whole head only (the user,
2026-11-16, `exp.md` D16): the Hybrid head uses the projection kernel of the DPE-based head and the DIMM and softmax
kernels of the DSP-based head, the same files byte for byte, and only `hybrid/attention.v` holds glue between them. Accuracy is not compared:
the three compute the same integer function at the same tiling; only latency and resources are (the user, 2026-11-09).

Resources and Fmax come from VTR (one seed, 11, channel width 300; the three heads with output projection: the mean
Fmax of seeds 11, 13 and 17, `exp.md` D17) on one arch, `arch/nl_dpe_128x64_auto_both.xml`,
the DSE's auto layout with the crossbar column moved off the DSP column. Cycles come from the legacy simulator's
cycle-exact models for the DPE-based variant (`sim/legacy`; never iverilog) and from iverilog on the generated circuit
for the hybrid and DSP-based ones, every output word checked against an integer reference. Every hardware number is a
measurement of a run named in `results/`.

## The workload and its blocks

One head of textbook int8 attention at the stage-1 mapping ($P_{proj} = 1$, $N_E = d$, $N_{EP} = 2d$, $N_{EXP} = 2$,
$N_{OC}$ by the floor rule, $B_{kv} = 16$, $S = \min(n, I)$, $I = \min(R, C)$), compared as a whole and block by block:

| block | what | shape at a head $(n, d_{model}, d)$ |
|---|---|---|
| `proj` | one Q, K or V projection, $Y = X W$ | $[n, d_{model}, d]$ |
| `dimm_qk` | the $QK^\top$ DIMM, scores $= \mathrm{sat8}(QK^\top \gg 5)$ | $[S, d, B_{kv}]$ |
| `softmax` | the online softmax with its accumulator, EXP/LOG inside | $(S, n, d)$ |
| `dimm_pv` | the $PV$ DIMM, raw sums to the accumulator | $[S, B_{kv}, d]$ |
| `nl` | the EXP/LOG unit alone, a window of $I$ values | `exp`, `log` |
| `attention` | the whole head, cycles $= t_{done} - t_{start}$ | $(n, d_{model}, d)$ |

## Shapes

The six attention shapes of the DSE (`dse/space.py`). BERT-Tiny is the development shape and the only head shape
built so far; the softmax is also built alone at the three other softmax shapes (step 8 adds the rest). The four
$d = 64$ shapes share one DIMM pair, so step 8 has 3 DIMM pairs, 4 softmax shapes, 5 projection shapes and 6 heads per
variant. Both new heads are in domain at all six shapes (`scripts/mapping.py` prints each head's status and the copy
width its PV DIMM gets).

| shape | $n$ | $d_{model}$ | $d$ | dimm_qk | dimm_pv | softmax | DSP proj DSPs |
|---|---|---|---|---|---|---|---|
| BERT-Tiny | 128 | 128 | 64 | [64, 64, 16] | [64, 16, 64] | (64, 128, 64) | 256 |
| BERT-base | 128 | 768 | 64 | same | same | (64, 128, 64) | 1,536 |
| DeiT-T | 256 | 192 | 64 | same | same | (64, 256, 64) | 384 |
| ViT-B/16 | 256 | 768 | 64 | same | same | (64, 256, 64) | 1,536 |
| JetFormer-150P | 32 | 64 | 32 | [32, 32, 16] | [32, 16, 32] | (32, 32, 32) | 128 |
| JetFormer-JetClass | 128 | 128 | 16 | [64, 16, 16] | [64, 16, 16] | (64, 128, 16) | 256 |

## Implementations

One file per variant and block, `<variant>/<block>.v`, each holding every module of that block ("Layout" below). The
DSP count is never set by hand: the DSP side keeps the DPE side's tiling and the slot rule (a key block in
$T = S B_{kv} / Q$ cycles, $Q = I/8$ values per word), so a DSP block has the lanes it must produce per cycle (softmax
$TO = D Q / B_{kv}$, DIMM $TN = N Q / B_{kv}$, projection $TN = Q$), in chains of 4. `scripts/mapping.py` derives every
parameter and the expected crossbar and DSP counts, which gate every build.

| block | DPE-based | hybrid | DSP-based |
|---|---|---|---|
| proj | `dpe/proj.v`: rtl `gemm_top`, one crossbar per $128 \times 64$ of $W$ | `hybrid/proj.v`: the same file as `dpe/proj.v` | `dsp/proj.v`: `dsp_proj` = `dsp_gemm` + the X and W memories + a row-major Y buffer, $2 d_{model}$ DSPs |
| dimm_qk, dimm_pv | `dpe/dimm.v`: rtl `dimm_tile_top`, $d + 2$ and $2d + 1$ crossbars | `hybrid/dimm.v`: the same file as `dsp/dimm.v` | `dsp/dimm.v`: `dsp_dimm`, streaming, a job per 135 cycles (131 with the half-row copy), 128 DSPs each; the PV instance reads P as an unsigned byte |
| nl | `dpe/nl.v`: `nl_acam`, one ACAM crossbar + the transposer `xpose` | `hybrid/nl.v`: the crossbar unit, the same modules as `dpe/nl.v` | `dsp/nl.v`: `nl_clb` + `nl_table`, $Q$ CLB tables |
| softmax | `dpe/softmax.v`: rtl `softmax_online_top` + `softmax_online_acc` as one module `dpe_online_softmax`, $N_{EXP} + 2 + 2 N_{OC}$ crossbars | `hybrid/softmax.v`: the same file as `dsp/softmax.v` | `dsp/softmax.v`: `dsp_softmax`, EXP and LOG in CLB tables (`nl_table`), $TO + 1$ DSPs |
| attention | `dpe/attention.v`: rtl `att_head` as it is (3 `gemm_top`, 2 `dimm_tile_top`, the softmax, `att_ctrl`) | `hybrid/attention.v`: `hybrid_attention` = 3 `gemm_top` on one token plane wire (the input of `att_head`), then `xpose` (planes to values) and `pack`, + the core | `dsp/attention.v`: `dsp_attention` = 3 `dsp_proj` + the core |
| attention_o | `dpe/attention.v`: `dpe_attention_o` = `att_head`, the buffer `o_planes`, and one more `gemm_top` | `hybrid/attention.v`: `hybrid_attention_o` = the head, the buffer `o_rows`, `xpose` (values to planes) with the pass gate, and one more `gemm_top`; Y goes out as plane words | `dsp/attention.v`: `dsp_attention_o` = the head, `o_rows`, and 1 or 3 more `dsp_proj`; one pass after each softmax run |

The two heads share one attention core, `attn_core` (step 6: the QK and PV `dsp_dimm`, `dsp_softmax`, three FIFOs,
the sequencer), so they differ only in their projection front-end. Three things about the
core that the tables do not show:

- The softmax runs on fixed slots of $T$ cycles per key block and cannot wait, while a `dsp_dimm` job takes
  $T + 8/\mathrm{CPW} - 1$ cycles (the block copy). The QK DIMM is given a head start; the PV DIMM cannot be (its P
  comes from the softmax), so the core sets the PV DIMM's copy width `CPW` to the smallest value that keeps it inside
  the slots (`scripts/mapping.py` `core_pcw`).
- The token stream must stay steady once the first $S$ tokens are in (a row per 15 cycles or faster at BERT-Tiny): a
  stalled stream starves the softmax, which the testbench counts and the hardware does not signal.
- The DSP-based head stores X once per projection (three X memories), the simple composition of three `dsp_proj`; a
  shared X memory would save about 112 memory blocks (an estimate from the projection's 116).

The contract on the DSP side: every edge carries whole values, row-major, $Q$ consecutive values per word (o_part:
$TO$ values of 21 bits; a token row: $d_{model} Q / d$ bytes); handshakes `*_v` / `*_rdy`, or the consumer's own read
strobe where it consumes on a fixed schedule (the softmax slots). The DPE side keeps stage 1's plane framing (a window
of $E$ elements as 8 words of $E$ bits, word $b$ = bit $b$ of every element); `xpose` converts, and a conversion is
charged to the design whose system needs it (the user, 2026-11-09): the DPE blocks are the rtl/ modules as they are,
the hybrid head converts its projection outputs and the input of its output projection (the token input and the Y
output are plane words, as in the DPE-based head), the DSP-based head converts nothing. The comment at the top of
each RTL file gives its function and its main numbers in 15 lines or fewer; each port has one comment in the port list.

## Layout

```
dpe/ dsp/ hybrid/   the RTL, one file per block: <variant>/<block>.v (proj, dimm, softmax, nl, attention); the three
                    folders have the same five files (2026-11-13). The hybrid kernel files are byte copies:
                    proj.v of dpe/, dimm.v and softmax.v of dsp/ (2026-11-16; scripts/check_modules.py checks it)
dsp/full_precision/ hybrid/full_precision/
                    the second RTL of the DSP-only and of the Hybrid head, with the precision of exp.md D39 (D40):
                    the same five files, the driver run.py (ref | sim | vtr | table), and in dsp/: ref.py
                    (the expected values) and tb/ (the testbenches and the DSP simulation models). The files of
                    dsp/ and hybrid/ are the heads of the page and do not change
arch/               nl_dpe_128x64_auto_both.xml (the study's FPGA; scripts/arch.py derives any RxC) and clock.sdc
scripts/            run.py (gen | sim | vtr | sweep | table), mapping.py (shapes -> parameters), gen.py (the launch
                    file), vtr.py (the flow and the gates), arch.py, dpe_cycles.py (the legacy simulator),
                    gen_nl_table.py (the CLB tables), check_modules.py (the gate on the RTL copies); the sweep
                    at n = 2048:
                    build.py (the VTR builds), collect.py, dsp_cycles.py (the cycle model), head_sweep.py,
                    time_split.py (fill, core and drain of each point), page.py,
                    render_page.py (PNG files of the page, light and dark), mem_plan.py and mem_profiles.json (the
                    memory of parallel builds against the time), overuse.py (where the overused wires of a
                    failed route are, read-only)
status.py           the state of the plan of exp.md section 3: points, seeds, caches
tb/                 the testbenches (tb_*.v, int_sop_4.v), the checkers (check_*.py), the references and framing
                    (head_ref.py, forms.py, framing.py), the tests of the scripts (test_*.py)
results/            the final numbers and the page; results/README.md lists each file
.env/               not tracked: the Python environment of scripts/real_heads.py (torch for the CPU, transformers, datasets, pillow; D45)
model_utils/        not tracked: hf/ (the models and datasets from Hugging Face) and heads/ (the recorded heads, <model>_n<n>.npz; D45)
work/               not tracked: work/vtr_run/ (the VTR builds of scripts/build.py), work/runs/ (cycle records), work/tb/ (checker cases),
                    work/tmp/
```

Rules of the RTL files:

- A head file (`attention.v` of each folder) holds only the modules of the head. It instantiates the modules of
  `proj.v`, `dimm.v` and `softmax.v` of its folder.
  `scripts/gen.py` puts those files before the head file in the launch file (`STUDY_DEPS`), and a simulation compiles
  them together. `scripts/check_modules.py` (check 4) and `tb/test_gen_top.py` gate this rule.
- A block file (`proj.v`, `dimm.v`, `softmax.v`, `nl.v`) is complete, because each block is also built alone. Thus two
  small modules are in two files of one folder (`nl_table`, `xpose`).
- The same module can be in two folders (for example `dsp_dimm` in `dsp/dimm.v` and `hybrid/dimm.v`).
  `scripts/check_modules.py` gates each copy: identical in the study, identical to `rtl/vtr/` in `dpe/*.v`, and the
  tables identical to the generator's.
- `dpe/attention.v` holds `att_ctrl` and `att_head` (the text of `rtl/vtr`) and the three modules of the output
  projection.
- K and V block memories (`exp.md` D11): they are in the DIMM modules, in block RAM. No memory of the head is
  on a port, and the top of a head has pins for the token rows, the output rows and the control only.
- Weights of the DSP-only head (2026-11-14): `Wq`, `Wk`, `Wv` and `Wo` are in BRAMs before the run. No logic loads
  them. Each weight bank has one write enable on a port (`w_we`, `wo_we`, with `w_a` and `w_d`): the port keeps the
  BRAMs in the netlist. `tb/tb_dsp_gemm.v` tests this port. The other testbenches put the weights in the memories
  through the hierarchy and hold the enables at 0.
- `dpe/*.v` are rtl/vtr's text, the VTR twins (the DPE-based variant is never simulated in iverilog). One exception,
  listed in the gate: `dpe/softmax.v` writes two clamps as bit tests (Parmys folds the compare form of rtl/vtr into
  constant registers, the gate `no_folded_reset`). The head instantiates the modules of `dpe/softmax.v`, so it has
  the bit-test form.
- The crossbar `dpe` and the DSP `int_sop_4` are hard blocks of the arch: Parmys takes them from the arch's models; the
  simulations compile `rtl/sim/dpe_nldpe.v` (with `-DSIM`) and `tb/int_sop_4.v`. `hybrid/proj.v` and `dpe/proj.v` hold the
  VTR text of `gemm_top`; a simulation of the hybrid head compiles its simulation twin `rtl/sim/gemm_top.v` instead.
- Comments (2026-11-13): one header of 15 lines or fewer at the top of a file, in Simplified Technical English, and
  one or two lines before each module. The comments inside the modules of `dsp/` and `hybrid/` are short sentences
  too. The comments inside the `dpe/` modules are the frozen text of `rtl/` (`dpe/nl.v` is ours and is short).
- Synthesis rules: one `parameter` per line (the top generator reads the header), no runtime products or variable
  part-selects (`rtl/tools/lint_rtl.py`), memories 1R1W or 2R2W, DSP chains one cycle per DSP with the first `chainin`
  open, `ifdef SIM` only for the crossbar model.

## Commands

```
export PYTHONDONTWRITEBYTECODE=1                                   # from the repo root; TMPDIR goes to dsp_study/work/tmp
python3 dsp_study/status.py [-v] [--seeds]                         a summary of the plan (exp.md section 3): runs required, done, caches; -v each point
python3 dsp_study/scripts/build.py list | run IMPL DM [RxC] | launch [--jobs N] | mem | smoke
                                                                    the VTR builds (exp.md section 4): seeds in order, the synthesis cache,
                                                                    resume by the same command; mem = the memory of the builds that run
python3 dsp_study/scripts/run.py gen|sim|vtr|all <dpe|hybrid|dsp|all> <block> <shape> [--dpe 128x64] [--seed 11]
    blocks proj dimm_qk dimm_pv softmax attention with a head: bert_tiny bert_base vit_b_16 deit_t jetformer_150p
    jetformer_jetclass; standalone softmax 64x128x64 (S x N x D); the EXP/LOG unit nl exp|log
    (a variant a block does not have is reported as n/a and skipped)
python3 dsp_study/scripts/run.py sweep <step> [--variant all] [--blocks ...] [--shapes ...] [--jobs 8]
python3 dsp_study/scripts/run.py table [--json FILE] [--csv dsp_study/results/results.csv]
python3 dsp_study/scripts/check_modules.py [--diff]                the gate on the RTL copies
python3 dsp_study/exp_compare.py                                    the EXP unit of the DPE-based head (ACAM) and of the DSP/Hybrid heads (table) against numpy exp (D38)
python3 dsp_study/precision_bounds.py [--cap 32] [--n 2048]           the bit width of each stage of the integer head (projection, QK^T, softmax, PV, output), the DSP mode, and the integer model of the softmax against float64 (D39)
python3 dsp_study/acam_dt.py [--zip FILE] [--params FILE]            the ACAM EXP as decision trees (BERT-Large layer 0, matmul1) against numpy exp (D42)
python3 dsp_study/accuracy.py [--n 128 2048] [--dm 128] [--d 64] [--seed 11 ...] [--json FILE]     the SQNR of the 5 head implementations (dpe, dsp and hybrid draft and full) against a float64 attention, each layer, and the same-accuracy target (D43)
dsp_study/.env/bin/python -I dsp_study/scripts/real_heads.py [--models bert-tiny ...]     head 0 of layer 0 of the 6 source models with real inputs, to model_utils/heads/ (downloads to model_utils/hf/; D45)
python3 -I dsp_study/accuracy.py --heads dsp_study/model_utils/heads/<model>_n<n>.npz --json dsp_study/work/accuracy_real/<model>_n<n>.json     the 5 implementations on a recorded head, each of its 8 runs (D45)
python3 dsp_study/scripts/accuracy_page.py     results/accuracy.html from work/accuracy_real/*.json: the error against the float64 reference for each model, and the ratio of the errors of dpe, dsp-draft and hybrid-draft (D44, D45)
python3 dsp_study/dsp/full_precision/run.py ref|sim <module> | vtr <d_model> [--dry] | table
python3 dsp_study/hybrid/full_precision/run.py ref|sim <core|head> | vtr <d_model> <RxC> [--dry] | table
                                                                    the full-precision heads (D40): the expected values of a module, its iverilog
                                                                    check, a build (only on the user's go), the table against the page
python3 dsp_study/tb/check_<xpose|gemm|dimm|proj|softmax|nl>.py     the fixed test cases of a module (iverilog)
python3 dsp_study/tb/check_core.py [--jobs 14]                      the attention core alone (3.5 min)
python3 dsp_study/tb/check_attention.py --variant hybrid|dsp [--jobs 14]     a head end to end (hybrid 2 min, DSP 13)
python3 dsp_study/tb/check_attention_o.py --variant hybrid|dsp --NSEQ 32 --DM 64 --D 32   with output projection
python3 dsp_study/tb/check_dimm.py                                  the DSP DIMM
python3 dsp_study/scripts/mapping.py 128x64                         every head's blocks, variants, expected counts
python3 dsp_study/scripts/time_split.py [--jobs 12]                 fill, core and drain of each point (2 min)
atlas/.venv/bin/python dsp_study/scripts/render_page.py [--page FILE]   the page as PNG files, light and dark, before a publish
python3 dsp_study/scripts/mem_plan.py profiles | plan FILE | selftest   the memory of a schedule of builds
```

The order of the scripts of the sweep at $n = 2048$ (collect, head_sweep, page, the tests) is in `results/README.md`.

A VTR run, or any long run, starts only on the user's explicit go, in the background; paths handed to VTR are absolute;
every run file is under `dsp_study/work/`. The scripts need the repository around them: `dse/vtr/smoke.py` (the top
generator, elaboration, the flow), `sim/legacy` (the DPE cycles), `rtl/sim` (the behavior models), `dse/space.py`
(the shapes), `rtl/tb/dimm/cases.py`.

## Status

| step | work | status |
|---|---|---|
| 0 | the layout, the contract, the four blocks of 2026-11-08 regenerated and rebuilt | done 2026-11-09 (the DPE blocks measured once with value-framed wrappers: +239 CLBs on the DIMM, +989 on the softmax; the user chose to charge conversions to the system that needs them, so the DPE blocks are the rtl/ modules) |
| 1 | the EXP/LOG unit: crossbar vs CLB tables (`dpe/nl.v`, `dsp/nl.v`; `tb/check_nl.py`, 32 cases) | done 2026-11-10: crossbar unit 240 tiles (234 CLB + 1 crossbar), 311 MHz, 37 cycles a window, one per 10; tables EXP 102 CLB at 238 MHz, LOG 12 CLB at 542 MHz, 9 cycles, one per 8 |
| 2 | the DSP-based softmax (`NL = 0` of the template; `tb/check_softmax.py`, both NL) | done 2026-11-10: 599 tiles, 123.9 MHz, 1,483 cycles vs the hybrid's 687 tiles, 124.3 MHz, 1,519 and the DPE-based 3,457 tiles, 128.5 MHz, 1,398; all three also built alone at (32, 32, 32), (64, 128, 16) and (64, 256, 64) |
| 3 | the streaming DSP DIMM (`dsp/dimm.v`; `tb/check_dimm.py`, 37 cases) | done 2026-11-10: a job per 135 cycles at both BERT-Tiny instances, one job 144 cycles; QK 1,541 tiles at 191.2 MHz, PV 1,448 at 218.5 MHz. The PV instance reads P as an unsigned byte (`A_UNS`), as the softmax sums it. The copy width `CPW` shortens the block copy: a job per 131 cycles at the half-row copy (`CPW = 2`), which costs 99 tiles on the PV block (1,547 against 1,448; a smoke build, `work/smoke/`) |
| 4 | the DSP projection (`dsp/proj.v`; `tb/check_proj.py`, 15 cases; `tb/check_gemm.py`, 9) | done 2026-11-10: 2,087 tiles, 166.9 MHz with the lane sum as a registered binary tree (the serial sum of 8 chain results built at 79.1 MHz); 1,112 cycles for the GEMM, 2,138 from start to the last Y row. The DPE projection: 10 tiles, 450.6 MHz, 1,289 cycles for the 128 rows |
| 5 | the hybrid head's glue `dpe_proj` (rtl `gemm_top` between two transposers; `tb/check_dpe_proj.py`, 18 cases against rtl/oracle) | done 2026-11-10: a row per 10 cycles, 38 cycles through (39 at V = 2); 1 crossbar at BERT-Tiny, 2 at DeiT-T; never built alone, its cost is the head's |
| 6 | the attention core `attn_core`, shared by both heads (`tb/check_core.py`, 49 cases) | done 2026-11-10: at BERT-Tiny 3,760 cycles at `NL = 1` with a row of Q, K and V per 10 cycles, 3,562 at `NL = 0` with a row per 8; it sets its PV DIMM's copy width by rule (the half-row copy only at 16 key blocks and `NL = 1`); never built alone |
| 7 | the two heads, `hybrid_attention` and `dsp_attention` (`tb/check_attention.py`: 32 hybrid cases, 30 DSP since 2026-11-14) | done 2026-11-10 at BERT-Tiny: hybrid 4,648 tiles, 120.4 MHz, 3,791 cycles; DSP-based 9,957 tiles, 112.7 MHz, 5,700 cycles; DPE-based 20,164 tiles, 116.0 MHz, 3,920; the six shapes in Results (step 8) |
| 8 | the other five shapes for every block and variant; the DPE head rows import the stage-1 builds (seed 11) | the heads: done 2026-11-11 at all six shapes, seed 11 (the user's choice: one seed, heads only), the DPE rows imported from the stage-1 DSE sweep; the projection and DIMM blocks at the other shapes: open |
| 9 | the three heads with output projection: the DSP-only head, and the DPE-based and Hybrid heads at six crossbars, each at six $d_{model}$ and $n$ = 128 to 2048 (`exp.md` sections 3 to 10) | done 2026-11-20: 78 points, three seeds each at $n = 2048$; results in `exp.md` section 10, `results/attention_sweep.csv` and the page `results/dpe_vs_dsp.html` |
| 10 | the full-precision RTL of the DSP-only and the Hybrid head (`dsp/full_precision/`, `hybrid/full_precision/`; `exp.md` D40) | RTL, references and checks done 2026-11-24 (each kernel, the core and the two heads at $d_{model}$ 128, $n$ 128 match the integer model of `precision_bounds.py`); the 6 builds of 2026-11-25 are valid (ADP 1.4 to 2.5 times today's; `dsp/full_precision/PLAN.md` section 10) |
| 11 | the accuracy of the 5 head implementations against a float64 attention (`accuracy.py`, `tb/test_accuracy.py`; `exp.md` D41, D43) | the flow of D43 (2026-11-27: the ACAM in its real form, the same 8-bit inputs, calibration, SQNR): on the real weights and inputs of the 6 source models (D45, 2026-11-28: head 0 of layer 0, $n$ to 2048 with joined inputs above the native length, 8 runs, crossbars $128 \times 64$ and $512 \times 256$), the errors of `dpe`, `dsp-draft` and `hybrid-draft` are within a factor of 2 at 27 of 28 shapes at $128 \times 64$ and 21 of 28 at $512 \times 256$; page `results/accuracy.html` (D44) |
| 12 | the ACAM EXP as decision trees of BERT-Large (`acam_dt.py`, `tb/test_acam_dt.py`; `exp.md` D42; the data `params.txt` and the archive of layer 0, matmul1, are not in git: `local/dsp_study/`) | done 2026-11-25: 128 ACAM rows (Gray code); within 1 LSB of the ideal 8-bit code, largest error 0.90 LSB of $e^x$ (ideal 0.50), RMS 0.20 LSB (ideal 0.20) |
| — | 2026-11-10: the study moved from `work/dsp_study/` into this folder (in git since 2026-11-21) | every checker has since been run from here, and every hybrid and DSP circuit of the table below was built here except the three imported softmax builds the CSV's `note` column names; the DPE rows' VTR records are imported (`scripts/import_runs.py`), their cycles re-run here |

## Results

`results/results.csv` is generated from the run records (`run.py table --csv dsp_study/results/results.csv`): one row
per variant and block, each number with the run folder it came from; it also holds the softmax alone at three more
shapes. These tables are of the heads with no output projection (step 8); the sweep with output projection is in
`exp.md` section 10. At BERT-Tiny, VTR seed 11:

| block | variant | crossbars | DSPs | CLB | mem | tiles | Fmax MHz | cycles | µs |
|---|---|---|---|---|---|---|---|---|---|
| proj | DPE | 1 | 0 | 4 | 0 | 10 | 450.6 | 1,289 | 2.86 |
| proj | DSP | 0 | 256 | 831 | 116 | 2,087 | 166.9 | 2,138 | 12.81 |
| dimm_qk | DPE | 66 | 0 | 6,830 | 75 | 7,376 | 110.4 | 190 | 1.72 |
| dimm_qk | DSP | 0 | 128 | 837 | 96 | 1,541 | 191.2 | 144 | 0.75 |
| dimm_pv | DPE | 129 | 0 | 8,913 | 224 | 10,135 | 172.6 | 110 | 0.64 |
| dimm_pv | DSP | 0 | 128 | 792 | 72 | 1,448 | 218.5 | 144 | 0.66 |
| nl exp | DPE | 1 | 0 | 234 | 0 | 240 | 311.0 | 37 | 0.12 |
| nl exp | DSP | 0 | 0 | 102 | 0 | 102 | 238.5 | 9 | 0.04 |
| nl log | DPE | 1 | 0 | 234 | 0 | 240 | 311.0 | 37 | 0.12 |
| nl log | DSP | 0 | 0 | 12 | 0 | 12 | 541.9 | 9 | 0.02 |
| softmax | DPE | 20 | 0 | 3,061 | 138 | 3,457 | 128.5 | 1,398 | 10.88 |
| softmax | DSP | 0 | 33 | 425 | 21 | 599 | 123.9 | 1,483 | 11.97 |
| attention | DPE | 218 | 0 | 17,998 | 429 | 20,164 | 116.0 | 3,920 | 33.81 |
| attention | DSP | 0 | 1,057 | 4,531 | 599 | 9,957 | 112.7 | 5,700 | 50.60 |

Tiles $= \mathrm{CLB} + 6 \cdot \mathrm{crossbars} + 4 \cdot \mathrm{DSPs} + 2 \cdot \mathrm{mem}$ (the crossbar tile
is 2 × 3 at 128×64, the DSP tile 1 × 4, the memory tile 1 × 2); µs $=$ cycles $/$ Fmax. The head as area × delay,
tiles × µs: DPE-based 681,686, DSP-based 503,789, so 1.35× the DSP-based head's. (The Hybrid head of that time is not
in these tables: the Hybrid head changed on 2026-11-16, `exp.md` D16.)

The three heads at the six head shapes, VTR seed 11 (ADP vs DSP: the row's tiles × µs over the DSP-based head's at the
same shape):

| head $(n, d_{model}, d)$ | variant | crossbars | DSPs | CLB | mem | tiles | Fmax MHz | cycles | µs | ADP vs DSP |
|---|---|---|---|---|---|---|---|---|---|---|
| BERT-Tiny (128, 128, 64) | DPE | 218 | 0 | 17,998 | 429 | 20,164 | 116.0 | 3,920 | 33.81 | 1.35× |
| BERT-Tiny (128, 128, 64) | DSP | 0 | 1,057 | 4,531 | 599 | 9,957 | 112.7 | 5,700 | 50.60 | 1× |
| BERT-base (128, 768, 64) | DPE | 233 | 0 | 18,204 | 429 | 20,460 | 85.3 | 3,930 | 46.05 | 0.26× |
| BERT-base (128, 768, 64) | DSP | 0 | 4,897 | 17,241 | 2,140 | 41,109 | 65.9 | 5,703 | 86.51 | 1× |
| DeiT-T (256, 192, 64) | DPE | 221 | 0 | 18,158 | 436 | 20,356 | 117.1 | 12,545 | 107.16 | 1.33× |
| DeiT-T (256, 192, 64) | DSP | 0 | 1,441 | 5,825 | 721 | 13,031 | 118.2 | 14,869 | 125.80 | 1× |
| ViT-B/16 (256, 768, 64) | DPE | 233 | 0 | 18,228 | 428 | 20,482 | 105.3 | 12,554 | 119.20 | 0.29× |
| ViT-B/16 (256, 768, 64) | DSP | 0 | 4,897 | 17,245 | 2,121 | 41,075 | 73.1 | 14,871 | 203.42 | 1× |
| JetFormer-150P (32, 64, 32) | DPE | 114 | 0 | 9,598 | 163 | 10,608 | 118.3 | 796 | 6.73 | 1.70× |
| JetFormer-150P (32, 64, 32) | DSP | 0 | 529 | 2,376 | 422 | 5,336 | 121.7 | 957 | 7.86 | 1× |
| JetFormer-JetClass (128, 128, 16) | DPE | 62 | 0 | 5,556 | 77 | 6,082 | 115.1 | 3,919 | 34.06 | 0.73× |
| JetFormer-JetClass (128, 128, 16) | DSP | 0 | 841 | 3,197 | 546 | 7,653 | 120.0 | 4,440 | 36.99 | 1× |

What the numbers rest on:

- **Cycles.** DPE: the legacy simulator's cycle-exact models. Hybrid and DSP: iverilog, every output word checked;
  a head's count is start to done for one pass over the tokens, the weights preloaded and the tokens streamed in from
  start. The DSP-based head is the slowest because its projection finishes all rows before the first one leaves
  (the tile-outer GEMM): its first softmax run starts at cycle 2,732 against 741 in the hybrid head (the Hybrid head of 2026-11-16).
- **Imported builds.** The DPE head rows (all six shapes) and the DPE PV DIMM row are stage-1 builds (seed 11, the DSE
  arch without DSP columns), imported rather than rebuilt: the same RTL module for module and the same parameters, and
  the QK DIMM built on both arches has identical resources with Fmax 111.9 against 110.4 MHz. The stage-1 sweep also
  built seeds 13 and 17 of every DPE head; they are not in the table.
- **One seed.** Fmax is a single place-and-route run (the user's choice for the heads, 2026-11-11). The DPE head's
  three stage-1 seeds spread up to 38 % (BERT-base 75.9, 85.3, 105.0 MHz). Two builds of structurally identical
  hardware, from RTL text that differed only outside the elaborated design, gave 138.1 and 120.4 MHz for the hybrid
  head of 2026-11-10 (3,013 and 3,010 CLBs; that head does not exist now), 135.7 and 112.7 MHz for the DSP-based head (4,533 and 4,531 CLBs) and 210.7 and
  218.5 MHz for the DSP PV DIMM; the QK DIMM came out bit-identical. The table carries the second build of each, that
  of the final text. Read Fmax differences of up to 20 % between rows as inside one seed's spread; stage 1 used the
  mean of three seeds.
