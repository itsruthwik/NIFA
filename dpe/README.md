# dpe — the NL-DPE block

The hard block: an R x C crossbar with an ACAM output stage (module `dpe`), one bit plane per cycle.

| folder | holds |
|---|---|
| `rtl/` | `nldpe.v`, the behavioral model; `nldpe_blackbox.v`, the port list for VTR |
| `spec/` | `xbar.md`, the specification |
| `tb/` | the Verilator testbench: `tb_dpe.cpp` (stimulus, expected outputs, checks), `Makefile` |

```bash
make -C dpe/tb test
```

The block's cost model is `nldpe.py`, with its numbers as constants in the file; the architectures with the block are in `vtr/`.
