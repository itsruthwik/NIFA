# Testbench of dpe/rtl/nldpe.v under Verilator:  make -C dpe/tb test  [PASSES=500] [SEED=1]
# Builds one model per configuration (warnings are errors), runs every mode on each. Output in work/dpe_tb.

HERE := $(dir $(abspath $(firstword $(MAKEFILE_LIST))))
W    := $(abspath $(HERE)../../work/dpe_tb)
RTL  := $(abspath $(HERE)../rtl/nldpe.v)

# Verilator 5.038 from Nix; it runs without the shell's LD_LIBRARY_PATH, which clashes with its glibc.
VERILATOR ?= /nix/store/mq6s70c0hwdpjr14r7i5prw405g0affb-verilator-5.038/bin/verilator
PASSES    ?= 500
SEED      ?= 1

# configuration: R C P ROWS_USED COLS_USED
CONFIGS          := full_64x64_p8 extent_16x40_p8 p4_64x64
full_64x64_p8    := 64 64 8 64 64
extent_16x40_p8  := 16 40 8 11 25
p4_64x64         := 64 64 4 50 64
MODES            := REGULAR ACTIVATION EXP LOG

.PHONY: test clean

test: $(foreach c,$(CONFIGS),$(W)/$(c)/Vdpe)
	@fail=0; for c in $(CONFIGS); do for m in $(MODES); do \
	  $(W)/$$c/Vdpe $$m $(PASSES) $(SEED) +verilator+rand+reset+2 +verilator+seed+$(SEED) || fail=1; \
	done; done; \
	if [ $$fail = 0 ]; then echo "dpe tb: ALL PASS"; else echo "dpe tb: FAILED"; exit 1; fi

$(W)/%/Vdpe: $(HERE)tb_dpe.cpp $(HERE)golden.h $(RTL) $(HERE)Makefile
	@mkdir -p $(W)/$*
	@set -- $($*); env -u LD_LIBRARY_PATH $(VERILATOR) --cc --exe --build -j 0 --top-module dpe --public-flat-rw \
	  --x-initial unique --x-assign unique -Mdir $(W)/$* \
	  -GKERNEL_WIDTH=$$1 -GNUM_COLS=$$2 -GPRECISION=$$3 -GROWS_USED=$$4 -GCOLS_USED=$$5 \
	  -CFLAGS "-O1 -DTB_R=$$1 -DTB_C=$$2 -DTB_P=$$3 -DTB_RU=$$4 -DTB_CU=$$5" \
	  $(HERE)tb_dpe.cpp $(RTL) > $(W)/$*.log 2>&1 || { cat $(W)/$*.log; exit 1; }

clean:
	rm -rf $(W)
