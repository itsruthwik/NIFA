# The testbench of the `dpe` block (dpe/rtl/nldpe.v) under Verilator: make -C dpe/tb test
#   test   lint, every case, the random runs, every mutant (must fail), then the coverage report; nonzero on any failure
#   lint | cases | random | mutants | cov | clean
# Knobs: RANDOM_PASSES (passes per random run), SEED, VERILATOR (the Verilator binary), JOBS.
# Everything built or written goes under work/dpe_tb.
HERE     := $(dir $(abspath $(firstword $(MAKEFILE_LIST))))
W        := $(abspath $(HERE)../../work/dpe_tb)
RTL      := $(abspath $(HERE)../rtl/nldpe.v)
# Verilator 5.038 from the Nix store; its glibc conflicts with the shell's LD_LIBRARY_PATH, so it runs without it
# (the binaries it builds run with the normal environment).
VERILATOR ?= /nix/store/mq6s70c0hwdpjr14r7i5prw405g0affb-verilator-5.038/bin/verilator
VL        := env -u LD_LIBRARY_PATH $(VERILATOR)
VLCOV     := env -u LD_LIBRARY_PATH $(dir $(VERILATOR))verilator_coverage
JOBS          ?= $(shell nproc)
SEED          ?= 1
RANDOM_PASSES ?= 2000
RESET_SEEDS   := 1 2          # each fixed case runs twice with random initial register values: the 2-state model must not depend on them

# name: R C P ROWS_USED COLS_USED; the one place the sizes are defined
CONFIGS := 64x64_p8 16x40_p8_extent 64x64_p4
CFG_64x64_p8        := 64 64 8 64 64
CFG_16x40_p8_extent := 16 40 8 11 25
CFG_64x64_p4        := 64 64 4 50 64
MODES   := REGULAR ACTIVATION EXP LOG
MUTANTS := $(shell awk '$$1 == "mutant" { print $$2 }' $(HERE)mutants.txt)

# $(call verilate,config,rtl file,build dir)
define verilate
$(VL) --cc --exe --build -j 4 --top-module dpe --public-flat-rw --coverage-line --x-initial unique --x-assign unique \
  -Wno-fatal -Mdir $(3) \
  -GKERNEL_WIDTH=$(word 1,$(CFG_$(1))) -GNUM_COLS=$(word 2,$(CFG_$(1))) -GPRECISION=$(word 3,$(CFG_$(1))) \
  -GROWS_USED=$(word 4,$(CFG_$(1))) -GCOLS_USED=$(word 5,$(CFG_$(1))) \
  -CFLAGS "-O1 -DTB_R=$(word 1,$(CFG_$(1))) -DTB_C=$(word 2,$(CFG_$(1))) -DTB_P=$(word 3,$(CFG_$(1))) -DTB_RU=$(word 4,$(CFG_$(1))) -DTB_CU=$(word 5,$(CFG_$(1)))" \
  $(HERE)tb_dpe.cpp $(2) > $(3).log 2>&1 || { cat $(3).log; exit 1; }
endef

# $(call run,binary,name,flags,reset seeds)
define run
for s in $(4); do $(1) --name $(2)_s$$s --out $(W)/run/$(2)_s$$s $(3) +verilator+rand+reset+2 +verilator+seed+$$s || exit 1; done
endef

RUN_DEPS := $(HERE)tb_dpe.cpp $(HERE)golden.h

define BUILD_RULE
$(W)/obj/$(1)/Vdpe: $(RUN_DEPS) $(RTL)
	@mkdir -p $(W)/obj
	@$$(call verilate,$(1),$(RTL),$(W)/obj/$(1))
endef
define RUN_RULES
$(W)/run/$(1)_$(2).ok: $(W)/obj/$(1)/Vdpe
	@mkdir -p $(W)/run
	@$$(call run,$(W)/obj/$(1)/Vdpe,$(1)_$(2),--mode $(2) --offers fixed --seed $(SEED),$(RESET_SEEDS))
	@touch $$@
$(W)/run/rand_$(1)_$(2).ok: $(W)/obj/$(1)/Vdpe
	@mkdir -p $(W)/run
	@$$(call run,$(W)/obj/$(1)/Vdpe,rand_$(1)_$(2),--mode $(2) --offers random --passes $(RANDOM_PASSES) --seed $(SEED),$(firstword $(RESET_SEEDS)))
	@touch $$@
endef
$(foreach c,$(CONFIGS),$(eval $(call BUILD_RULE,$(c))))
$(foreach c,$(CONFIGS),$(foreach m,$(MODES),$(eval $(call RUN_RULES,$(c),$(m)))))

CASES  := $(foreach c,$(CONFIGS),$(foreach m,$(MODES),$(W)/run/$(c)_$(m).ok))
RANDOM := $(foreach c,$(CONFIGS),$(foreach m,$(MODES),$(W)/run/rand_$(c)_$(m).ok))

# A mutant is a copy of the RTL with one planted fault, built for the config of its case; the case must fail.
define MUTANT_RULES
$(W)/mutants/$(1)/nldpe.v: $(HERE)mutants.txt $(HERE)mutate.awk $(RTL)
	@mkdir -p $(W)/mutants/$(1)
	@awk -v label=$(1) -f $(HERE)mutate.awk $(HERE)mutants.txt $(RTL) > $$@
$(W)/mutants/$(1)/obj/Vdpe: $(W)/mutants/$(1)/nldpe.v $(RUN_DEPS)
	@$$(call verilate,$(2),$(W)/mutants/$(1)/nldpe.v,$(W)/mutants/$(1)/obj)
$(W)/run/mutant_$(1).ok: $(W)/mutants/$(1)/obj/Vdpe
	@mkdir -p $(W)/run
	@if $$< --name $(1) --out $(W)/run/mutant_$(1) --mode $(3) --offers fixed --seed $(SEED) > $(W)/run/mutant_$(1).log; \
	 then echo "mutant $(1): MISSED by $(2)_$(3)"; exit 1; \
	 else echo "mutant $(1): caught by $(2)_$(3): $$$$(sed -n 1p $(W)/run/mutant_$(1).log)"; touch $$@; fi
endef
mutant_config = $(shell awk -v l=$(1) '$$2 == l { print $$3 }' $(HERE)mutants.txt)
mutant_mode   = $(shell awk -v l=$(1) '$$2 == l { print $$4 }' $(HERE)mutants.txt)
$(foreach u,$(MUTANTS),$(eval $(call MUTANT_RULES,$(u),$(call mutant_config,$(u)),$(call mutant_mode,$(u)))))
MUTANT_RUNS := $(foreach u,$(MUTANTS),$(W)/run/mutant_$(u).ok)

.PHONY: test lint cases random mutants cov clean
cases: $(CASES)
random: $(RANDOM)
mutants: $(MUTANT_RUNS)

# The lint gate: -Wall on every configuration, with the waivers of lint.vlt (each one says why it is intended).
lint:
	@$(foreach c,$(CONFIGS),$(VL) --lint-only -Wall --top-module dpe -GKERNEL_WIDTH=$(word 1,$(CFG_$(c))) \
	  -GNUM_COLS=$(word 2,$(CFG_$(c))) -GPRECISION=$(word 3,$(CFG_$(c))) -GROWS_USED=$(word 4,$(CFG_$(c))) \
	  -GCOLS_USED=$(word 5,$(CFG_$(c))) $(HERE)lint.vlt $(RTL) || exit 1;) echo "lint: clean ($(words $(CONFIGS)) configurations)"

# Line and branch coverage of nldpe.v per configuration (point numbers differ between sizes, so no merge across them):
# a report, not a gate. The uncovered lines are listed by their line number in nldpe.v.
cov:
	@$(foreach c,$(CONFIGS),echo "coverage $(c): $$($(VLCOV) --annotate $(W)/cov/$(c) --annotate-min 1 \
	  $(W)/run/$(c)_*.cov $(W)/run/rand_$(c)_*.cov | grep -i 'total coverage'); uncovered lines: \
	  $$(grep -n '^%000000' $(W)/cov/$(c)/nldpe.v | cut -d: -f1 | tr '\n' ' ')";)

# The runs are redone every time (the builds are kept while their sources are unchanged).
test:
	@$(RM) -r $(W)/run
	@$(MAKE) --no-print-directory -k -j$(JOBS) lint cases random mutants; st=$$?; \
	  $(MAKE) --no-print-directory cov || true; \
	  if [ $$st -eq 0 ]; then echo "dpe tb: ALL PASS ($(words $(CASES)) cases x $(words $(RESET_SEEDS)) reset seeds, $(words $(RANDOM)) random runs of $(RANDOM_PASSES) passes, $(words $(MUTANT_RUNS)) mutants caught, lint clean)"; \
	  else echo "dpe tb: FAILED"; exit 1; fi

clean:
	$(RM) -r $(W)
