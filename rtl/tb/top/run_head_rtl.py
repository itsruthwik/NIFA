#!/usr/bin/env python3
"""run_head_rtl.py — gate H of `att_head` (rtl/spec/top.md §8) through the shared runner rtl/tools/rtl_gate2.py. The
testbench also reports the O8 values, gaps inside windows, x_rdy at every burst start, done at the model's cycle and
the word counts.

Usage: python3 rtl/tb/top/run_head_rtl.py --stimuli DIR [--only SUBSTR] [--jobs N] [--work DIR] [--recheck]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root: imports are package paths
from rtl.tools.rtl_gate2 import main  # noqa: E402

RTL = [ROOT / "core/rtl/dpe_nldpe.v", ROOT / "rtl/sim/att_fifo.v", ROOT / "rtl/sim/gemm_top.v",
       ROOT / "rtl/sim/dimm_tile_top.v", ROOT / "rtl/sim/softmax_online_top.v",
       ROOT / "rtl/sim/softmax_online_acc.v", ROOT / "rtl/sim/att_ctrl.v", ROOT / "rtl/sim/att_head.v"]

if __name__ == "__main__":
    sys.exit(main(tb=HERE / "tb_att_head.v", rtl=RTL, top="tb_att_head", pass_mark="[tb_head] PASS",
                  name="run_head_rtl"))
