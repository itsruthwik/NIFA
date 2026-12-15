#!/usr/bin/env python3
"""run_acc_rtl.py — GATE 2 of `softmax_online_acc` (rtl/spec/softmax_acc.md §8) through the shared runner
rtl/tools/rtl_gate2.py. The testbench also reports the E9 planes, gaps inside windows, run_done against the model's cycle,
the plane and credit counts, the FIFO probe and every crossbar's err flag.

Usage: python3 rtl/tb/softmax/run_acc_rtl.py --stimuli DIR [--only SUBSTR] [--jobs N] [--work DIR] [--recheck]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the repository root: imports are package paths
from rtl.tools.rtl_gate2 import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(tb=HERE / "tb_softmax_online_acc.v",
                  rtl=[ROOT / "core/rtl/dpe_nldpe.v", ROOT / "rtl/sim/att_fifo.v",
                       ROOT / "rtl/sim/softmax_online_acc.v"],
                  top="tb_softmax_online_acc", pass_mark="[tb_acc] PASS", name="run_acc_rtl"))
