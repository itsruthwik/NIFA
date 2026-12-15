#!/usr/bin/env python3
"""f2_check.py — the model's tests (core/model/tests/, core/model/simulator.md §7). Python only, no RTL run.

  core         testCore.py               records, stages, engine: hand-computed chain, determinism, composition, errors
  trace        testTrace.py              the traced times: every time carries the chain of waits that set it
  crossbar     testCrossbar.py           the crossbar's values vs the v2 crossbar corpora, the pass rule's closed form
                                         (core/spec/xbar.md, the bit-plane pass of 2026-10-22)
  gemm         testGemm.py               gemm_top's values vs the v2 GEMM corpora, rtl/spec/gemm.md's closed form, the
                                         RTL structure
  area         testArea.py               the crossbar tile: the row-parallel rule at its edges, the 9 tiles, the legacy table
  dimm         testDimmTile.py           GATE 1, spec §5's closed form, the spec rules, the memories (spec §6 vs Yosys)
  softmax      testSoftmaxOnline.py      GATE 1, spec §5's core recurrence, the spec rules
  accumulator  testSoftmaxAccumulator.py GATE 1, spec §5's job rules, the spec rules
  head         testAttentionHead.py      GATE 1 on heads, the att_ctrl rules, the DSE builds' domain
The crossbar and GEMM corpora are written on first use into work/corpus/ by the v2 generators in rtl/tb/.
Outputs: work/f2/<tag>/<test>.log, summary.txt. Exit 1 on any failure.
Usage: python3 core/model/f2_check.py [--tag T]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TESTS = (("core", "testCore"), ("trace", "testTrace"), ("crossbar", "testCrossbar"), ("gemm", "testGemm"),
         ("area", "testArea"), ("dimm", "testDimmTile"), ("softmax", "testSoftmaxOnline"),
         ("accumulator", "testSoftmaxAccumulator"), ("head", "testAttentionHead"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
    a = ap.parse_args()
    out = ROOT / "work" / "f2" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "work" / "tmp").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(ROOT / "work" / "tmp"))
    lines, fails = [], []

    def say(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    say(f"model tests {a.tag}")
    t0 = time.time()
    for name, script in TESTS:
        log = out / f"{name}.log"
        t1 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.run([sys.executable, str(HERE / "tests" / f"{script}.py")], cwd=ROOT, env=env, stdout=fh,
                                stderr=subprocess.STDOUT, timeout=3600).returncode
        text = log.read_text(errors="replace")
        say(f"[{name}] {'PASS' if rc == 0 else 'FAIL'} {time.time() - t1:6.1f}s  [{log.relative_to(ROOT)}]")
        for ln in text.splitlines()[1:]:
            if ln.startswith("  "):
                say("  " + ln.strip())
        if rc != 0:
            fails.append(name)
            say("  " + next((ln.strip() for ln in reversed(text.splitlines()) if ln.strip()), ""))
    say(f"model tests: {'ALL PASS' if not fails else 'FAIL: ' + ', '.join(fails)} ({time.time() - t0:.0f}s)")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
