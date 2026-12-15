#!/usr/bin/env python3
"""testSchedule.py — schedule.py's Schedule (the streamed hand-off).

Checks:
- without first_out and tail (and with both set to the latency), every start and finish equals the head prototype's
  list schedule (2026-10-30, copied here as the reference: stage by stage, a unit starts an interval after the stage's
  previous unit and once every unit it needs has finished) on 300 seeded random workloads (1-5 stages, 0-11 units,
  latency 0-29, interval 0-11, each unit needing random units of earlier stages);
- the hand-off by hand: a consumer held by its own interval and one held by the producer's last unit plus its tail,
  with their critical paths and busy cycles; store-and-forward on the first pair is 7 cycles later;
- on 300 random streaming workloads: every start and finish equals its rule; the path sums to T, with no negative part;
  no unit starts or finishes later than under store-and-forward; reversed and shuffled stage lists give the same times;
  busy lies in [latency, T] for a stage with units and is 0 without;
- a buffer credit by hand (the producer waits for the consumer two units back), with either stage listed first;
- real kernels: one GEMM stage of n units takes Kernel.cycles(n) (n = 1, 2, 7); the energy is the kernels' own and a
  Delay adds none;
- degenerate workloads: no stage, a stage of zero units, zero latency and interval;
- the errors: a cycle, a unit that needs itself, an unknown stage, a unit out of range (its count, -1), two stages of one
  name, a stage named total, first_out or tail above the latency or below 0, a negative latency, interval or unit count.
Run: python3 sim/tests/testSchedule.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True                                     # no __pycache__ beside schedule.py
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]                             # the repository root: imports are package paths
from sim.core import Core  # noqa: E402
from sim.kernel import GEMM  # noqa: E402
from sim.schedule import Delay, Schedule, Stage  # noqa: E402


class Toy:
    """a kernel with timing and an energy per unit only"""

    def __init__(self, latency, interval, first_out=None, tail=None, pj=0.0):
        self.latency, self.interval, self.pj = latency, interval, pj
        if first_out is not None:
            self.first_out = first_out
        if tail is not None:
            self.tail = tail

    def energy_pj(self, n):
        return {"total": n * self.pj}


def reference(stages):
    """the head prototype's list schedule (2026-10-30): store-and-forward, the stages in a dependency order"""
    start, finish = {}, {}
    for s in stages:
        starts, ends, prev = [], [], None
        for u in range(s.units):
            t = 0 if prev is None else prev + s.kernel.interval
            for d, v in s.needs(u):
                t = max(t, finish[d][v])
            prev = t
            starts.append(t)
            ends.append(t + s.kernel.latency)
        start[s.name], finish[s.name] = starts, ends
    return start, finish


def randomSpec(rng):
    """1-5 stages; each unit needs a random unit of some of the earlier stages"""
    spec = []
    for i in range(rng.randint(1, 5)):
        latency, interval, units = rng.randint(0, 29), rng.randint(0, 11), rng.randint(0, 11)
        table = [[(f"s{j}", rng.randrange(spec[j]["units"])) for j in range(i)
                  if spec[j]["units"] and rng.random() < 0.5] for _ in range(units)]
        spec.append(dict(name=f"s{i}", latency=latency, interval=interval, units=units, table=table,
                         first_out=rng.randint(0, latency), tail=rng.randint(0, latency)))
    return spec


def build(spec, handoff):
    """handoff: None (the kernel does not say), "latency" (both = the latency) or "random" (the spec's)"""
    stages = []
    for s in spec:
        if handoff is None:
            k = Toy(s["latency"], s["interval"])
        elif handoff == "latency":
            k = Toy(s["latency"], s["interval"], s["latency"], s["latency"])
        else:
            k = Toy(s["latency"], s["interval"], s["first_out"], s["tail"])
        stages.append(Stage(s["name"], k, s["units"], lambda u, t=s["table"]: t[u]))
    return stages


def testDefault() -> int:
    rng = random.Random(11)
    for _ in range(300):
        spec = randomSpec(rng)
        start, finish = reference(build(spec, None))
        for handoff in (None, "latency"):
            s = Schedule(build(spec, handoff))
            assert s.start == start and s.finish == finish, (spec, handoff)
    return 300


def testHandOff() -> int:
    p = Toy(10, 4, first_out=3)
    s = Schedule([Stage("p", p, 3), Stage("c", Toy(8, 5, tail=2), 3, lambda u: [("p", u)])])   # held by its interval
    assert s.start == {"p": [0, 4, 8], "c": [3, 8, 13]} and s.finish == {"p": [10, 14, 18], "c": [12, 16, 21]}
    assert s.T == 21 and s.path == {"p": 3, "c": 18} and s.busy == {"p": 18, "c": 18}
    saf = Schedule([Stage("p", Toy(10, 4), 3), Stage("c", Toy(8, 5), 3, lambda u: [("p", u)])])
    assert saf.start["c"] == [10, 15, 20] and saf.T == 28 and saf.path == {"p": 10, "c": 18}
    s = Schedule([Stage("p", p, 3), Stage("c", Toy(4, 1, tail=3), 3, lambda u: [("p", u)])])  # held by p plus its tail
    assert s.start["c"] == [3, 7, 11] and s.finish["c"] == [13, 17, 21]
    assert s.T == 21 and s.path == {"p": 18, "c": 3} and s.busy == {"p": 18, "c": 18}
    return 3


def testInvariants() -> int:
    rng = random.Random(13)
    for _ in range(300):
        spec = randomSpec(rng)
        stages = build(spec, "random")
        s = Schedule(stages)
        for name, st in s.stages.items():
            me = s.timing[name]
            for u in range(st.units):
                deps = st.needs(u)
                starts = ([s.start[name][u - 1] + me.interval] if u else [0]) + \
                         [s.start[d][v] + s.timing[d].first_out for d, v in deps]
                finishes = [s.start[name][u] + me.latency] + [s.finish[d][v] + me.tail for d, v in deps]
                assert s.start[name][u] == max(starts) and s.finish[name][u] == max(finishes), (spec, name, u)
        path, busy = s.path, s.busy
        assert set(path) == set(s.stages) and sum(path.values()) == s.T and all(c >= 0 for c in path.values()), spec
        for name, st in s.stages.items():
            assert (s.timing[name].latency <= busy[name] <= s.T) if st.units else busy[name] == 0, (spec, name)
        saf = Schedule(build(spec, None))
        for name in s.stages:
            assert all(a <= b for a, b in zip(s.start[name], saf.start[name])), (spec, name)
            assert all(a <= b for a, b in zip(s.finish[name], saf.finish[name])), (spec, name)
        for order in (stages[::-1], rng.sample(stages, len(stages))):
            o = Schedule(order)
            assert o.start == s.start and o.finish == s.finish, spec
    return 300


def testCredit() -> int:
    p = Stage("p", Toy(2, 1), 4, lambda u: [("c", u - 2)] if u >= 2 else [])   # a buffer of 2: waits for c two back
    c = Stage("c", Toy(5, 5), 4, lambda u: [("p", u)])
    for stages in ([p, c], [c, p]):
        s = Schedule(stages)
        assert s.start == {"p": [0, 1, 7, 12], "c": [2, 7, 12, 17]}
        assert s.finish == {"p": [2, 3, 9, 14], "c": [7, 12, 17, 22]}
        assert s.T == 22 and s.path == {"p": 2, "c": 20}
    free = Schedule([Stage("p", Toy(2, 1), 4), c])
    assert free.start["p"] == [0, 1, 2, 3] and free.T == 22                  # the credit holds p back, not T
    return 2


def testKernels() -> int:
    core = Core("nl_dpe", rows=128, cols=64)
    g = GEMM(core, 512, 128)
    for n in (1, 2, 7):
        s = Schedule([Stage("g", g, n)])
        assert s.T == g.cycles(n) and s.path == {"g": s.T} and s.busy == {"g": s.T}, n
        assert s.energy_pj == {"g": g.energy_pj(n)["total"], "total": g.energy_pj(n)["total"]}, n
    d = Delay(40)
    s = Schedule([Stage("g", g, 3), Stage("e", d, 2, lambda r: [("g", 2)])])
    assert d.interval == 40 and Delay(40, 1).interval == 1
    assert s.start["e"] == [g.cycles(3), g.cycles(3) + 40] and s.T == g.cycles(3) + 80
    assert s.energy_pj == {"g": g.energy_pj(3)["total"], "e": 0.0, "total": g.energy_pj(3)["total"]}
    return 4


def testDegenerate() -> int:
    s = Schedule([])
    assert s.T == 0 and s.path == {} and s.busy == {} and s.energy_pj == {"total": 0.0}
    s = Schedule([Stage("a", Toy(7, 3, pj=1.5), 0), Stage("b", Toy(5, 2, pj=2.0), 1)])
    assert s.start == {"a": [], "b": [0]} and s.T == 5 and s.path == {"a": 0, "b": 5} and s.busy == {"a": 0, "b": 5}
    assert s.energy_pj == {"a": 0.0, "b": 2.0, "total": 2.0}
    s = Schedule([Stage("z", Toy(0, 0), 5)])
    assert s.finish == {"z": [0] * 5} and s.T == 0 and s.path == {"z": 0} and s.busy == {"z": 0}
    return 3


def expectError(stages, what: str) -> None:
    try:
        Schedule(stages)
    except ValueError as e:
        assert what in str(e), (what, str(e))
        return
    raise AssertionError(f"no ValueError ({what})")


def testErrors() -> int:
    k = Toy(4, 2)
    cases = [
        ("cycle", [Stage("a", k, 1, lambda u: [("b", 0)]), Stage("b", k, 1, lambda u: [("a", 0)])]),
        ("cycle", [Stage("a", k, 2, lambda u: [("a", u)])]),
        ("does not exist", [Stage("a", k, 1, lambda u: [("zz", 0)])]),
        ("does not exist", [Stage("a", k, 1), Stage("b", k, 1, lambda u: [("a", 1)])]),
        ("does not exist", [Stage("a", k, 1), Stage("b", k, 1, lambda u: [("a", -1)])]),
        ("taken", [Stage("a", k, 1), Stage("a", k, 1)]),
        ("taken", [Stage("total", k, 1)]),
        ("first_out", [Stage("a", Toy(4, 2, first_out=5), 1)]),
        ("first_out", [Stage("a", Toy(4, 2, tail=5), 1)]),
        ("first_out", [Stage("a", Toy(4, 2, first_out=-1), 1)]),
        ("first_out", [Stage("a", Toy(4, 2, tail=-1), 1)]),
        ("first_out", [Stage("a", Toy(-1, 2), 1)]),
        ("first_out", [Stage("a", Toy(4, -1), 1)]),
        ("first_out", [Stage("a", k, -1)]),
    ]
    for what, stages in cases:
        expectError(stages, what)
    return len(cases)


def main() -> int:
    n = testDefault()
    print(f"  default    PASS  ({n} random workloads: without first_out and tail, and with both = the latency, every "
          "time equals the head prototype's list schedule)")
    n = testHandOff()
    print(f"  hand-off   PASS  ({n} pairs by hand: held by the interval (T 21, store-and-forward 28), held by the "
          "producer plus the tail (T 21); their paths and busy cycles)")
    n = testInvariants()
    print(f"  invariants PASS  ({n} random streaming workloads: the rule, path = T, never later than store-and-forward, "
          "any stage order, busy within [latency, T])")
    n = testCredit()
    print(f"  credit     PASS  ({n} stage orders: a buffer of 2 by hand; it holds the producer back, not T)")
    n = testKernels()
    print(f"  kernels    PASS  ({n} checks: one GEMM stage takes Kernel.cycles(n); the kernels' energy, none for a Delay)")
    n = testDegenerate()
    print(f"  degenerate PASS  ({n} workloads: none, zero units, zero latency and interval)")
    n = testErrors()
    print(f"  errors     PASS  ({n} bad workloads raise ValueError)")
    print("schedule: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
