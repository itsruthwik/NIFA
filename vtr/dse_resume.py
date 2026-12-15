#!/usr/bin/env python3
"""dse_resume.py — the failed and killed stages of the DSE run folders: find them, log them, run them again from the
files already there (user, 2026-10-24: "write a dedicated log and script that capture the killed process and rerun any
failed stage using existing finished files; if the ABC and Parmys results are already available then just perform the
final VPR stage").

Scan (--scan, the default): every run folder under work/vtr/dse/ (any circuit hash, so the folders of a circuit that an
RTL edit has since changed are covered: the driver would open a new folder and synthesize again, this tool reuses the
old one), each stage read from the files alone:
  elab     elab/elab.json: Yosys exit 0 and the checks pass -> OK
  synth    synth.log carries the flow's OK line and synth/<top>.abc.blif exists -> OK; else synth/<top>.parmys.blif
           exists -> "ABC missing" (Parmys done); else "Parmys failed" or "not run"
  seed s   s<seed>/flow.log carries the OK line -> OK (counted or not); "Command terminated by signal N" in vpr.out ->
           killed; "unroutable with a channel width" -> unroutable; another failure line -> failed; an empty flow.log ->
           unfinished (running, or killed together with the driver); no folder -> not run. The seeds are the set
           11 / 13 / 17, then any seed beyond it that has a folder (run for one build: LEDGER 2026-10-26)
A build with several folders: the one whose circuit file is newest is current, the others are superseded (reported,
never rerun). Every killed, failed, unroutable or unfinished stage of a current folder goes to the dedicated
work/dse/dse_failures.log (append-only, one line per new event with its evidence; a rescan adds only new events), and a
"recovered" line follows when a rerun finishes OK.

Rerun (--rerun): the failed stages of the current folders, one process at a time, from the files there:
  seed     VPR on synth/<top>.abc.blif with the driver's command (channel width 300, clock.sdc, the seed), the same
           flow.log line, log line and CSV row as the driver
  ABC      run_vtr_flow.py -start abc -end abc on the Parmys netlist synth/<top>.parmys.blif, then the seeds
  Parmys   the whole synthesis again from the folder's own circuit file (--synth: hours), then the seeds
  elab     never: an elaboration failure is a design problem (fix the RTL)
Unroutable seeds are skipped (VPR is deterministic per seed: the same netlist and seed fail the same way) unless --force.
A seed folder with a live process in it (the driver's VPR) is left alone. Before each start the tool waits for
MemAvailable >= --min-free-gib (default 40 GiB: a 512x256 head's VPR peaks at 17.6 GiB) and, with --after-pid, for that
process (the sweep's driver) to exit. The CSV rows are written with the driver's build_row / write_csv under the folder's
hash; the other rows stay. Events go to work/dse/dse_resume.log and, tagged "(dse_resume)", to the run log.

Usage:
  python3 vtr/dse_resume.py [--scan] [--out DIR] [--failures-log PATH]
  python3 vtr/dse_resume.py --rerun [--only BUILD,...] [--seeds 13,17] [--synth] [--force] [--min-free-gib 40]
                               [--after-pid PID] [--mem-gib 48]
  python3 vtr/dse_resume.py --self-test                     fake tools, no VTR
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root: imports are package paths
from vtr import vtr_dse as D  # noqa: E402

FAILURES = ROOT / "work" / "dse" / "dse_failures.log"
RESUME_LOG = ROOT / "work" / "dse" / "dse_resume.log"
KILLED = re.compile(r"Command terminated by signal (\d+)")
UNROUTABLE = re.compile(r"unroutable with a channel width")
FLOW_FAIL = re.compile(r"\sfailed: ([^\n(]*)\(took")
RERUN_STATES = ("killed", "failed", "unfinished", "not run")


# ---- the folders and their stages ---------------------------------------------------------------------------------------
def folders(out: Path, builds: list | None = None) -> list:
    """Every run folder under `out` as a Build bound to it (dir and hash from the folder, the model's expectations from
    the current design space, or from `builds` when the caller has them), newest circuit file first per build."""
    by_name = {b.name: b for b in (builds if builds is not None else D.all_builds(out))}
    found = []
    for d in sorted(p for p in out.iterdir() if p.is_dir() and "_" in p.name):
        name, h = d.name.rsplit("_", 1)
        if name not in by_name or len(h) != 12 or not (d / f"{by_name[name].top}.v").is_file():
            continue
        b = copy.copy(by_name[name])
        b.dir, b.digest = d, h
        found.append(b)
    found.sort(key=lambda b: (b.name, -b.circuit_path.stat().st_mtime))
    return found


def mark_current(bs: list) -> None:
    seen = set()
    for b in bs:                                         # newest circuit file first within a name
        b.current = b.name not in seen
        seen.add(b.name)


def elab_state(b) -> tuple:
    bad = D.elab_verdict(b)
    e = D._json(b.dir / "elab" / "elab.json")
    if e is None:
        return "not run", ""
    if e.get("rc") != 0:
        return "FAILED", f"Yosys {D._rc_text(e['rc'])}"
    return ("OK", "") if not bad else ("FAILED", "; ".join(bad))


def synth_state(b) -> tuple:
    if D.synth_done(b):
        return "OK", ""
    sd, sl = b.dir / "synth", D._read(b.dir / "synth.log")
    if sd.exists() and busy(sd):
        return "running", "a process in the folder"
    killed = KILLED.search(D._read(sd / "abc0.out") + D._read(sd / "parmys.out"))
    fail = FLOW_FAIL.search(sl)
    why = f"killed (signal {killed.group(1)})" if killed else (fail.group(1).strip() if fail else
                                                             (sl.strip().splitlines()[-1][:80] if sl.strip() else ""))
    if (sd / f"{b.top}.parmys.blif").is_file():
        return "ABC missing", why or "no ABC netlist"
    if sl.strip() or sd.exists():
        return "Parmys failed", why or "no Parmys netlist"
    return "not run", ""


def seed_state(b, s: int) -> tuple:
    sd = b.dir / f"s{s}"
    if not sd.exists():
        return "not run", ""
    fl, vo = D._read(sd / "flow.log"), D._read(sd / "vpr.out")
    if D.FLOW_OK.search(fl):
        r, why = D.seed_result(b, s)
        return ("OK", "") if r is not None and not why else ("OK, not counted", why)
    m = KILLED.search(vo)
    fail = FLOW_FAIL.search(fl)
    if m:
        return "killed", f"signal {m.group(1)}" + (f"; {fail.group(1).strip()}" if fail else "")
    if UNROUTABLE.search(vo):
        return "unroutable", "channel width 300"
    if fail:
        return "failed", fail.group(1).strip()
    return ("running", "a process in the folder") if busy(sd) else ("unfinished", "flow.log empty")


def busy(sd: Path) -> bool:
    """A live process has `sd` as its working directory (the driver's VPR of this seed)."""
    try:
        target = sd.resolve()
    except OSError:
        return False
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if (p / "cwd").resolve() == target:
                    return True
            except (OSError, RuntimeError):
                continue
    return False


def scan(out: Path, builds: list | None = None) -> list:
    """[(build, elab state, synth state, {seed: state})] for every folder, each build marked current or not."""
    bs = folders(out, builds)
    mark_current(bs)
    rows = []
    for b in bs:
        es, ss = elab_state(b), synth_state(b)
        seeds = {s: seed_state(b, s) for s in D.seeds_of(b)} if ss[0] == "OK" else {}
        rows.append((b, es, ss, seeds))
    return rows


def issues(row, driver_alive: bool = False) -> list:
    """The (stage, seed, state, evidence) entries of one folder that are not OK. While the driver is alive, a stage it
    has not reached yet ("not run", an empty flow.log) is pending, not an issue."""
    b, es, ss, seeds = row
    skip = ("OK", "OK, not counted", "running") + (("not run", "unfinished") if driver_alive else ())
    out = []
    if es[0] != "OK":
        if es[0] not in skip:
            out.append(("elab", None, es[0], es[1]))
    elif ss[0] != "OK":
        if ss[0] not in skip:
            out.append(("synth", None, ss[0], ss[1]))
    else:
        out.extend(("seed", s, st, ev) for s, (st, ev) in seeds.items() if st not in skip)
    return out


# ---- the dedicated failures log -------------------------------------------------------------------------------------------
def record(path: Path, b, stage: str, seed, state: str, evidence: str, known: set) -> bool:
    key = f"{b.dir.name}|{stage}{'' if seed is None else seed}|{state}"
    if key in known:
        return False
    known.add(key)
    where = f"{stage} {seed}" if seed is not None else stage
    with open(path, "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {b.label} {where} {state}"
                 f"{': ' + evidence if evidence else ''} folder {b.dir.name} [{key}]\n")
    return True


def known_keys(path: Path) -> set:
    return set(re.findall(r"\[([^\[\]]+)\]$", D._read(path), flags=re.M))


def recovered(path: Path, b, stage: str, seed, result: str) -> None:
    where = f"{stage} {seed}" if seed is not None else stage
    with open(path, "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {b.label} {where} recovered: {result} folder {b.dir.name} "
                 f"[{b.dir.name}|{stage}{'' if seed is None else seed}|recovered]\n")


def report(rows: list, failures: Path, quiet: bool = False, driver_alive: bool = False) -> int:
    """Print the table, append the new events to the failures log; the number of folders with issues."""
    known, new, bad = known_keys(failures), 0, 0
    for row in rows:
        b, es, ss, seeds = row
        tag = "" if b.current else "  (superseded)"
        iss = issues(row, driver_alive)
        if iss:
            bad += 1
        if not quiet:
            seedtxt = " ".join(f"s{s}:{st.split(',')[0].replace(' ', '_')}" for s, (st, _) in seeds.items())
            print(f"  {b.label:28s} {b.dir.name[-12:]}  elab {es[0]:7s} synth {ss[0]:13s} {seedtxt}{tag}"
                  + ("" if not iss else "   <- " + "; ".join(f"{st}{' ' + str(sd) if sd is not None else ''} {state}"
                                                          + (f" ({ev})" if ev else "") for st, sd, state, ev in iss)))
        if b.current:
            for stage, seed, state, ev in iss:
                new += record(failures, b, stage, seed, state, ev, known)
    print(f"dse_resume: {len(rows)} folders, {bad} with a stage not OK ({sum(1 for r in rows if not r[0].current)} "
          f"superseded{'; the driver is alive: stages not reached yet are pending' if driver_alive else ''}); "
          f"{new} new event(s) appended to {D._rel(failures)}")
    return bad


# ---- the reruns ---------------------------------------------------------------------------------------------------------------
class Resume:
    def __init__(self, a, order: list):
        self.a, self.order = a, order
        self.lg, self.runlg = D.RunLog(Path(a.log)), D.RunLog(Path(a.run_log))
        self.failures = Path(a.failures_log)

    def both(self, msg: str) -> None:
        self.lg(msg)
        self.runlg(f"{msg} (dse_resume)")

    def wait(self) -> None:
        if self.a.after_pid:
            while D.alive(self.a.after_pid) if hasattr(D, "alive") else Path(f"/proc/{self.a.after_pid}").exists():
                self.lg(f"waiting for pid {self.a.after_pid} to exit")
                time.sleep(self.a.poll_s)
        said = False
        while D.mem_available_gib() < self.a.min_free_gib:
            if not said:
                self.lg(f"waiting for {self.a.min_free_gib} GiB available (now {D.mem_available_gib():.1f})")
                said = True
            time.sleep(self.a.poll_s)

    def save(self, b) -> None:
        D.save_csvs([b], Path(self.a.csv), Path(self.a.fc_csv), self.order)

    def seed(self, b, s: int) -> bool:
        sd = b.dir / f"s{s}"
        if busy(sd):
            self.lg(f"{b.label} seed {s}: a process runs in {D._rel(sd)}; left alone")
            return False
        self.wait()
        st = seed_state(b, s)[0]                          # the driver may have finished it during the wait
        if st in ("OK", "OK, not counted", "running"):
            self.lg(f"{b.label} seed {s}: {st} by now; left alone")
            return False
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "flow.log").write_text("")
        net = b.netlist
        cmd = ["/usr/bin/env", "time", "-v", D.TOOLS["vpr"], b.arch, b.top, "--circuit_file", net,
               "--route_chan_width", D.smoke.ROUTE_CHAN_WIDTH, "--sdc_file", D.smoke.SDC, "--seed", s]
        t0 = time.time()
        rc = D.run_tool(cmd, sd / "vpr.out", sd, self.a.mem_gib,
                        on_start=lambda pid: self.both(f"{b.label} seed {s}: VPR again start (pid {pid})"))
        dt = time.time() - t0
        status = "OK" if rc == 0 else f"failed: VPR {D._rc_text(rc)}"
        (sd / "flow.log").write_text(
            f"VPR only, netlist {net} (sha256 {hashlib.sha256(net.read_bytes()).hexdigest()}), circuit sha256 "
            f"{b.digest} (dse_resume.py, the folder's hash)\n{b.arch.stem}/{b.top}\t\t{status} (took {dt:.2f} seconds)\n")
        r, why = D.seed_result(b, s)
        st, ev = seed_state(b, s)
        res = "" if r is None else (f" -> Fmax {r['fmax']} MHz, clb {r['clb']}, memory {r['memory']}/{b.mem_blocks}, "
                                    f"wc {r['wc']}/{b.n_xbar}, io {r['io']}, dsp {r['dsp']}")
        what = f"unroutable at {ev}" if st == "unroutable" else status
        self.both(f"{b.label} seed {s}: VPR {what} ({dt:.0f} s, peak {D._gib(sd / 'vpr.out')} GiB){res}"
                  + (f"; NOT COUNTED: {why}" if why and rc == 0 else ""))
        self.save(b)
        if rc == 0:
            recovered(self.failures, b, "seed", s, f"VPR OK{res}")
        else:                                             # logged at once: a seed beyond the set is in no scan
            record(self.failures, b, "seed", s, st, ev, known_keys(self.failures))   # of the driver's
        return rc == 0

    def abc(self, b) -> bool:
        """ABC alone on the Parmys netlist: the flow from -start abc, its output appended to synth.log."""
        self.wait()
        sd = b.dir / "synth"
        src, circ = sd / f"{b.top}.parmys.blif", b.dir / f"{b.top}.blif"
        shutil.copyfile(src, circ)                           # the flow copies its circuit into the temp dir itself
        py = D.TOOLS["python"] if Path(D.TOOLS["python"]).is_file() else None
        cmd = D.build_vtr_command(D.TOOLS["flow"], py, circ, b.arch, D.smoke.ROUTE_CHAN_WIDTH, D.smoke.SDC, sd) \
            + ["-start", "abc", "-end", "abc"]
        t0 = time.time()
        rc = D.run_tool(cmd, sd / "abc_resume.out", sd, self.a.mem_gib,
                        on_start=lambda pid: self.both(f"{b.label} synth: ABC again start (pid {pid})"))
        with open(b.dir / "synth.log", "a") as fh:
            fh.write(f"\n# ABC again from the Parmys netlist (dse_resume.py, {time.strftime('%Y-%m-%d %H:%M:%S')})\n"
                     + D._read(sd / "abc_resume.out"))
        ok = D.synth_done(b)
        self.both(f"{b.label} synth: ABC again {'OK' if ok else 'FAILED (' + D._rc_text(rc) + ')'} "
                  f"({time.time() - t0:.0f} s, peak {D._gib(sd / 'abc0.out')} GiB)")
        self.save(b)
        if ok:
            recovered(self.failures, b, "synth", None, "ABC OK, netlist written")
        return ok

    def synth(self, b) -> bool:
        """The whole synthesis again from the folder's own circuit file (never rewritten from the current RTL)."""
        self.wait()
        sd = b.dir / "synth"
        sd.mkdir(parents=True, exist_ok=True)
        py = D.TOOLS["python"] if Path(D.TOOLS["python"]).is_file() else None
        cmd = D.build_vtr_command(D.TOOLS["flow"], py, b.circuit_path, b.arch, D.smoke.ROUTE_CHAN_WIDTH, D.smoke.SDC,
                                  sd) + ["-end", "abc"]
        t0 = time.time()
        rc = D.run_tool(cmd, b.dir / "synth.log", sd, self.a.mem_gib,
                        on_start=lambda pid: self.both(f"{b.label} synth again start (pid {pid})"))
        ok = D.synth_done(b)
        self.both(f"{b.label} synth again {'OK' if ok else 'FAILED (' + D._rc_text(rc) + ')'} ({time.time() - t0:.0f} s; "
                  f"peaks Parmys {D._gib(sd / 'parmys.out')} GiB, ABC {D._gib(sd / 'abc0.out')} GiB)")
        self.save(b)
        if ok:
            recovered(self.failures, b, "synth", None, "synthesis OK, netlist written")
        return ok

    def build(self, row) -> None:
        b = row[0]
        self.wait()                                       # the driver's exit and the memory first, the states after
        es, ss = elab_state(b), synth_state(b)
        if es[0] != "OK":
            self.lg(f"{b.label}: elaboration {es[0]} ({es[1]}); not rerun: fix the RTL")
            return
        if ss[0] == "running":
            self.lg(f"{b.label}: synthesis running; left alone")
            return
        if ss[0] == "ABC missing":
            if not self.abc(b):
                return
        elif ss[0] != "OK":
            if not self.a.synth:
                self.lg(f"{b.label}: synthesis {ss[0]} ({ss[1]}); rerun with --synth (hours)")
                return
            if not self.synth(b):
                return
        for s in self.a.seed_list:
            st, ev = seed_state(b, s)
            if st in ("OK", "OK, not counted", "running"):
                continue
            if st == "unroutable" and not self.a.force:
                self.lg(f"{b.label} seed {s}: unroutable at channel width 300; the same seed fails again (--force to retry)")
                continue
            self.seed(b, s)


# ---- main ---------------------------------------------------------------------------------------------------------------------
def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scan", action="store_true", help="the table and the failures log (the default action)")
    ap.add_argument("--rerun", action="store_true", help="run the failed stages of the current folders again")
    ap.add_argument("--only", default=None, help="builds to rerun: labels or names, comma list")
    ap.add_argument("--seeds", default=",".join(map(str, D.SEEDS)))
    ap.add_argument("--synth", action="store_true", help="also run a whole synthesis again where Parmys failed")
    ap.add_argument("--force", action="store_true", help="retry unroutable seeds too")
    ap.add_argument("--min-free-gib", type=float, default=40.0)
    ap.add_argument("--after-pid", type=int, default=None, help="start reruns only when this process has exited")
    ap.add_argument("--mem-gib", type=float, default=48.0, help="address-space cap per tool process")
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--out", default=str(D.OUT))
    ap.add_argument("--csv", default=str(D.CSV_PATH))
    ap.add_argument("--fc-csv", default=str(D.FC_CSV_PATH))
    ap.add_argument("--log", default=str(RESUME_LOG))
    ap.add_argument("--run-log", default=str(D.RUN_LOG))
    ap.add_argument("--failures-log", default=str(FAILURES))
    ap.add_argument("--driver-pid", type=int, default=None,
                    help="the sweep driver's pid (default: work/dse/vtr_dse.pid); while it is alive, stages it has not "
                         "reached yet are pending, not failures; 0 = no driver")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    D.smoke.require_vtr()
    a.seed_list = [int(s) for s in a.seeds.split(",") if s]
    pid = a.driver_pid
    if pid is None:
        pid = int(D._read(ROOT / "work" / "dse" / "vtr_dse.pid").strip() or 0)
    driver_alive = pid > 0 and Path(f"/proc/{pid}").exists()
    out = Path(a.out)
    rows = scan(out)
    failures = Path(a.failures_log)
    failures.parent.mkdir(parents=True, exist_ok=True)
    report(rows, failures, quiet=a.rerun, driver_alive=driver_alive)
    if not a.rerun:
        return 0
    wanted = None if not a.only else {w.strip() for w in a.only.split(",")}
    pick = lambda r: r[0].current and issues(r, driver_alive) and (wanted is None or r[0].label in wanted  # noqa: E731
                                                                   or r[0].name in wanted)
    order = [b.name for b in D.all_builds(out)]
    R = Resume(a, order)
    todo = [r for r in rows if pick(r)]
    R.lg(f"=== dse_resume: {len(todo)} folder(s) to work on, one process at a time; min free {a.min_free_gib} GiB"
         + (f"; after pid {a.after_pid}" if a.after_pid else "") + (f"; driver {pid} alive" if driver_alive else ""))
    for r in todo:
        R.build(r)
    rows = scan(out)
    left = [r for r in rows if pick(r)]
    R.lg(f"=== dse_resume: done; {len(left)} folder(s) still with a stage not OK: "
         + ", ".join(f"{r[0].label} ({'; '.join(st + (' ' + str(sd) if sd is not None else '') + ' ' + state for st, sd, state, _ in issues(r))})"
                     for r in left))
    return 0 if not left else 1


# ---- self-test ----------------------------------------------------------------------------------------------------------------
def self_test() -> int:
    """On fake run_vtr_flow.py / VPR in a scratch folder: a build with a killed seed and a missing seed (both run again,
    the finished seed not), a superseded folder (never touched), an FC build whose ABC was killed (ABC alone from the
    Parmys netlist, then its seeds), an unroutable seed (skipped, then --force), the dedicated failures log (one line
    per event, no duplicates on rescan, recovered lines), the CSV rows, a seed beyond the set that VPR cannot route
    (classified, logged at once, scanned, named in the row), a picked seed list (vtr_dse.SEED_PICK: only the picked
    seeds count, the other routed ones are noted), and the real logs and tables untouched."""
    fails: list = []
    td = Path(tempfile.mkdtemp(prefix="dse_resume_test_", dir=str(ROOT / "work" / "tmp")))
    out, tools = td / "out", td / "tools"
    out.mkdir(), tools.mkdir()
    for name, text in (("run_vtr_flow.py", D._FAKE_FLOW), ("vpr", D._FAKE_VPR)):
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    every = {b.label: b for b in D.all_builds(out)}
    A, B, G = every["JetFormer-150P@128x128"], every["JetFormer-150P@128x64"], every["FC-2048x256@256x128"]
    res = lambda b, **kw: dict(dict(io=100, clb=500, wc=b.n_xbar, memory=b.mem_blocks, dsp_top=0), **kw)  # noqa: E731
    spec = {A.top: dict(vpr={"all": dict(fmax=110.0, res=res(A)), "13": dict(fmax=113.0, res=res(A, clb=517)),
                             "17": dict(fmax=120.0, res=res(A, clb=505))}),
            B.top: dict(vpr={"all": dict(fmax=100.0, res=res(B))}),
            G.top: dict(vpr={"all": dict(fmax=300.0, res=res(G, memory=0))})}
    spec_p, calls = td / "spec.json", td / "calls.txt"
    spec_p.write_text(json.dumps(spec))
    os.environ.update(FAKE_SPEC=str(spec_p), FAKE_CALLS=str(calls))
    real = dict(D.TOOLS)
    D.TOOLS.update(flow=tools / "run_vtr_flow.py", python=tools / "no_python", vpr=tools / "vpr")
    stamp = lambda p: (p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else None  # noqa: E731
    before = (stamp(D.CSV_PATH), stamp(D.FC_CSV_PATH), stamp(D.RUN_LOG), stamp(FAILURES), stamp(RESUME_LOG))

    def elab_ok(b):
        (b.dir / "elab").mkdir(parents=True, exist_ok=True)
        mems = [dict(name=f"m{i}", size=dd, width=w, rd=1, wr=1) for (dd, w), k in sorted(b.mems.items()) for i in range(k)]
        (b.dir / "elab" / "elab.json").write_text(json.dumps(dict(rc=0, wall_s=1, top=b.top, dpe=b.n_xbar, mems=mems,
                                                                  peak_gib=0.5, problems=[])))
        if D.elab_verdict(b) != []:
            fails.append(f"self-test setup: elab_verdict of {b.label}: {D.elab_verdict(b)}")

    def synth_ok(b):
        (b.dir / "synth").mkdir(parents=True, exist_ok=True)
        (b.dir / "synth" / f"{b.top}.abc.blif").write_text(f".model {b.top}\n.end\n")
        (b.dir / "synth.log").write_text(f"{b.arch.stem}/{b.top}\t\tOK (took 1.50 seconds, overall memory peak 3.00 GiB)\n")

    def killed_seed(b, s, text="failed: VPR exit 137"):
        sd = b.dir / f"s{s}"
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "flow.log").write_text(f"VPR only\n{b.arch.stem}/{b.top}\t\t{text} (took 5237.44 seconds)\n")
        (sd / "vpr.out").write_text("...\nCommand terminated by signal 9\n\tMaximum resident set size (kbytes): 18000000\n")

    for b in (A, B, G):
        b.dir.mkdir(parents=True, exist_ok=True)
        b.circuit_path.write_text(b.text)
        elab_ok(b)
    synth_ok(A), synth_ok(B)
    killed_seed(A, 13)                                   # A: seed 13 killed, seed 17 never run, seed 11 OK (below)
    # B: seed 13 unroutable
    (B.dir / "s13").mkdir()
    (B.dir / "s13" / "flow.log").write_text(f"VPR only\n{B.arch.stem}/{B.top}\t\tfailed: VPR exit 2 (took 729.00 seconds)\n")
    (B.dir / "s13" / "vpr.out").write_text("Routing failed.\nCircuit is unroutable with a channel width factor of 300.\n"
                                           "\tMaximum resident set size (kbytes): 700000\n")
    # G: Parmys done, ABC killed
    (G.dir / "synth").mkdir(parents=True, exist_ok=True)
    (G.dir / "synth" / f"{G.top}.parmys.blif").write_text(f".model {G.top}\n.end\n")
    (G.dir / "synth" / "abc0.out").write_text("Command terminated by signal 9\n")
    (G.dir / "synth.log").write_text(f"{G.arch.stem}/{G.top}\t\tfailed: abc (took 2.00 seconds)\n")
    # A0: an older folder of A (another hash) whose Parmys failed: superseded
    A0 = copy.copy(A)
    A0.dir, A0.digest = out / f"{A.name}_000000000000", "000000000000"
    A0.dir.mkdir()
    A0.circuit_path.write_text("// old circuit\n" + A.text)
    os.utime(A0.circuit_path, (1, 1))
    elab_ok(A0)
    (A0.dir / "synth").mkdir()
    (A0.dir / "synth.log").write_text(f"{A.arch.stem}/{A.top}\t\tfailed: parmys (took 1.00 seconds)\n")

    csvp, fccsv, logp, runlogp, failp = (td / "attn.csv", td / "fc.csv", td / "resume.log", td / "run.log",
                                        td / "failures.log")
    base = ["--out", str(out), "--csv", str(csvp), "--fc-csv", str(fccsv), "--log", str(logp), "--run-log",
            str(runlogp), "--failures-log", str(failp), "--min-free-gib", "0", "--poll-s", "0.01", "--driver-pid", "0"]
    # a finished seed of A through the tool itself (the fake VPR writes its log in the seed folder)
    a0 = argparse.Namespace(mem_gib=48.0, log=str(logp), run_log=str(runlogp), failures_log=str(failp), csv=str(csvp),
                            fc_csv=str(fccsv), min_free_gib=0.0, after_pid=None, poll_s=0.01)
    Resume(a0, [b.name for b in D.all_builds(out)]).seed(A, 11)
    if seed_state(A, 11) != ("OK", ""):
        fails.append(f"seed 11 of A after a run: {seed_state(A, 11)}")
    ncalls = lambda: len(D._read(calls).splitlines())  # noqa: E731
    n0 = ncalls()

    # 1 scan
    rows = scan(out)
    st = {(r[0].dir.name, s): v[0] for r in rows for s, v in r[3].items()}
    cur = {r[0].dir.name: r[0].current for r in rows}
    want = {(A.dir.name, 13): "killed", (A.dir.name, 17): "not run", (A.dir.name, 11): "OK", (B.dir.name, 13): "unroutable",
            (B.dir.name, 11): "not run"}
    for k, v in want.items():
        if st.get(k) != v:
            fails.append(f"scan: {k} = {st.get(k)!r}, want {v!r}")
    synths = {r[0].dir.name: r[2][0] for r in rows}
    if synths.get(G.dir.name) != "ABC missing" or "signal 9" not in dict((r[0].dir.name, r[2][1]) for r in rows)[G.dir.name]:
        fails.append(f"scan: G synth = {synths.get(G.dir.name)!r} ({dict((r[0].dir.name, r[2][1]) for r in rows)[G.dir.name]!r})")
    if synths.get(A0.dir.name) != "Parmys failed" or cur.get(A0.dir.name) or not cur.get(A.dir.name):
        fails.append(f"scan: A0 synth {synths.get(A0.dir.name)!r}, current {cur.get(A0.dir.name)}; A current {cur.get(A.dir.name)}")
    report(rows, failp, quiet=True)
    lines = [x for x in D._read(failp).splitlines() if "recovered" not in x]
    # A: seed 13 killed, seed 17 not run; B: seed 13 unroutable, seeds 11 and 17 not run; G: synth ABC missing -> 6
    if len(lines) != 6 or sum("|killed]" in x for x in lines) != 1 or sum("|ABC missing]" in x for x in lines) != 1 \
            or sum("|unroutable]" in x for x in lines) != 1 or any("000000000000" in x for x in lines):
        fails.append(f"failures log after the first scan: {len(lines)} lines: {lines}")
    n_before = len(D._read(failp).splitlines())
    report(scan(out), failp, quiet=True)
    if len(D._read(failp).splitlines()) != n_before:
        fails.append("a rescan appended events again")
    # with a live driver, "not run" is pending: no issue for A's seed 17, the killed seed still is
    live = [r for r in scan(out) if r[0].dir == A.dir][0]
    if [x[2] for x in issues(live, driver_alive=True)] != ["killed"] or len(issues(live)) != 2:
        fails.append(f"pending rule: alive {issues(live, True)}, ended {issues(live)}")

    # 2 rerun: A seeds 13 and 17 (not 11), G ABC then 3 seeds, B seed 13 skipped (unroutable), B seeds 11 / 17 run; A0 untouched
    rc = main(["--rerun", *base])
    got = D._read(calls).splitlines()[n0:]
    vpr = [(l.split()[1], l.split()[2]) for l in got if l.startswith("vpr ")]
    syn = [l for l in got if l.startswith("synth ")]
    if sorted(vpr) != sorted([(A.top, "13"), (A.top, "17"), (G.top, "11"), (G.top, "13"), (G.top, "17"), (B.top, "11"),
                              (B.top, "17")]):
        fails.append(f"rerun VPR calls: {sorted(vpr)}")
    if len(syn) != 1 or G.top not in syn[0] or "-start abc" not in syn[0] or "-end abc" not in syn[0]:
        fails.append(f"rerun synth calls: {syn}")
    if rc != 1:                                          # B seed 13 stays unroutable
        fails.append(f"rerun exit {rc}, want 1 (an unroutable seed is left)")
    if (A0.dir / "synth" / f"{A.top}.abc.blif").exists() or any(A0.dir.glob("s[0-9]*")):
        fails.append("the superseded folder was touched")
    import csv as _csv
    rows_a = {r["build"]: r for r in _csv.DictReader(open(csvp))}
    rows_f = {r["build"]: r for r in _csv.DictReader(open(fccsv))}
    ra, rg, rb = rows_a.get(A.name, {}), rows_f.get(G.name, {}), rows_a.get(B.name, {})
    if ra.get("seeds") != "11;13;17" or ra.get("hash") != A.digest[:12] or abs(float(ra.get("fmax_mhz", 0)) - (110 + 113 + 120) / 3) > 1e-3 \
            or ra.get("clb") != "517":
        fails.append(f"A's row: {dict((k, ra.get(k)) for k in ('seeds', 'hash', 'fmax_mhz', 'clb', 'ok', 'note'))}")
    if rg.get("seeds") != "11;13;17" or abs(float(rg.get("fmax_mhz") or 0) - 300.0) > 1e-6 or rg.get("ok") != "1":
        fails.append(f"G's row: {dict((k, rg.get(k)) for k in ('seeds', 'fmax_mhz', 'ok', 'note'))}")
    if rb.get("seeds") != "11;17" or "s13" not in rb.get("note", ""):
        fails.append(f"B's row: {dict((k, rb.get(k)) for k in ('seeds', 'fmax_mhz', 'ok', 'note'))}")
    rec = [x for x in D._read(failp).splitlines() if "recovered" in x]
    rec_keys = {re.findall(r"\[([^\[\]]+)\]$", x)[0] for x in rec}
    want_rec = {f"{A.dir.name}|seed11|recovered",                         # the setup's own run of seed 11
                f"{A.dir.name}|seed13|recovered", f"{A.dir.name}|seed17|recovered", f"{G.dir.name}|synth|recovered",
                f"{G.dir.name}|seed11|recovered", f"{G.dir.name}|seed13|recovered", f"{G.dir.name}|seed17|recovered",
                f"{B.dir.name}|seed11|recovered", f"{B.dir.name}|seed17|recovered"}
    if rec_keys != want_rec:
        fails.append(f"recovered lines: {sorted(rec_keys ^ want_rec)}")
    # 3 --force retries the unroutable seed (the fake VPR passes it)
    n1 = ncalls()
    rc = main(["--rerun", "--force", "--only", B.label, *base])
    got = D._read(calls).splitlines()[n1:]
    if [l.split()[1:3] for l in got] != [[B.top, "13"]] or rc != 0:
        fails.append(f"--force on B: calls {got}, exit {rc}")
    # 4 nothing left: a rerun calls no tool; a seed that is OK by the time its turn comes is left alone
    n2 = ncalls()
    rc = main(["--rerun", *base])
    if ncalls() != n2 or rc != 0:
        fails.append(f"a rerun with nothing left called {ncalls() - n2} tool(s), exit {rc}")
    if Resume(a0, [b.name for b in D.all_builds(out)]).seed(A, 11) or ncalls() != n2 \
            or "seed 11: OK by now; left alone" not in D._read(logp):
        fails.append("a seed finished during the wait was run again")
    # 6 a seed beyond the set (LEDGER 2026-10-26) that VPR cannot route: classified, logged at once, scanned, in the row
    spec[B.top]["vpr"]["19"] = dict(rc=2, unroutable=1)
    spec_p.write_text(json.dumps(spec))
    nf = len(D._read(failp).splitlines())
    if Resume(a0, [b.name for b in D.all_builds(out)]).seed(B, 19) \
            or f"{B.label} seed 19: VPR unroutable at channel width 300 (" not in D._read(logp):
        fails.append("the unroutable seed 19 of B: not reported as unroutable")
    new = D._read(failp).splitlines()[nf:]
    if len(new) != 1 or not new[0].endswith(f"[{B.dir.name}|seed19|unroutable]"):
        fails.append(f"the unroutable seed 19 of B in the failures log: {new}")
    rowb = [r for r in scan(out) if r[0].dir == B.dir][0]
    if list(rowb[3]) != [11, 13, 17, 19] or issues(rowb) != [("seed", 19, "unroutable", "channel width 300")]:
        fails.append(f"scan of B with seed 19: {rowb[3]}, issues {issues(rowb)}")
    report(scan(out), failp, quiet=True)
    if len(D._read(failp).splitlines()) != nf + 1:
        fails.append("a rescan logged the unroutable seed 19 again")
    rb = {r["build"]: r for r in _csv.DictReader(open(csvp))}.get(B.name, {})
    if rb.get("seeds") != "11;13;17" or "s19: unroutable at channel width 300" not in rb.get("note", ""):
        fails.append(f"B's row after seed 19: {dict((k, rb.get(k)) for k in ('seeds', 'fmax_mhz', 'note'))}")
    # 7 a picked seed list (vtr_dse.SEED_PICK, LEDGER 2026-10-26): without a pick every routed seed counts; with one,
    # only the picked seeds, the other routed seeds noted with the rule, the unroutable one still named
    spec[B.top]["vpr"]["29"] = dict(fmax=200.0)
    spec[B.top]["vpr"]["31"] = dict(fmax=400.0)
    spec_p.write_text(json.dumps(spec))
    rs = Resume(a0, [b.name for b in D.all_builds(out)])
    if not (rs.seed(B, 29) and rs.seed(B, 31)):
        fails.append("seeds 29 / 31 of B did not route on the fake VPR")
    rb = {r["build"]: r for r in _csv.DictReader(open(csvp))}.get(B.name, {})
    if rb.get("seeds") != "11;13;17;29;31" or abs(float(rb.get("fmax_mhz") or 0) - (3 * 100 + 200 + 400) / 5) > 1e-3:
        fails.append(f"B without a pick: {dict((k, rb.get(k)) for k in ('seeds', 'fmax_mhz'))}")
    D.SEED_PICK[B.name] = ((11, 31, 29), "the test's rule")
    try:
        rs.save(B)
        rb = {r["build"]: r for r in _csv.DictReader(open(csvp))}.get(B.name, {})
        note = rb.get("note", "")
        if rb.get("seeds") != "11;29;31" or abs(float(rb.get("fmax_mhz") or 0) - (100 + 200 + 400) / 3) > 1e-3 \
                or "s13: routed, not counted: the test's rule" not in note or "s17: routed, not counted" not in note \
                or "s19: unroutable at channel width 300" not in note or "seeds beyond the set counted: 29;31" not in note \
                or rb.get("fmax_s13") != "100.0" or rb.get("ok") != "1":
            fails.append(f"B with the pick: {dict((k, rb.get(k)) for k in ('seeds', 'fmax_mhz', 'fmax_s13', 'ok', 'note'))}")
    finally:
        D.SEED_PICK.pop(B.name, None)
    # 5 the real files
    D.TOOLS.update(real)
    if (stamp(D.CSV_PATH), stamp(D.FC_CSV_PATH), stamp(D.RUN_LOG), stamp(FAILURES), stamp(RESUME_LOG)) != before:
        fails.append("a real table or log changed during the self-test")
    for k in ("FAKE_SPEC", "FAKE_CALLS"):
        os.environ.pop(k, None)
    shutil.rmtree(td, ignore_errors=True)
    print(f"dse_resume self-test: {'ALL PASS' if not fails else 'FAIL'}" + ("" if not fails else "\n  " + "\n  ".join(fails)))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
