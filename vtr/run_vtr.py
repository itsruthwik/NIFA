#!/usr/bin/env python3
"""run_vtr.py — the VTR helpers the flow scripts share: the run_vtr_flow.py command, and the VPR log's Fmax and
resource counts."""

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── metric parsing regexes ────────────────────────────────────────────
FMAX_FINAL_RE = re.compile(
    r"Final critical path delay .*?Fmax:\s*([\d.]+)\s*MHz"
)
FMAX_ANY_RE = re.compile(r"Fmax:\s*([\d.]+)\s*MHz")
WIRE_RE = re.compile(r"Total wirelength:\s*([0-9]+(?:\.[0-9]+)?)")
CPD_RE = re.compile(
    r"([A-Za-z0-9_]+)\s+to\s+([A-Za-z0-9_]+)\s+CPD:\s*([\d.]+)\s*ns\s*\(([\d.]+)\s*MHz\)"
)

# ── resource parsing ──────────────────────────────────────────────────
RESOURCE_HEADER_RE = re.compile(r"^Resource usage", re.IGNORECASE)
CONTEXT_RE = re.compile(r"^\s*(Netlist|Architecture)\s*$")
COUNT_RE = re.compile(r"^\s*(\d+)\s+blocks of type:\s+(\S+)")


# ── metric extraction ─────────────────────────────────────────────────
def find_vpr_log(run_dir: Path) -> Path:
    """Find the VPR log in a run directory."""
    for name in ("vpr_stdout.log", "vpr.out"):
        p = run_dir / name
        if p.is_file():
            return p
    # VTR sometimes nests under temp/
    for name in ("vpr_stdout.log", "vpr.out"):
        p = run_dir / "temp" / name
        if p.is_file():
            return p
    return run_dir / "vpr_stdout.log"


def parse_metrics(log_path: Path) -> Tuple[float, float]:
    """Extract (wirelength, fmax_mhz) from a VPR log."""
    if not log_path.exists():
        raise FileNotFoundError(f"VPR log not found at {log_path}")
    content = log_path.read_text(errors="replace")

    # wirelength
    wire_matches = WIRE_RE.findall(content)
    wirelength = float(wire_matches[-1]) if wire_matches else 0.0

    # fmax – prefer intra-domain CPD, fall back to legacy Fmax lines
    cpd_matches = CPD_RE.findall(content)
    if cpd_matches:
        clk_match = next(
            (m for m in cpd_matches if m[0] == m[1] == "clk"), None
        )
        chosen = clk_match if clk_match else cpd_matches[0]
        fmax_mhz = float(chosen[3])
    else:
        fmax_final = FMAX_FINAL_RE.findall(content)
        fmax_all = fmax_final if fmax_final else FMAX_ANY_RE.findall(content)
        if not fmax_all:
            raise ValueError(f"Could not find Fmax in {log_path}")
        fmax_mhz = float(fmax_all[-1])

    return wirelength, fmax_mhz


def parse_resources(log_path: Path) -> Dict[str, int]:
    """Extract netlist block counts from a VPR log."""
    if not log_path.exists():
        return {}
    lines = log_path.read_text(errors="replace").splitlines()
    start_idx = None
    for i, line in enumerate(lines):
        if RESOURCE_HEADER_RE.search(line):
            start_idx = i
            break
    if start_idx is None:
        return {}
    resources: Dict[str, int] = {}
    ctx = None
    for line in lines[start_idx + 1 :]:
        if line and not line[0].isspace():
            break
        m = CONTEXT_RE.match(line)
        if m:
            ctx = m.group(1).lower()
            continue
        m = COUNT_RE.match(line)
        if m and ctx == "netlist":
            resources[m.group(2)] = int(m.group(1))
    return resources


# ── VTR command construction ──────────────────────────────────────────
def build_vtr_command(
    vtr_flow: Path,
    vtr_python: Optional[Path],
    design: Path,
    arch: Path,
    route_chan_width: int,
    sdc_file: Optional[Path],
    temp_dir: Path,
    seed: Optional[int] = None,
) -> List[str]:
    cmd = [
        str(vtr_flow),
        str(design),
        str(arch),
        "--route_chan_width",
        str(route_chan_width),
        "-temp_dir",
        str(temp_dir),
    ]
    if sdc_file and sdc_file.is_file():
        cmd.extend(["--sdc_file", str(sdc_file)])
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    if vtr_python and vtr_python.is_file():
        return [str(vtr_python), *cmd]
    return [sys.executable, *cmd]
