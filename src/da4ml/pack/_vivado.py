"""Vivado orchestration for the packer: synth-only anchor runs and the
confirming route. Anchor builds truncate the generated TCL before
``opt_design``, so they stop after ``synth_design`` and the post-synth
utilization report."""

import re
import shlex
import subprocess
import time
from collections import deque
from pathlib import Path

from ..codegen import RTLModel
from ..types import CombLogic

# Utilization report row labels, candidates per resource (first match wins).
# UltraScale/US+ label LUT/FF rows 'CLB ...'; 7-series labels them 'Slice ...'.
# Post-synth LUT carries a trailing '*' (pre-trim estimate); route drops it.
_SYNTH_LABELS = dict(lut=['CLB LUTs*', 'Slice LUTs*'], ff=['CLB Registers', 'Slice Registers'],
                     bram=['Block RAM Tile'], dsp=['DSPs'])
_ROUTE_LABELS = dict(lut=['CLB LUTs', 'Slice LUTs'], ff=['CLB Registers', 'Slice Registers'],
                     bram=['Block RAM Tile'], dsp=['DSPs'])


def _used(rpt_text: str, labels: list[str]) -> float:
    """First ``| label | value |`` cell for any candidate label, or NaN."""
    for label in labels:
        m = re.search(r'^\|\s*' + re.escape(label) + r'\s*\|\s*([\d.]+)\s*\|', rpt_text, re.MULTILINE)
        if m:
            return float(m.group(1))
    return float('nan')


def parse_util(rpt_path: Path, post_route: bool) -> dict[str, float]:
    """Parse LUT/FF/BRAM/DSP from a utilization report."""
    labels = _ROUTE_LABELS if post_route else _SYNTH_LABELS
    if not rpt_path.exists():
        return {k: float('nan') for k in labels}
    txt = rpt_path.read_text()
    return {k: _used(txt, lbls) for k, lbls in labels.items()}


def _write_project(comb: CombLogic, out_dir: Path, model_name: str, *, part_name: str,
                   clock_period: float, latency_cutoff: float, clock_uncertainty: float,
                   relaxed: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if relaxed:
        # Build the pipeline here: to_pipeline's isolation safety net would
        # otherwise undo the relaxed stage sharing inside RTLModel.
        from ..trace.pipeline import to_pipeline

        pipe = to_pipeline(comb, latency_cutoff, verbose=False, relaxed=True)
        RTLModel(pipe, model_name, str(out_dir),
                 clock_period=clock_period, part_name=part_name, clock_uncertainty=clock_uncertainty).write()
    else:
        RTLModel(comb, model_name, str(out_dir), latency_cutoff=latency_cutoff,
                 clock_period=clock_period, part_name=part_name, clock_uncertainty=clock_uncertainty).write()
    return out_dir


def _make_synth_only_tcl(prj_dir: Path) -> Path:
    """Truncate the generated build TCL just before ``opt_design``."""
    full = (prj_dir / 'build_vivado_prj.tcl').read_text()
    idx = full.find('opt_design')
    synth = full if idx == -1 else full[:idx] + '\nputs "SYNTH_ONLY_DONE"\nexit 0\n'
    p = prj_dir / 'build_synth_only.tcl'
    p.write_text(synth)
    return p


def _vivado_cmd(tcl: Path, vivado_settings: str) -> str:
    return (f'set -e\nsource {shlex.quote(vivado_settings)}\n'
            f'vivado -mode batch -source {shlex.quote(str(tcl.resolve()))} -nojournal -nolog\n')


def _run_parallel(tcls: list[tuple[str, Path]], vivado_settings: str, max_parallel: int,
                  verbose: bool) -> dict[str, int]:
    """Run ``(label, tcl)`` jobs, at most ``max_parallel`` at a time. Returns rc per label."""
    q = deque(tcls)
    running: list[dict] = []
    rcs: dict[str, int] = {}

    def start(label: str, tcl: Path) -> dict:
        rd = tcl.parent
        of = open(rd / 'pack_stdout.log', 'w')
        ef = open(rd / 'pack_stderr.log', 'w')
        p = subprocess.Popen(['bash', '-lc', _vivado_cmd(tcl, vivado_settings)],
                             cwd=str(rd), stdout=of, stderr=ef, text=True)
        if verbose:
            print(f'[vivado] start {label}')
        return dict(label=label, p=p, of=of, ef=ef, t0=time.time())

    def drain() -> None:
        while q and len(running) < max_parallel:
            running.append(start(*q.popleft()))

    drain()
    while running:
        time.sleep(1.0)
        for j in list(running):
            rc = j['p'].poll()
            if rc is None:
                continue
            j['of'].close(); j['ef'].close()
            rcs[j['label']] = rc
            if verbose:
                print(f'[vivado] done {j["label"]}  rc={rc}  t={time.time() - j["t0"]:.0f}s')
            running.remove(j)
            drain()
    return rcs


def run_synth_only_projects(
    combs: dict[str, CombLogic],
    *,
    work_dir: str,
    part_name: str,
    model_name: str,
    clock_period: float,
    latency_cutoff: float,
    clock_uncertainty: float,
    vivado_settings: str,
    max_parallel: int = 3,
    verbose: bool = True,
    relaxed: bool = False,
) -> dict[str, dict[str, float]]:
    """Synthesise each labelled ``CombLogic`` synth-only; return per-label
    post-synth ``dict(lut, ff, bram, dsp)``."""
    work = Path(work_dir)
    jobs: list[tuple[str, Path]] = []
    prj_dirs: dict[str, Path] = {}
    for label, comb in combs.items():
        prj = _write_project(comb, work / label / model_name, model_name, part_name=part_name,
                             clock_period=clock_period, latency_cutoff=latency_cutoff,
                             clock_uncertainty=clock_uncertainty, relaxed=relaxed)
        prj_dirs[label] = prj
        jobs.append((label, _make_synth_only_tcl(prj)))

    _run_parallel(jobs, vivado_settings, max_parallel, verbose)

    out: dict[str, dict[str, float]] = {}
    for label, prj in prj_dirs.items():
        rpt = prj / f'output_{model_name}' / 'reports' / f'{model_name}_post_synth_util.rpt'
        out[label] = parse_util(rpt, post_route=False)
        if verbose:
            u = out[label]
            print(f'[synth] {label:<14s} LUT*={u["lut"]:.0f} FF={u["ff"]:.0f} '
                  f'BRAM={u["bram"]:.1f} DSP={u["dsp"]:.0f}')
    return out


def _parse_wns(timing_rpt: Path) -> float:
    if not timing_rpt.exists():
        return float('nan')
    m = re.search(r'WNS\(ns\)[^\n]*\n[^\n]*\n\s*([-\d.]+)', timing_rpt.read_text())
    return float(m.group(1)) if m else float('nan')


def run_route(
    comb: CombLogic,
    *,
    work_dir: str,
    part_name: str,
    model_name: str,
    clock_period: float,
    latency_cutoff: float,
    clock_uncertainty: float,
    vivado_settings: str,
    verbose: bool = True,
    relaxed: bool = False,
) -> dict[str, float]:
    """Full place+route of one model. Returns measured route ``lut/ff/bram/dsp``
    plus ``wns`` and ``fmax`` (MHz). Used for the single confirming run."""
    prj = _write_project(comb, Path(work_dir) / model_name, model_name, part_name=part_name,
                         clock_period=clock_period, latency_cutoff=latency_cutoff,
                         clock_uncertainty=clock_uncertainty, relaxed=relaxed)
    tcl = prj / 'build_vivado_prj.tcl'
    t0 = time.time()
    subprocess.run(['bash', '-lc', _vivado_cmd(tcl, vivado_settings)],
                   cwd=str(prj), capture_output=True, text=True)
    rep = prj / f'output_{model_name}' / 'reports'
    res = parse_util(rep / f'{model_name}_post_route_util.rpt', post_route=True)
    wns = _parse_wns(rep / f'{model_name}_post_route_timing.rpt')
    fmax = 1000.0 / (clock_period - wns) if wns == wns and (clock_period - wns) > 0 else float('nan')
    res['wns'] = wns
    res['fmax'] = fmax
    if verbose:
        print(f'[route] {model_name}  LUT={res["lut"]:.0f} FF={res["ff"]:.0f} '
              f'BRAM={res["bram"]:.1f} DSP={res["dsp"]:.0f}  WNS={wns:+.3f} Fmax={fmax:.1f}MHz  '
              f't={time.time() - t0:.0f}s')
    return res
