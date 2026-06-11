"""Per-model resource cost model and its synth-only calibration.

Post-synth BRAM and DSP counts carry over to post-route unchanged, and
post-synth LUT/FF map to post-route by near-constant factors, so the model is
calibrated from synth-only runs. Post-synth LUT is affine in the IR cost, less
a calibrated term for the cost of DSP-promoted adders (``mark_dsp_adder``
leaves ``op.cost`` in ``comb.cost``, so the saving is charged by promoted-adder
cost rather than per adder); FF is affine in the pipeline's registered bits.
BRAM tiles and cycle latency are computed exactly from the IR.
"""

from dataclasses import dataclass, field

import numpy as np

from ..trace import mark_bram, mark_dsp_adder
from ..types import CombLogic
from ._geometry import bram_tiles, dsp_adder_promotions, pipeline_features

# Post-synth -> post-route factors, fitted over routed UltraScale+ runs.
SYNTH_TO_ROUTE_LUT = 0.977
SYNTH_TO_ROUTE_FF = 0.999

# Minimum lookup geometry worth a BRAM: below this a ROM is a few LUTs and
# promoting it wastes a tile.
BRAM_FLOOR: tuple[int, int] = (4, 4)


@dataclass(frozen=True)
class MarkConfig:
    """One resource-mapping predicate: which lookups go to BRAM and which
    adders go to DSP. ``None`` on either axis disables that promotion."""

    bram_thr: tuple[int, int] | None = None  # (bw_in_min, bw_out_min)
    dsp_bo: int | None = None  # adder bw_out threshold
    dsp_clocked: bool = False
    max_ops: int = 2000
    max_iter: int = 1024
    relaxed: bool = False  # combinational ops may share clocked stages

    @property
    def name(self) -> str:
        b = f'bram{self.bram_thr}' if self.bram_thr else 'bram-'
        d = f'dsp{self.dsp_bo}{"c" if self.dsp_clocked else ""}' if self.dsp_bo is not None else 'dsp-'
        r = '_rlx' if self.relaxed else ''
        return f'{b}_{d}{r}'

    def apply(self, comb: CombLogic, latency_cutoff: float) -> CombLogic:
        """Mark ``comb`` per this config, BRAM first then DSP-adder."""
        out = comb
        if self.bram_thr is not None:
            ti, to = self.bram_thr
            out = mark_bram(
                out,
                predicate=lambda a, b, ti=ti, to=to: a >= ti and b >= to,
                latency_cutoff=latency_cutoff,
                pair_within_stage=True,
                relaxed=self.relaxed,
            )
        if self.dsp_bo is not None:
            bo = self.dsp_bo
            out = mark_dsp_adder(
                out,
                predicate=lambda b0, b1, bw_out, bo=bo: bw_out >= bo,
                latency_cutoff=latency_cutoff,
                clocked=self.dsp_clocked,
                max_ops=self.max_ops,
                max_iter=self.max_iter,
                relaxed=self.relaxed,
            )
        return out


@dataclass(frozen=True)
class ResourceVector:
    """Predicted (or measured) device usage. ``latency`` is exact pre-Vivado."""

    lut: float
    ff: float
    bram: float
    dsp: float
    latency: int = 0

    def __mul__(self, k: float) -> 'ResourceVector':
        return ResourceVector(self.lut * k, self.ff * k, self.bram * k, self.dsp * k, self.latency)

    def __add__(self, o: 'ResourceVector') -> 'ResourceVector':
        return ResourceVector(self.lut + o.lut, self.ff + o.ff, self.bram + o.bram,
                              self.dsp + o.dsp, max(self.latency, o.latency))

    def as_dict(self) -> dict[str, float]:
        return dict(lut=self.lut, ff=self.ff, bram=self.bram, dsp=self.dsp)


@dataclass(frozen=True)
class ResourceBudget:
    """Device capacity. ``margins`` is the fraction of each resource held back
    as headroom when deciding fit; defaults follow the prediction residuals
    (BRAM/DSP near-exact, LUT a few percent, FF the loosest since hard blocks
    absorb pipeline registers)."""

    lut: float
    ff: float
    bram: float
    dsp: float
    margins: dict[str, float] = field(default_factory=lambda: dict(lut=0.10, ff=0.15, bram=0.05, dsp=0.05))

    def usable(self) -> ResourceVector:
        m = self.margins
        return ResourceVector(self.lut * (1 - m.get('lut', 0.0)), self.ff * (1 - m.get('ff', 0.0)),
                              self.bram * (1 - m.get('bram', 0.0)), self.dsp * (1 - m.get('dsp', 0.0)))

    def fits(self, used: ResourceVector) -> bool:
        u = self.usable()
        return used.lut <= u.lut and used.ff <= u.ff and used.bram <= u.bram and used.dsp <= u.dsp

    def binding(self, used: ResourceVector) -> list[str]:
        """Resources that exceed their usable budget (empty means it fits)."""
        u = self.usable()
        out = []
        for r in ('lut', 'ff', 'bram', 'dsp'):
            if getattr(used, r) > getattr(u, r):
                out.append(r)
        return out


@dataclass(frozen=True)
class ResourceModel:
    """Calibrated LUT/FF/BRAM/DSP predictor for one (model, part, clock)."""

    a_lut: float
    b_lut: float
    a_ff: float
    b_ff: float
    kappa_lut: float  # LUT removed per unit of promoted-adder op.cost
    dsp_per_adder: float  # DSP inference rate of promoted adders
    latency_cutoff: float
    synth_to_route_lut: float = SYNTH_TO_ROUTE_LUT
    synth_to_route_ff: float = SYNTH_TO_ROUTE_FF
    part_name: str = ''
    clock_period: float = 0.0

    def predict_marked(self, comb_marked: CombLogic, relaxed: bool = False) -> ResourceVector:
        """Predict route resources for an already-marked ``CombLogic``."""
        cost = comb_marked.cost
        s_dsp, n_dsp = dsp_adder_promotions(comb_marked)
        reg_bits, n_stages = pipeline_features(comb_marked, self.latency_cutoff, relaxed=relaxed)
        lut_synth = self.a_lut + self.b_lut * cost - self.kappa_lut * s_dsp
        ff_synth = self.a_ff + self.b_ff * reg_bits
        return ResourceVector(
            lut=lut_synth * self.synth_to_route_lut,
            ff=ff_synth * self.synth_to_route_ff,
            bram=bram_tiles(comb_marked, self.latency_cutoff, relaxed=relaxed),
            dsp=self.dsp_per_adder * n_dsp,
            latency=n_stages,
        )

    def predict(self, comb_base: CombLogic, config: MarkConfig) -> ResourceVector:
        """Predict route resources for ``comb_base`` under a mark ``config``."""
        return self.predict_marked(config.apply(comb_base, self.latency_cutoff), relaxed=config.relaxed)

    def __repr__(self) -> str:
        return (f'ResourceModel(part={self.part_name!r}, clk={self.clock_period}, cutoff={self.latency_cutoff}\n'
                f'  LUT*  = {self.a_lut:.0f} + {self.b_lut:.4f}*cost - {self.kappa_lut:.4f}*dsp_adder_cost  (route x{self.synth_to_route_lut})\n'
                f'  FF*   = {self.a_ff:.0f} + {self.b_ff:.4f}*reg_bits  (route x{self.synth_to_route_ff})\n'
                f'  BRAM  = exact RAMB18/RAMB36 tiles from IR geometry\n'
                f'  DSP   = {self.dsp_per_adder:.4f} * n_promoted_adders)')


def anchor_configs(
    bram_floor: tuple[int, int] = BRAM_FLOOR, bo_cal: int = 11, relaxed: bool = False
) -> dict[str, MarkConfig]:
    """The three synth-only calibration anchors: the unmarked baseline and the
    bram-max config span the LUT/FF lines; the DSP config fixes the DSP
    inference rate and the LUT saving. ``relaxed`` must match the staging of
    the candidates the calibration will serve."""
    return {
        'A0_baseline': MarkConfig(relaxed=relaxed),
        'A1_bram_max': MarkConfig(bram_thr=bram_floor, relaxed=relaxed),
        'A2_dsp_cal': MarkConfig(dsp_bo=bo_cal, dsp_clocked=False, relaxed=relaxed),
    }


def calibrate_from_synth(
    comb_base: CombLogic,
    latency_cutoff: float,
    anchors: dict[str, MarkConfig],
    measured: dict[str, dict[str, float]],
    *,
    part_name: str = '',
    clock_period: float = 0.0,
    synth_to_route_lut: float = SYNTH_TO_ROUTE_LUT,
    synth_to_route_ff: float = SYNTH_TO_ROUTE_FF,
) -> ResourceModel:
    """Build a :class:`ResourceModel` from measured anchor synth numbers.

    ``measured`` maps each anchor label to its post-synth
    ``dict(lut=, ff=, bram=, dsp=)``. Anchors that promote no DSP adders define
    the LUT/FF lines (least squares, so more than two anchors sharpen the fit);
    DSP anchors fix the LUT saving and the DSP inference rate. No Vivado is
    invoked here.
    """
    feats: dict[str, dict[str, float]] = {}
    for label, cfg in anchors.items():
        marked = cfg.apply(comb_base, latency_cutoff)
        s_dsp, n_dsp = dsp_adder_promotions(marked)
        reg_bits, _ = pipeline_features(marked, latency_cutoff, relaxed=cfg.relaxed)
        feats[label] = dict(cost=marked.cost, reg_bits=reg_bits, s_dsp=s_dsp, n_dsp=n_dsp)

    line_labels = [l for l, cfg in anchors.items() if cfg.dsp_bo is None]
    dsp_labels = [l for l, cfg in anchors.items() if cfg.dsp_bo is not None]
    if len(line_labels) < 2:
        raise ValueError('need >=2 non-DSP anchors (e.g. baseline + bram-max) for the LUT/FF lines')

    def _line(xs: list[float], ys: list[float]) -> tuple[float, float]:
        A = np.vstack([np.asarray(xs), np.ones(len(xs))]).T
        b, a = np.linalg.lstsq(A, np.asarray(ys), rcond=None)[0]
        return float(a), float(b)

    a_lut, b_lut = _line([feats[l]['cost'] for l in line_labels],
                         [measured[l]['lut'] for l in line_labels])
    a_ff, b_ff = _line([feats[l]['reg_bits'] for l in line_labels],
                       [measured[l]['ff'] for l in line_labels])

    kappas, rates = [], []
    for l in dsp_labels:
        s_dsp, n_dsp = feats[l]['s_dsp'], feats[l]['n_dsp']
        if n_dsp == 0 or s_dsp == 0:
            continue
        line_lut = a_lut + b_lut * feats[l]['cost']
        kappas.append((line_lut - measured[l]['lut']) / s_dsp)
        rates.append(measured[l]['dsp'] / n_dsp)
    kappa_lut = float(np.mean(kappas)) if kappas else 0.0
    dsp_per_adder = float(np.mean(rates)) if rates else 0.0

    return ResourceModel(
        a_lut=a_lut, b_lut=b_lut, a_ff=a_ff, b_ff=b_ff,
        kappa_lut=kappa_lut, dsp_per_adder=dsp_per_adder,
        latency_cutoff=latency_cutoff, part_name=part_name, clock_period=clock_period,
        synth_to_route_lut=synth_to_route_lut, synth_to_route_ff=synth_to_route_ff,
    )


def calibrate(
    comb_base: CombLogic,
    part_name: str,
    vivado_settings: str,
    *,
    clock_period: float = 4.0,
    latency_cutoff: float = 3.0,
    clock_uncertainty: float = 0.0,
    bram_floor: tuple[int, int] = BRAM_FLOOR,
    bo_cal: int = 11,
    model_name: str = 'jsc',
    work_dir: str | None = None,
    max_parallel: int = 3,
    verbose: bool = True,
    relaxed: bool = False,
) -> ResourceModel:
    """Run the synth-only anchors in Vivado and return a calibrated model.

    Each anchor build stops after ``synth_design`` and the post-synth
    utilization report, so it completes even for an anchor that over-promotes
    BRAM and could never place.

    Parameters
    ----------
    comb_base : CombLogic
        The traced, unmarked base model.
    part_name : str
        Target part, e.g. ``'xcau20p-sfvb784-2-e'``.
    vivado_settings : str
        Path to ``settings64.sh`` to source before invoking Vivado.
    clock_period, latency_cutoff, clock_uncertainty : float
        Build target; the model is valid for this clock.
    bram_floor : tuple[int, int]
        Minimum lookup geometry the bram-max anchor promotes.
    bo_cal : int
        Adder ``bw_out`` threshold for the DSP calibration anchor.
    work_dir : str | None
        Scratch directory for the anchor projects (a temp dir if ``None``).
    max_parallel : int
        Concurrent Vivado synth jobs.

    Returns
    -------
    ResourceModel
    """
    import tempfile
    from ._vivado import run_synth_only_projects

    anchors = anchor_configs(bram_floor=bram_floor, bo_cal=bo_cal, relaxed=relaxed)
    work = work_dir or tempfile.mkdtemp(prefix='da4ml_calib_')
    measured = run_synth_only_projects(
        {label: cfg.apply(comb_base, latency_cutoff) for label, cfg in anchors.items()},
        work_dir=work, part_name=part_name, model_name=model_name,
        clock_period=clock_period, latency_cutoff=latency_cutoff,
        clock_uncertainty=clock_uncertainty, vivado_settings=vivado_settings,
        max_parallel=max_parallel, verbose=verbose, relaxed=relaxed,
    )
    model = calibrate_from_synth(
        comb_base, latency_cutoff, anchors, measured,
        part_name=part_name, clock_period=clock_period,
    )
    if verbose:
        print(model)
    return model
