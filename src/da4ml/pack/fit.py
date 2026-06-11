from dataclasses import dataclass
from typing import Sequence

from ..types import CombLogic
from .resource_model import (
    BRAM_FLOOR,
    MarkConfig,
    ResourceBudget,
    ResourceModel,
    ResourceVector,
    calibrate,
)

_OBJ_ATTR = dict(min_lut='lut', min_ff='ff', min_bram='bram', min_dsp='dsp', min_latency='latency')


def default_candidates(
    bram_floor: tuple[int, int] = BRAM_FLOOR,
    bram_hi: int = 10,
    dsp_bos: Sequence[int] = (11, 13, 15),
    relaxed: bool = False,
) -> list[MarkConfig]:
    """Default predicate sweep: the unmarked baseline, a grid of BRAM-only
    thresholds, and BRAM + combinational-DSP combinations for BRAM-scarce
    devices. Evaluating a candidate is a prediction only; no Vivado runs.
    ``relaxed`` applies relaxed staging to every candidate."""
    lo_i, lo_o = bram_floor
    configs: list[MarkConfig] = [MarkConfig(relaxed=relaxed)]
    for bi in range(lo_i, bram_hi + 1):
        for bo in range(lo_o, bram_hi + 1):
            configs.append(MarkConfig(bram_thr=(bi, bo), relaxed=relaxed))
    for bi in (8, 9, 10):
        for bo in (6, 8, 10):
            for dsp_bo in dsp_bos:
                configs.append(MarkConfig(bram_thr=(bi, bo), dsp_bo=dsp_bo, dsp_clocked=False, relaxed=relaxed))
    return configs


@dataclass(frozen=True)
class Candidate:
    config: MarkConfig
    predicted: ResourceVector


@dataclass
class FitResult:
    """Outcome of :func:`fit_model`. ``predicted`` is per model instance;
    ``total`` (predicted * ``n_instances``) is what must fit the budget."""

    config: MarkConfig | None
    predicted: ResourceVector | None
    feasible: bool
    binding: list[str]
    model: ResourceModel
    budget: ResourceBudget
    front: list[Candidate]
    n_instances: int = 1
    confirm: dict[str, float] | None = None

    @property
    def total(self) -> ResourceVector | None:
        return self.predicted * self.n_instances if self.predicted is not None else None

    def summary(self) -> str:
        if not self.feasible or self.config is None:
            return f'INFEASIBLE: no candidate fits; binding resource(s): {self.binding or "?"}'
        p, B = self.total, self.budget
        n = f' (x{self.n_instances})' if self.n_instances != 1 else ''
        line = (f'FIT: {self.config.name}{n}\n'
                f'  predicted (route): LUT {p.lut:.0f} ({p.lut / B.lut * 100:.0f}%)  '
                f'FF {p.ff:.0f} ({p.ff / B.ff * 100:.0f}%)  '
                f'BRAM {p.bram:.1f} ({p.bram / B.bram * 100:.0f}%)  '
                f'DSP {p.dsp:.0f} ({p.dsp / B.dsp * 100:.0f}%)  '
                f'latency {p.latency} cyc')
        if self.confirm:
            # The confirm route is one core, so compare against per-model predicted.
            c, pm = self.confirm, self.predicted
            line += ('\n  actual  (1 core): '
                     f'LUT {c["lut"]:.0f} ({(c["lut"] - pm.lut) / pm.lut * 100:+.1f}%)  '
                     f'FF {c["ff"]:.0f} ({(c["ff"] - pm.ff) / pm.ff * 100:+.1f}%)  '
                     f'BRAM {c["bram"]:.1f}  DSP {c["dsp"]:.0f}  '
                     f'Fmax {c.get("fmax", float("nan")):.1f} MHz')
        return line


def build_front(model: ResourceModel, comb_base: CombLogic, configs: Sequence[MarkConfig]) -> list[Candidate]:
    """Predict (LUT, FF, BRAM, DSP, latency) for every candidate predicate."""
    return [Candidate(cfg, model.predict(comb_base, cfg)) for cfg in configs]


def select_best(
    front: Sequence[Candidate],
    budget: ResourceBudget,
    objective: Sequence[str] = ('min_dsp', 'min_bram'),
    n_instances: int = 1,
) -> Candidate | None:
    """Lexicographically-best candidate whose ``n_instances`` copies fit.

    The default objective minimises DSP first, then BRAM: DSPs cost the most
    Fmax and latency, so a BRAM-backed fit is preferred when available.
    """
    feasible = [c for c in front if budget.fits(c.predicted * n_instances)]
    if not feasible:
        return None
    keys = [_OBJ_ATTR[o] for o in objective] + ['lut', 'bram', 'dsp', 'ff']
    return min(feasible, key=lambda c: tuple(getattr(c.predicted, k) for k in keys))


def fit_model(
    comb_base: CombLogic,
    budget: ResourceBudget | dict[str, float],
    *,
    part_name: str | None = None,
    vivado_settings: str | None = None,
    model: ResourceModel | None = None,
    clock_period: float = 4.0,
    latency_cutoff: float = 3.0,
    clock_uncertainty: float = 0.0,
    objective: Sequence[str] = ('min_dsp', 'min_bram'),
    candidates: Sequence[MarkConfig] | None = None,
    n_instances: int = 1,
    confirm: bool = False,
    work_dir: str | None = None,
    model_name: str = 'jsc',
    max_parallel: int = 3,
    verbose: bool = True,
    relaxed: bool = False,
) -> FitResult:
    """Choose the mark predicate that best fits ``comb_base`` onto a device.

    Either pass a pre-calibrated ``model`` (no Vivado is invoked), or pass
    ``part_name`` and ``vivado_settings`` to run the synth-only calibration
    anchors first. The candidate search itself is prediction only; set
    ``confirm=True`` to validate the selected configuration with one full
    place-and-route.

    Parameters
    ----------
    comb_base : CombLogic
        Traced, unmarked base model.
    budget : ResourceBudget | dict
        Device capacity ``dict(lut=, ff=, bram=, dsp=)`` or a ready
        :class:`ResourceBudget`.
    model : ResourceModel, optional
        Reuse a calibration instead of running Vivado anchors.
    objective : sequence of str
        Lexicographic order over ``min_dsp/min_bram/min_lut/min_ff/min_latency``.
    n_instances : int
        Fit ``n`` identical copies of this model.
    confirm : bool
        Run one full route on the winner and attach measured resources/Fmax.
    relaxed : bool
        Use relaxed staging for the calibration anchors, the default
        candidates, and the confirming build. Explicitly passed
        ``candidates`` keep their own flag; the calibration must match
        the candidates' staging mode.

    Returns
    -------
    FitResult
    """
    if isinstance(budget, dict):
        budget = ResourceBudget(**budget)

    if model is None:
        if not (part_name and vivado_settings):
            raise ValueError('pass either a calibrated `model=` or both `part_name=` and `vivado_settings=`')
        model = calibrate(
            comb_base, part_name=part_name, vivado_settings=vivado_settings,
            clock_period=clock_period, latency_cutoff=latency_cutoff,
            clock_uncertainty=clock_uncertainty, model_name=model_name,
            work_dir=work_dir, max_parallel=max_parallel, verbose=verbose,
            relaxed=relaxed,
        )

    configs = list(candidates) if candidates is not None else default_candidates(bram_floor=BRAM_FLOOR, relaxed=relaxed)
    front = build_front(model, comb_base, configs)
    best = select_best(front, budget, objective, n_instances=n_instances)

    if best is None:
        # Report what binds at the lowest-LUT (most offloaded) candidate.
        cheapest = min(front, key=lambda c: c.predicted.lut)
        binding = budget.binding(cheapest.predicted * n_instances)
        result = FitResult(None, None, False, binding, model, budget, front, n_instances=n_instances)
        if verbose:
            print(result.summary())
        return result

    result = FitResult(best.config, best.predicted, True, [], model, budget, front, n_instances=n_instances)

    if confirm:
        import tempfile
        from ._vivado import run_route
        marked = best.config.apply(comb_base, latency_cutoff)
        work = work_dir or tempfile.mkdtemp(prefix='da4ml_confirm_')
        result.confirm = run_route(
            marked, work_dir=work, part_name=model.part_name or part_name,
            model_name=model_name, clock_period=clock_period, latency_cutoff=latency_cutoff,
            clock_uncertainty=clock_uncertainty, vivado_settings=vivado_settings, verbose=verbose,
            relaxed=best.config.relaxed,
        )
    if verbose:
        print(result.summary())
    return result


@dataclass
class ModelSpec:
    """One model in a multi-model pack: its base logic, calibration, and policy."""

    comb_base: CombLogic
    model: ResourceModel
    n_instances: int = 1
    priority: str = 'balanced'  # 'latency' | 'balanced' | 'area'
    max_cycles: int | None = None


def pack(
    models: Sequence[ModelSpec],
    budget: ResourceBudget | dict[str, float],
    *,
    objective: Sequence[str] = ('min_dsp', 'min_bram'),
    candidates: Sequence[MarkConfig] | None = None,
):
    """Pack models onto one shared budget. Only the single-model case is
    implemented; K>1 requires a multiple-choice-knapsack selection over the
    per-model fronts and a packed top-level wrapper."""
    if isinstance(budget, dict):
        budget = ResourceBudget(**budget)

    if len(models) == 1:
        spec = models[0]
        front = build_front(spec.model, spec.comb_base, candidates or default_candidates())
        best = select_best(front, budget, objective, n_instances=spec.n_instances)
        return FitResult(
            best.config if best else None,
            best.predicted if best else None,
            best is not None,
            [] if best else budget.binding(min(front, key=lambda c: c.predicted.lut).predicted * spec.n_instances),
            spec.model, budget, front, n_instances=spec.n_instances,
        )

    raise NotImplementedError('multi-model (K>1) packing is not implemented')
