"""Resource-aware model fitting.

Calibrates a per-model LUT/FF/BRAM/DSP cost model from a few synth-only Vivado
runs, then selects the mark predicate that fits the model onto a target device
by prediction alone, optionally validated by a single place-and-route.
"""

from .fit import (
    Candidate,
    FitResult,
    ModelSpec,
    build_front,
    default_candidates,
    fit_model,
    pack,
    select_best,
)
from .resource_model import (
    MarkConfig,
    ResourceBudget,
    ResourceModel,
    ResourceVector,
    anchor_configs,
    calibrate,
    calibrate_from_synth,
)

__all__ = [
    'fit_model',
    'pack',
    'calibrate',
    'calibrate_from_synth',
    'build_front',
    'select_best',
    'default_candidates',
    'anchor_configs',
    'MarkConfig',
    'ResourceModel',
    'ResourceVector',
    'ResourceBudget',
    'Candidate',
    'FitResult',
    'ModelSpec',
]
