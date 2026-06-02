import typing
from collections.abc import Callable
from math import ceil, log2
from typing import TypedDict

import numpy as np

from .._binary import kernel_decompose, solve
from ..types import CombLogic, Op, QInterval

if typing.TYPE_CHECKING:
    from ..trace import FixedVariableArray


class solver_options_t(TypedDict, total=False):
    method0: str
    method1: str
    hard_dc: int
    decompose_dc: int
    adder_size: int
    carry_size: int
    search_all_decompose_dc: bool
    offload_fn: None | Callable[[np.ndarray, 'FixedVariableArray'], np.ndarray]
    """Mask selecting weights to bypass the CMVM joint CSD optimisation in
    favour of per-weight CSD shift-add (opcodes 0/3/4)."""
    dsp_offload_fn: None | Callable[[np.ndarray, 'FixedVariableArray'], np.ndarray]
    """Mask selecting weights to bypass shift-add decomposition entirely and
    emit as variable-by-constant vmul (opcode 7). The vmul stays
    combinational by default; call :func:`da4ml.trace.mark_dsp` afterwards
    to force clocked DSP placement. See :func:`dsp_offload` for a ready-made
    predicate with budget control."""


def dsp_offload(
    *,
    min_csd_terms: int = 4,
    min_var_bits: int = 6,
    max_const_bits: int = 18,
    max_ops: int | None = None,
) -> Callable[[np.ndarray, 'FixedVariableArray'], np.ndarray]:
    """Build a ``dsp_offload_fn`` that picks the costliest weights first.

    A weight ``w`` against an input of width ``B`` is scored
    ``B * (csd_terms(w) - 1)``, an estimate of the LUTs saved by replacing
    its shift-add chain with a single multiplier. Eligible weights are
    ranked by score; ``max_ops`` caps the cumulative count across all
    matmul calls in this trace, so the returned callable is stateful.

    Parameters
    ----------
    min_csd_terms : int
        Lower bound on the canonical signed-digit term count. ``1`` (pure
        power of two) is always skipped.
    min_var_bits : int
        Skip weights whose input is narrower than this many bits.
    max_const_bits : int
        Skip weights whose signed magnitude exceeds this width.
        ``18`` matches the DSP48E2 B-port.
    max_ops : int | None
        Cumulative offload budget across all calls. ``None`` is unbounded.
    """
    from ..trace.fixed_variable import to_csd_powers

    remaining: list[float] = [float('inf') if max_ops is None else float(max_ops)]

    def _offload(cm: np.ndarray, v: 'FixedVariableArray') -> np.ndarray:
        if remaining[0] <= 0:
            return np.zeros_like(cm, dtype=bool)

        var_bws = np.array([sum(_v.kif) for _v in v._vars.ravel()], dtype=np.int32)
        if var_bws.shape[0] != cm.shape[0]:
            return np.zeros_like(cm, dtype=bool)

        n_in, n_out = cm.shape
        costs = np.zeros_like(cm, dtype=np.float64)
        for i in range(n_in):
            if var_bws[i] < min_var_bits:
                continue
            for j in range(n_out):
                c = float(cm[i, j])
                if c == 0.0 or abs(c) < 1e-30:
                    continue
                n_csd = sum(1 for _ in to_csd_powers(c))
                if n_csd < min_csd_terms:
                    continue
                f_bits = 0
                cc = c
                while cc != int(cc) and f_bits < 32:
                    cc *= 2
                    f_bits += 1
                i_bits = max(0, ceil(log2(abs(c) + 2.0 ** -f_bits)))
                const_bw = 1 + i_bits + f_bits  # signed two's-complement width
                if const_bw > max_const_bits:
                    continue
                costs[i, j] = float(var_bws[i] * (n_csd - 1))

        if not np.any(costs > 0):
            return np.zeros_like(cm, dtype=bool)

        flat_idx = np.argsort(-costs.ravel(), kind='stable')
        n_qualify = int((costs.ravel() > 0).sum())
        rem = remaining[0]
        n_take = n_qualify if rem == float('inf') else min(n_qualify, int(rem))
        mask = np.zeros(cm.size, dtype=bool)
        mask[flat_idx[:n_take]] = True
        remaining[0] = rem - n_take
        return mask.reshape(cm.shape)

    return _offload


__all__ = ['solve', 'QInterval', 'Op', 'CombLogic', 'kernel_decompose', 'dsp_offload']
