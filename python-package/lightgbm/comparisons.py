"""Discover numeric comparison features with a bounded, native CPU search."""

import ctypes
import json
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .basic import _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT64, _LIB, _pandas_to_numpy, _safe_call

__all__ = ["ComparisonPlan", "discover_comparisons"]

_DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)
_INT_PTR = ctypes.POINTER(ctypes.c_int32)


def _doubles(array):
    return array.ctypes.data_as(_DOUBLE_PTR)


def _integers(array):
    return array.ctypes.data_as(_INT_PTR)


def _take(data, rows, columns):
    if hasattr(data, "iloc"):
        return _pandas_to_numpy(data.iloc[rows, columns], target_dtype=np.float64)
    return np.asarray(data)[rows][:, columns]


@dataclass(frozen=True)
class ComparisonPlan:
    """Ordered rules to apply to the same schema at training and prediction.

    Each rule contains (operation, A, B, C). Operations 0 through 3 are
    strict greater than, strict less than, difference, and difference greater
    than a third feature. A, B and C are zero-based feature indices.
    """

    n_features: int
    rules: Tuple[Tuple[int, int, int, int], ...]
    feature_names: Optional[Tuple[str, ...]] = None

    def __post_init__(self):
        if self.n_features < 1 or (self.feature_names is not None and len(self.feature_names) != self.n_features):
            raise ValueError("Invalid number of features in comparison plan")
        for op, a, b, c in self.rules:
            if op not in (0, 1, 2, 3) or not (0 <= a < self.n_features and 0 <= b < self.n_features):
                raise ValueError("Invalid comparison operation or operand")
            if op == 3 and not 0 <= c < self.n_features:
                raise ValueError("Invalid third comparison operand")

    def to_json(self):
        """Serialize the schema and selected rules to JSON."""
        return json.dumps({"n_features": self.n_features, "rules": self.rules, "feature_names": self.feature_names})

    @classmethod
    def from_json(cls, value):
        """Restore a previously serialized comparison plan."""
        fields = json.loads(value)
        names = fields["feature_names"]
        return cls(fields["n_features"], tuple(map(tuple, fields["rules"])), None if names is None else tuple(names))

    def transform(self, data, *, batch_size=65536, num_threads=1, dtype=np.float64):
        """Compute the selected columns in bounded batches (NaN propagates)."""
        if len(data.shape) != 2 or data.shape[1] != self.n_features:
            raise ValueError("Unexpected number of input features for comparison plan")
        if self.feature_names is not None and tuple(map(str, getattr(data, "columns", ()))) != self.feature_names:
            raise ValueError("Input features must match the names and order in the comparison plan")
        if batch_size < 1 or num_threads < 1:
            raise ValueError("batch_size and num_threads must be positive")
        if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("Comparison output dtype must be float32 or float64")
        output = np.empty((data.shape[0], len(self.rules)), dtype=dtype, order="F")
        if not self.rules:
            return output
        output_type = _C_API_DTYPE_FLOAT32 if output.dtype == np.float32 else _C_API_DTYPE_FLOAT64

        rules = np.asarray(self.rules, dtype=np.int32).copy()
        operands = sorted({index for op, a, b, c in self.rules for index in ((a, b, c) if op == 3 else (a, b))})
        rules[:, 1:3] = np.searchsorted(operands, rules[:, 1:3])
        triples = rules[:, 0] == 3
        rules[triples, 3] = np.searchsorted(operands, rules[triples, 3])
        for start in range(0, data.shape[0], batch_size):
            rows = slice(start, start + batch_size)
            matrix = np.asfortranarray(_take(data, rows, operands), dtype=np.float64)
            _safe_call(
                _LIB.LGBM_ComparisonTransformTo(
                    len(matrix),
                    len(operands),
                    _doubles(matrix),
                    len(rules),
                    _integers(rules),
                    num_threads,
                    output_type,
                    ctypes.c_int64(len(output)),
                    ctypes.c_void_p(output.ctypes.data + start * output.itemsize),
                )
            )
        return output


def _pair_ends(n):
    ends = np.arange(n, dtype=np.int64)
    return ends * (ends + 1) // 2


def _pair_ranks(ends, ranks):
    right = np.searchsorted(ends, ranks, side="right")
    return zip(ranks - ends[right - 1], right)


def _priority_columns(matrix, gradients, hessians):
    valid_rows = np.isfinite(gradients) & np.isfinite(hessians) & (hessians > 0)
    signal = np.where(valid_rows, gradients, 0.0)
    correlation = np.empty(matrix.shape[1])
    for start in range(0, matrix.shape[1], 64):
        columns = slice(start, start + 64)
        block = matrix[:, columns]
        valid = np.isfinite(block) & valid_rows[:, None]
        centered = np.zeros_like(block)
        means = np.sum(block, axis=0, where=valid) / np.maximum(1, valid.sum(axis=0))
        np.subtract(block, means, out=centered, where=valid)
        norm = np.sqrt(np.einsum("ij,ij->j", centered, centered))
        correlation[columns] = np.abs(np.einsum("ij,i->j", centered, signal)) / np.maximum(norm, np.finfo(float).tiny)
    return np.argsort(-correlation, kind="stable")[:32].tolist()


def _sample_pairs(rng, n, budget, feature_groups, priority):
    total = n * (n - 1) // 2
    budget = min(budget, total)
    chosen = {}
    core_size = len(priority) * (len(priority) - 1) // 2
    for a, b in _pair_ranks(
        _pair_ends(len(priority)), rng.choice(core_size, min(budget // 3, core_size), replace=False)
    ):
        chosen[tuple(sorted((priority[a], priority[b])))] = None
    if feature_groups is not None:
        groups = {}
        for index, group in enumerate(feature_groups):
            if group is not None:
                groups.setdefault(group, []).append(index)
        eligible = [group for group in groups.values() if len(group) >= 2]
        sizes = [len(group) * (len(group) - 1) // 2 for group in eligible]
        ends = np.cumsum([0, *sizes], dtype=np.int64)
        member_ends = [_pair_ends(len(group)) for group in eligible]
        for rank in rng.choice(ends[-1], min(budget // 2, ends[-1]), replace=False):
            group_id = np.searchsorted(ends, rank, side="right") - 1
            members = eligible[group_id]
            a, b = next(_pair_ranks(member_ends[group_id], np.array([rank - ends[group_id]])))
            chosen[(members[a], members[b])] = None
    # The extra draws account for any overlap with the within-group sample.
    for a, b in _pair_ranks(_pair_ends(n), rng.choice(total, budget, replace=False)):
        if len(chosen) == budget:
            break
        chosen[(int(a), int(b))] = None
    return chosen


def _triple_ranks(n, ranks):
    pairs_per_a = (n - 1) * (n - 2) // 2
    for a, (b, c) in zip(ranks // pairs_per_a, _pair_ranks(_pair_ends(n - 1), ranks % pairs_per_a)):
        yield int(a), int(b + (b >= a)), int(c + (c >= a))


def _sample_triples(rng, n, budget, promising_pairs, priority):
    # For A - B > C, swapping B and C describes the same real-valued boundary.
    pairs_per_a = (n - 1) * (n - 2) // 2
    total = n * pairs_per_a
    if total == 0 or budget == 0:
        return
    budget = min(budget, total)
    proposed = {}
    if budget < total:
        core = priority[:8]
        core_size = len(core) * (len(core) - 1) * (len(core) - 2) // 2
        for a, b, c in _triple_ranks(len(core), rng.choice(core_size, min(budget // 3, core_size), replace=False)):
            low, high = sorted((core[b], core[c]))
            proposed[(3, core[a], low, high)] = None
    if promising_pairs and budget < total:
        for index in range(budget):
            if len(proposed) >= budget * 2 // 3:
                break
            a, b = promising_pairs[index % len(promising_pairs)]
            if (index // len(promising_pairs)) % 2:
                a, b = b, a
            c = int(rng.integers(n - 2))
            c += c >= min(a, b)
            c += c >= max(a, b)
            proposed[(3, a, min(b, c), max(b, c))] = None
    ranks = rng.choice(total, budget, replace=False)
    for a, b, c in _triple_ranks(n, ranks):
        if len(proposed) == budget:
            break
        proposed[(3, a, b, c)] = None
    yield from proposed


def _select_rules(rules, scores, max_rules):
    ranked = [iter(np.argsort(-column, kind="stable")) for column in scores.T]
    selected = {}
    order = [0, 0, *range(1, len(ranked))]
    while len(selected) < max_rules:
        previous_count = len(selected)
        for group in order:
            for index in ranked[group]:
                if scores[index, group] <= 0:
                    break
                if index not in selected:
                    selected[index] = tuple(rules[index].tolist())
                    break
            if len(selected) == max_rules:
                break
        if len(selected) == previous_count:
            break
    return tuple(selected.values())


def discover_comparisons(
    data,
    gradients,
    hessians,
    *,
    groups=None,
    feature_groups=None,
    sample_rows=4096,
    pair_budget=2048,
    triple_budget=512,
    max_rules=32,
    min_leaf=16,
    seed=0,
    num_threads=1,
):
    """Rank automatically sampled comparison rules on training gradients.

    Gradients and Hessians describe the objective at a training-only scout
    model's current predictions. Optional groups are zero-based branch IDs
    (up to eight), so a comparison can qualify through local gain. An optional
    group label per feature gives same-unit or same-series pairs priority.
    """
    if len(data.shape) != 2 or min(data.shape) < 1:
        raise ValueError("Expected a nonempty two-dimensional feature matrix")
    if min(sample_rows, max_rules, min_leaf, num_threads) < 1 or min(pair_budget, triple_budget) < 0:
        raise ValueError("Invalid comparison search budget")
    n_rows, n_features = data.shape
    if feature_groups is not None and len(feature_groups) != n_features:
        raise ValueError("feature_groups must have an entry per feature")
    gradients = np.asarray(gradients, dtype=np.float64)
    hessians = np.asarray(hessians, dtype=np.float64)
    if gradients.shape != (n_rows,) or hessians.shape != (n_rows,):
        raise ValueError("Expected one gradient and Hessian per input row")
    if groups is not None:
        groups = np.asarray(groups)
        if (
            groups.shape != (n_rows,)
            or not np.issubdtype(groups.dtype, np.integer)
            or np.any((groups < 0) | (groups > 7))
        ):
            raise ValueError("Expected one integer branch ID (0 through 7) per input row")
    names = tuple(map(str, data.columns)) if hasattr(data, "columns") else None

    rng = np.random.default_rng(seed)
    if n_features < 2 or n_rows < 2 * min_leaf or (not pair_budget and not triple_budget):
        return ComparisonPlan(n_features, (), names)

    rows = np.sort(rng.choice(n_rows, min(n_rows, sample_rows), replace=False))
    matrix = np.asfortranarray(_take(data, rows, slice(None)), dtype=np.float64)
    sample_gradients = np.ascontiguousarray(gradients[rows])
    sample_hessians = np.ascontiguousarray(hessians[rows])
    priority = _priority_columns(matrix, sample_gradients, sample_hessians)
    pairs = _sample_pairs(rng, n_features, pair_budget, feature_groups, priority)
    branch_ids = None
    n_groups = 0
    if groups is not None:
        _, indices = np.unique(groups[rows], return_inverse=True)
        branch_ids = np.ascontiguousarray(indices, dtype=np.int32)
        n_groups = int(branch_ids.max()) + 1

    def screen(candidates):
        rules = np.asarray(candidates, dtype=np.int32).reshape(-1, 4)
        scores = np.empty((len(rules), 1 + n_groups), dtype=np.float64)
        if len(rules):
            _safe_call(
                _LIB.LGBM_ComparisonScore(
                    len(matrix),
                    n_features,
                    _doubles(matrix),
                    _doubles(sample_gradients),
                    _doubles(sample_hessians),
                    None if branch_ids is None else _integers(branch_ids),
                    n_groups,
                    len(rules),
                    _integers(rules),
                    min_leaf,
                    num_threads,
                    _doubles(scores),
                )
            )
        return rules, scores

    pair_rules, pair_scores = screen([(op, a, b, 0) for a, b in pairs for op in range(3)])
    promising_pairs = tuple(
        dict.fromkeys((a, b) for _, a, b, _ in _select_rules(pair_rules, pair_scores, min(max_rules, 32)))
    )
    triple_rules, triple_scores = screen(
        list(_sample_triples(rng, n_features, triple_budget, promising_pairs, priority))
    )
    return ComparisonPlan(
        n_features,
        _select_rules(
            np.concatenate((pair_rules, triple_rules)),
            np.concatenate((pair_scores, triple_scores)),
            max_rules,
        ),
        names,
    )
