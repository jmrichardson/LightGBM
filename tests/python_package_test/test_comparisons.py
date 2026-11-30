import numpy as np
import pytest

import lightgbm as lgb
from lightgbm.comparisons import ComparisonPlan, _doubles, _integers, discover_comparisons


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("batch_size", [1, 4, 10])
def test_transform_comparison_rules_and_preserve_missing(dtype, batch_size):
    data = np.array([[3, 2, 0], [2, 3, 0], [2, 2, 0], [3, 2, 1], [np.nan, 2, 0], [3, 2, np.inf],
                     [1 / 3, 0, 0]])
    rules = ((0, 0, 1, 0), (1, 0, 1, 0), (2, 0, 1, 0), (3, 0, 1, 2))
    plan = ComparisonPlan(n_features=3, rules=rules)
    expected = [[1, 0, 1, 1], [0, 1, -1, 0], [0, 0, 0, 0], [1, 0, 1, 0], [np.nan] * 4, [1, 0, 1, np.nan],
                [1, 0, 1 / 3, 1]]
    actual = plan.transform(data, batch_size=batch_size, dtype=dtype)
    assert actual.dtype == dtype and actual.flags.f_contiguous
    np.testing.assert_array_equal(actual, np.array(expected, dtype=dtype))
    assert ComparisonPlan.from_json(plan.to_json()) == plan
    with pytest.raises(ValueError, match="features"):
        plan.transform(data[:, :2])


@pytest.mark.parametrize("operation", [0, 1, 2, 3])
def test_discovers_and_learns_a_single_comparison(operation):
    rng = np.random.default_rng(52)
    data = np.round(rng.normal(size=(1800, 5)), decimals=1)
    a, b, c = data[:, 1], data[:, 3], data[:, 4]
    rules = (a > b, a < b, a - b > 0.5, a - b > c)
    y = rules[operation].astype(float)
    plan = discover_comparisons(
        data[:1300],
        -y[:1300],
        np.ones(1300),
        pair_budget=10,
        triple_budget=60,
        max_rules=6,
        min_leaf=10,
        num_threads=2,
    )
    if operation == 3:
        assert (3, 1, 3, 4) in plan.rules

    train_x = np.column_stack([data[:1300], plan.transform(data[:1300])])
    test_x = np.column_stack([data[1300:], plan.transform(data[1300:])])
    model = lgb.train(
        {"verbosity": -1, "num_leaves": 3, "learning_rate": 0.3, "num_threads": 2},
        lgb.Dataset(train_x, label=y[:1300]),
        num_boost_round=20,
    )
    assert np.mean((model.predict(test_x, num_threads=2) > 0.5) == y[1300:]) > 0.97


def test_discovery_is_deterministic_and_bounded():
    rng = np.random.default_rng(18)
    data = rng.normal(size=(400, 25))
    residual = rng.normal(size=400)
    kwargs = {
        "groups": np.repeat(np.arange(2), 200),
        "feature_groups": np.repeat(np.arange(5), 5),
        "sample_rows": 170,
        "pair_budget": 17,
        "triple_budget": 11,
        "max_rules": 5,
    }
    one = discover_comparisons(data, residual, np.ones(400), num_threads=1, **kwargs)
    two = discover_comparisons(data, residual, np.ones(400), num_threads=2, **kwargs)
    assert one == two
    assert 0 < len(one.rules) <= 5


def test_branch_scoring_can_find_a_comparison_hidden_at_the_root():
    rng = np.random.default_rng(78)
    first = rng.normal(size=(1000, 6))
    data = np.concatenate((first, first))
    truth = (first[:, 2] > first[:, 5]).astype(float)
    gradients = np.concatenate((truth - 0.5, 0.5 - truth))
    groups = np.repeat(np.arange(2), len(first))
    settings = {"pair_budget": 15, "triple_budget": 0, "max_rules": 3, "min_leaf": 16}
    root = discover_comparisons(data, gradients, np.ones(len(data)), **settings)
    local = discover_comparisons(data, gradients, np.ones(len(data)), groups=groups, **settings)
    assert not root.rules
    assert any(rule[1:3] == (2, 5) for rule in local.rules)


def test_bounded_search_prioritizes_informative_inputs_in_a_wide_matrix():
    rng = np.random.default_rng(18)
    data = rng.normal(size=(4096, 500))
    truth = (data[:, 2] - data[:, 31] > data[:, 29]).astype(float)
    plan = discover_comparisons(data, 0.5 - truth, np.ones(len(data)), num_threads=2)
    assert (3, 2, 29, 31) in plan.rules


def test_difference_screen_ignores_extreme_zero_weight_rows():
    first = np.append(np.linspace(1.0, 2.0, 200), 1e15)
    data = np.column_stack((first, np.zeros(len(first))))
    hessians = np.ones(len(first))
    hessians[-1] = 0.0
    gradients = -(first > 1.5).astype(float) * hessians
    plan = discover_comparisons(data, gradients, hessians, triple_budget=0)
    assert (2, 0, 1, 0) in plan.rules


def test_difference_screen_uses_missing_direction_for_constant_values():
    first = np.repeat([1.0, np.nan], 100)
    data = np.column_stack((first, np.zeros(len(first))))
    gradients = -np.isnan(first).astype(float)
    plan = discover_comparisons(data, gradients, np.ones(len(first)), triple_budget=0)
    assert (2, 0, 1, 0) in plan.rules


def test_finite_split_gain_with_large_gradients_and_hessians():
    first = np.repeat([0.0, 1.0], 100)
    data = np.asfortranarray(np.column_stack((first, 1 - first)))
    gradients = (first - 0.5) * 1e155
    hessians = np.full(len(first), 1e150)
    rule = np.array([[0, 0, 1, 0]], dtype=np.int32)
    score = np.empty(1)
    lgb.basic._safe_call(
        lgb.basic._LIB.LGBM_ComparisonScore(
            len(first),
            2,
            _doubles(data),
            _doubles(gradients),
            _doubles(hessians),
            None,
            0,
            1,
            _integers(rule),
            16,
            1,
            _doubles(score),
        )
    )
    assert score[0] == pytest.approx(5e161)


def test_dataframe_column_order_and_missing_values():
    pd = pytest.importorskip("pandas")
    data = pd.DataFrame({"first": [1.0, 3.0, np.nan], "second": [2.0, 2.0, 1.0]})
    plan = ComparisonPlan(2, ((0, 0, 1, 0),), ("first", "second"))
    np.testing.assert_array_equal(plan.transform(data).ravel(), [0.0, 1.0, np.nan])
    with pytest.raises(ValueError, match="names and order"):
        plan.transform(data[["second", "first"]])


def test_native_score_reports_out_of_range_groups():
    data = np.asfortranarray([[0.0, 1.0], [1.0, 0.0]])
    gradients = np.array([-1.0, 1.0])
    hessians = np.ones(2)
    groups = np.array([0, 1], dtype=np.int32)
    rules = np.array([[0, 0, 1, 0]], dtype=np.int32)
    scores = np.empty(2)
    with pytest.raises(lgb.basic.LightGBMError, match="group id is out of range"):
        lgb.basic._safe_call(
            lgb.basic._LIB.LGBM_ComparisonScore(
                len(data),
                2,
                _doubles(data),
                _doubles(gradients),
                _doubles(hessians),
                _integers(groups),
                1,
                len(rules),
                _integers(rules),
                1,
                2,
                _doubles(scores),
            )
        )


def test_screening_ignores_invalid_objective_rows_for_each_candidate_and_group():
    rng = np.random.default_rng(951)
    data = rng.normal(size=(1200, 3))
    data[::13, 1] = np.nan
    gradient = rng.normal(size=len(data))
    hessian = rng.uniform(0.5, 2, size=len(data))
    group = np.arange(len(data), dtype=np.int32) % 3
    gradient[::17] = np.nan
    hessian[::19] = 0
    hessian[::23] = np.inf
    rules = np.array([(op, 0, 1, 2) for op in range(4)], dtype=np.int32)

    def score(rows):
        X = np.asfortranarray(data[rows])
        values = np.empty((len(rules), 4))
        lgb.basic._safe_call(
            lgb.basic._LIB.LGBM_ComparisonScore(len(X), 3, _doubles(X), _doubles(gradient[rows]),
                                                _doubles(hessian[rows]), _integers(group[rows]), 3,
                                                len(rules), _integers(rules), 4, 2, _doubles(values))
        )
        return values

    active = np.isfinite(gradient) & np.isfinite(hessian) & (hessian > 0)
    np.testing.assert_array_equal(score(slice(None)), score(active))
