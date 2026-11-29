import numpy as np
import pytest

import lightgbm as lgb
from lightgbm.comparisons import ComparisonPlan, discover_comparisons


def test_transform_comparison_rules_and_preserve_missing():
    data = np.array([[3, 2, 0], [2, 3, 0], [2, 2, 0], [3, 2, 1], [np.nan, 2, 0], [3, 2, np.inf]])
    rules = ((0, 0, 1, 0), (1, 0, 1, 0), (2, 0, 1, 0), (3, 0, 1, 2))
    plan = ComparisonPlan(n_features=3, rules=rules)
    expected = [[1, 0, 1, 1], [0, 1, -1, 0], [0, 0, 0, 0], [1, 0, 1, 0], [np.nan] * 4, [1, 0, 1, np.nan]]
    np.testing.assert_array_equal(plan.transform(data, batch_size=2), expected)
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
