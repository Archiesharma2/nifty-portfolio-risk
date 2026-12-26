import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from scipy.stats import t as student_t

from nifty_risk import portfolio, var
from nifty_risk.prices import (
    RIGHTS_ISSUES, SPLITS_AND_BONUSES, adjust, load_raw, load_returns,
    rights_factor)


@pytest.fixture(scope="module")
def returns():
    return load_returns()


def test_data_is_complete():
    raw = load_raw()
    assert raw.shape == (2434, 15)
    assert not raw.isna().any().any()
    assert raw.index.is_monotonic_increasing and raw.index.is_unique


def test_every_event_was_a_fake_crash_and_is_now_a_normal_day():
    raw, fixed = load_raw().pct_change(), load_returns()
    events = SPLITS_AND_BONUSES + [e[:2] for e in RIGHTS_ISSUES]
    for stock, day, *_ in events:
        assert abs(fixed.loc[day, stock]) < 0.06, (stock, day)
        assert raw.loc[day, stock] < fixed.loc[day, stock]


def test_adjustment_changes_nothing_except_event_days():
    raw, fixed = load_raw(), adjust(load_raw())
    changed = (raw.pct_change() - fixed.pct_change()).abs() > 1e-9
    assert changed.sum().sum() == len(SPLITS_AND_BONUSES) + len(RIGHTS_ISSUES)
    pd.testing.assert_series_equal(raw.iloc[-1], fixed.iloc[-1])


def test_no_unexplained_crash_is_left(returns):
    assert returns.min().min() > -0.25


def test_rights_factor_by_hand():
    # Hold 1 share at 100, buy 1 at 50: two shares worth 75 each.
    assert rights_factor(100, 1, 1, 50) == pytest.approx(100 / 75)


def test_min_variance_matches_the_two_asset_formula():
    cov = np.array([[0.04, 0.006], [0.006, 0.09]])
    expected = (0.09 - 0.006) / (0.04 + 0.09 - 2 * 0.006)
    weights = portfolio.min_variance(cov, max_weight=1)
    np.testing.assert_allclose(weights, [expected, 1 - expected], atol=1e-4)


def test_max_sharpe_matches_the_textbook_formula():
    mean, cov = np.array([0.12, 0.15]), np.diag([0.04, 0.09])
    raw = np.linalg.solve(cov, mean - 0.06)
    weights = portfolio.max_sharpe(mean, cov, max_weight=1)
    np.testing.assert_allclose(weights, raw / raw.sum(), atol=1e-4)


def test_weights_obey_the_rules(returns):
    walk = portfolio.walk_forward(returns.iloc[:700])
    for table in walk["weights"].values():
        np.testing.assert_allclose(table.sum(axis=1), 1)
        assert table.min().min() >= 0
        assert table.max().max() <= 0.25 + 1e-6


def test_portfolio_cannot_see_the_future(returns):
    """Changing later returns must not change earlier results."""
    short = returns.iloc[:700]
    changed = short.copy()
    changed.iloc[650:] = 0.01
    a = portfolio.walk_forward(short)["returns"]
    b = portfolio.walk_forward(changed)["returns"]
    before = a.index < short.index[650]
    assert before.sum() > 100
    pd.testing.assert_frame_equal(a[before], b[before])
    assert not a[~before].equals(b[~before])


def test_var_cannot_see_the_future(returns):
    r = returns.mean(axis=1).iloc[:600]
    changed = r.copy()
    changed.iloc[560:] = -0.10
    for name, model in var.MODELS.items():
        # The forecast for day 560 only uses days before it.
        np.testing.assert_allclose(
            model(r).iloc[500:561], model(changed).iloc[500:561],
            err_msg=name)


def test_kupiec_by_hand():
    exact = np.zeros(1000, bool)
    exact[::100] = True
    assert var.kupiec(exact) == pytest.approx(1)
    many = np.zeros(1000, bool)
    many[::25] = True  # 40 breaches when 10 were expected
    assert var.kupiec(many) < 0.001


def test_christoffersen_spots_clusters():
    clustered = np.zeros(1000, bool)
    clustered[500:510] = True
    spread = np.zeros(1000, bool)
    spread[50::100] = True
    assert var.christoffersen(clustered) < 0.001
    assert var.christoffersen(spread) > 0.05


def test_garch_matches_the_arch_library_forecast(returns):
    r = returns.mean(axis=1).iloc[:501]
    fit = arch_model(r.iloc[:500] * 100, mean="Constant", vol="GARCH",
                     p=1, q=1, dist="t").fit(disp="off")
    ahead = fit.forecast(horizon=1, reindex=False)
    nu = fit.params["nu"]
    quantile = student_t.ppf(0.01, nu) * np.sqrt((nu - 2) / nu)
    expected = -(ahead.mean.iloc[0, 0]
                 + quantile * np.sqrt(ahead.variance.iloc[0, 0])) / 100
    assert var.garch_t(r).iloc[500] == pytest.approx(expected, rel=1e-6)
