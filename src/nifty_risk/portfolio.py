"""Walk-forward portfolios: equal weight, minimum variance, maximum Sharpe."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

DAYS = 252          # trading days in a year
LOOKBACK = 504      # two years of history used at each rebalance
RISK_FREE = 0.06    # assumed yearly risk-free rate
MAX_WEIGHT = 0.25   # no more than 25% in one stock
COST = 0.001        # 0.1% of the value traded


def _solve(objective, gradient, n, max_weight):
    result = minimize(
        objective, np.full(n, 1 / n), jac=gradient, method="SLSQP",
        bounds=[(0, max_weight)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                     "jac": lambda w: np.ones(n)},
        options={"maxiter": 500, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Optimiser failed: {result.message}")
    weights = result.x.clip(0)
    return weights / weights.sum()


def min_variance(cov, max_weight=MAX_WEIGHT):
    # Dividing by the average variance keeps the numbers near 1.
    scaled = cov / np.diag(cov).mean()
    return _solve(lambda w: w @ scaled @ w, lambda w: 2 * scaled @ w,
                  len(cov), max_weight)


def max_sharpe(mean, cov, max_weight=MAX_WEIGHT, risk_free=RISK_FREE):
    """Highest expected (return - risk-free) per unit of risk."""
    excess = mean - risk_free

    def negative_sharpe(w):
        return -(w @ excess) / np.sqrt(w @ cov @ w)

    def gradient(w):
        vol = np.sqrt(w @ cov @ w)
        return -excess / vol + (w @ excess) * (cov @ w) / vol ** 3

    return _solve(negative_sharpe, gradient, len(mean), max_weight)


def estimate(history):
    """Yearly mean and covariance, using only the past.

    Ledoit-Wolf pulls extreme covariances towards the average, because the
    most extreme estimates are usually the most wrong.
    """
    cov = LedoitWolf().fit(history.to_numpy()).covariance_ * DAYS
    return history.mean().to_numpy() * DAYS, cov


def walk_forward(returns, lookback=LOOKBACK, max_weight=MAX_WEIGHT,
                 cost=COST):
    """Rebalance on the first trading day of each month.

    Weights use returns up to the previous day only. Between rebalances they
    drift with prices, as they would in a real account.
    """
    month = returns.index.to_period("M")
    starts = [i for i in range(lookback, len(returns))
              if month[i] != month[i - 1]]
    n = returns.shape[1]
    names = ("equal_weight", "min_variance", "max_sharpe")
    held = {name: np.zeros(n) for name in names}
    daily = {name: [] for name in names}
    promised, turnover = [], {name: [] for name in names}
    weights_log = {name: [] for name in names}

    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(returns)
        mean, cov = estimate(returns.iloc[start - lookback:start])
        targets = {
            "equal_weight": np.full(n, 1 / n),
            "min_variance": min_variance(cov, max_weight),
            "max_sharpe": max_sharpe(mean, cov, max_weight),
        }
        w = targets["max_sharpe"]
        promised.append((w @ mean - RISK_FREE) / np.sqrt(w @ cov @ w))
        block = returns.iloc[start:end].to_numpy()
        for name, target in targets.items():
            traded = np.abs(target - held[name]).sum()
            turnover[name].append(traded)
            weights_log[name].append(target)
            w = target
            for day, r in enumerate(block):
                gross = 1 + w @ r
                net = gross * (1 - cost * traded) if day == 0 else gross
                daily[name].append(net - 1)
                w = w * (1 + r) / gross
            held[name] = w
    dates = returns.index[starts[0]:]
    rebalances = returns.index[starts]
    return {
        "returns": pd.DataFrame(daily, index=dates),
        "promised_sharpe": pd.Series(promised, index=rebalances),
        # The first purchase is not turnover between portfolios.
        "yearly_turnover": {k: float(np.mean(v[1:]) * 12)
                            for k, v in turnover.items()},
        "weights": {k: pd.DataFrame(v, index=rebalances,
                                    columns=returns.columns)
                    for k, v in weights_log.items()},
    }


def performance(daily):
    wealth = (1 + daily).cumprod()
    vol = daily.std() * np.sqrt(DAYS)
    peak = np.maximum(wealth.cummax(), 1.0)
    return {
        "yearly_return": float(wealth.iloc[-1] ** (DAYS / len(daily)) - 1),
        "volatility": float(vol),
        "sharpe": float((daily.mean() * DAYS - RISK_FREE) / vol),
        "max_drawdown": float((wealth / peak - 1).min()),
    }


def bootstrap_difference(daily, a, b, stat, draws=2000, block=21, seed=0):
    """95% interval for stat(a) - stat(b), resampling month-long blocks."""
    rng = np.random.default_rng(seed)
    x, n = daily[[a, b]].to_numpy(), len(daily)
    offsets = np.arange(block)
    diffs = []
    for _ in range(draws):
        starts = rng.integers(0, n, n // block + 1)
        rows = ((starts[:, None] + offsets) % n).ravel()[:n]
        diffs.append(stat(x[rows, 0]) - stat(x[rows, 1]))
    return [float(q) for q in np.percentile(diffs, [2.5, 97.5])]


def sharpe(x):
    return (x.mean() * DAYS - RISK_FREE) / (x.std() * np.sqrt(DAYS))
