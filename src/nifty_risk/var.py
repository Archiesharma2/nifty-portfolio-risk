"""One-day 99% Value at Risk: four models and two honesty tests.

A 99% VaR of 3% says: on 99 days out of 100 we should lose less than 3%.
A "breach" is a day when the loss was bigger than that.
"""
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import chi2, norm
from scipy.stats import t as student_t

LEVEL = 0.01
WINDOW = 500    # days of history
REFIT = 21      # GARCH parameters are re-estimated monthly
DECAY = 0.94    # RiskMetrics weight on yesterday's variance


def historical(r, window=WINDOW):
    """The 1st percentile of recent returns. No formula assumed."""
    return -r.rolling(window).quantile(LEVEL).shift(1)


def normal(r, window=WINDOW):
    """Assumes bell-curve returns with slowly changing risk."""
    past = r.rolling(window)
    return -(past.mean() + norm.ppf(LEVEL) * past.std()).shift(1)


def ewma(r, window=WINDOW):
    """Bell curve, but recent days count more, so risk reacts quickly."""
    variance = np.empty(len(r))
    variance[0] = r.iloc[:window].var()
    values = r.to_numpy()
    for i in range(1, len(r)):
        variance[i] = (DECAY * variance[i - 1]
                       + (1 - DECAY) * values[i - 1] ** 2)
    out = pd.Series(-norm.ppf(LEVEL) * np.sqrt(variance), index=r.index)
    out.iloc[:window] = np.nan
    return out


def garch_t(r, window=WINDOW, refit=REFIT):
    """Volatility clusters (GARCH) and extreme days are common (Student-t)."""
    x = r.to_numpy() * 100  # percentages help the optimiser
    out = np.full(len(x), np.nan)
    for start in range(window, len(x), refit):
        fit = arch_model(x[start - window:start], mean="Constant",
                         vol="GARCH", p=1, q=1, dist="t").fit(
                             disp="off", show_warning=False)
        mu, omega, alpha, beta, nu = fit.params.to_numpy()
        # Rescaled so that the Student-t has a variance of 1.
        quantile = student_t.ppf(LEVEL, nu) * np.sqrt((nu - 2) / nu)
        variance = fit.conditional_volatility[-1] ** 2
        for i in range(start, min(start + refit, len(x))):
            variance = (omega + alpha * (x[i - 1] - mu) ** 2
                        + beta * variance)
            out[i] = -(mu + quantile * np.sqrt(variance)) / 100
    return pd.Series(out, index=r.index)


MODELS = {"historical": historical, "normal": normal,
          "ewma": ewma, "garch_t": garch_t}


def _loglik(p, hits, total):
    """log(p^hits * (1-p)^misses), where 0 * log(0) counts as 0."""
    out = 0.0
    if hits:
        out += hits * np.log(p)
    if total - hits:
        out += (total - hits) * np.log(1 - p)
    return out


def kupiec(breach, level=LEVEL):
    """Are there about the right NUMBER of breaches? p < 0.05 means no."""
    n, hits = len(breach), int(np.sum(breach))
    lr = -2 * (_loglik(level, hits, n) - _loglik(hits / n, hits, n))
    return float(chi2.sf(max(lr, 0), 1))


def christoffersen(breach):
    """Are breaches INDEPENDENT, or do they cluster? p < 0.05 = cluster."""
    b = np.asarray(breach, dtype=int)
    today, tomorrow = b[:-1], b[1:]
    calm, stressed = tomorrow[today == 0], tomorrow[today == 1]
    pooled = tomorrow.mean()
    separate = sum(_loglik(g.mean(), g.sum(), len(g))
                   for g in (calm, stressed) if len(g))
    lr = -2 * (_loglik(pooled, tomorrow.sum(), len(tomorrow)) - separate)
    return float(chi2.sf(max(lr, 0), 1))


def backtest(r, window=WINDOW):
    var = pd.DataFrame({k: f(r, window) for k, f in MODELS.items()})
    var = var.iloc[window:]
    rows = {}
    for name in var:
        breach = (r.loc[var.index] < -var[name]).to_numpy()
        k, c = kupiec(breach), christoffersen(breach)
        rows[name] = {
            "days": len(breach), "breaches": int(breach.sum()),
            "expected": len(breach) * LEVEL,
            "average_var": float(var[name].mean()),
            "kupiec_p": k, "christoffersen_p": c,
            "passes_both": bool(k > 0.05 and c > 0.05),
        }
    return var, pd.DataFrame(rows).T
