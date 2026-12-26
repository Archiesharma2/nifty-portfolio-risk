"""Run the whole project: python -m nifty_risk.pipeline"""
import json

from . import portfolio, var
from .prices import (RIGHTS_ISSUES, ROOT, SPLITS_AND_BONUSES, load_raw,
                     load_returns)


def run():
    returns = load_returns()
    walk = portfolio.walk_forward(returns)
    daily = walk["returns"]
    stats = {name: portfolio.performance(daily[name]) for name in daily}
    # Risk is measured on a fixed equal-weight mix over the full history.
    equal = returns.mean(axis=1)
    var_series, var_table = var.backtest(equal)
    promised = float(walk["promised_sharpe"].mean())
    results = {
        "data": {"stocks": returns.shape[1], "days": len(load_raw()),
                 "splits_and_bonuses_fixed": len(SPLITS_AND_BONUSES),
                 "rights_issues_fixed": len(RIGHTS_ISSUES)},
        "backtest_start": str(daily.index[0].date()),
        "backtest_end": str(daily.index[-1].date()),
        "performance": stats,
        "yearly_turnover": walk["yearly_turnover"],
        "min_variance_vol_vs_equal": stats["min_variance"]["volatility"]
        / stats["equal_weight"]["volatility"] - 1,
        "max_sharpe_promised": promised,
        "max_sharpe_delivered": stats["max_sharpe"]["sharpe"],
        "delivered_share_of_promise":
            stats["max_sharpe"]["sharpe"] / promised,
        "sharpe_difference_95ci_vs_equal": {
            name: portfolio.bootstrap_difference(
                daily, name, "equal_weight", portfolio.sharpe)
            for name in ("min_variance", "max_sharpe")},
        "var_99": var_table.to_dict("index"),
    }
    return {"results": results, "returns": returns, "walk": walk,
            "equal": equal, "var": var_series, "var_table": var_table}


if __name__ == "__main__":
    results = run()["results"]
    (ROOT / "reports" / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
