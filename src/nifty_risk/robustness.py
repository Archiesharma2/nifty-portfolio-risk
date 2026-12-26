"""Do the conclusions survive other reasonable settings?

Run: python -m nifty_risk.robustness
"""
import pandas as pd

from . import portfolio, var
from .prices import ROOT, load_returns


def main():
    returns = load_returns()
    rows = []
    settings = [(504, 0.25, 0.001), (252, 0.25, 0.001), (756, 0.25, 0.001),
                (504, 0.15, 0.001), (504, 1.00, 0.001), (504, 0.25, 0.003)]
    for lookback, cap, cost in settings:
        walk = portfolio.walk_forward(returns, lookback, cap, cost)
        s = {k: portfolio.performance(walk["returns"][k])
             for k in walk["returns"]}
        rows.append({
            "lookback": lookback, "max_weight": cap, "cost": cost,
            "min_variance_vol_vs_equal": s["min_variance"]["volatility"]
            / s["equal_weight"]["volatility"] - 1,
            **{f"sharpe_{k}": v["sharpe"] for k, v in s.items()},
            "promised_sharpe": walk["promised_sharpe"].mean()})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports" / "robustness_portfolio.csv", index=False)
    print(table.round(3).to_string())

    parts = []
    for window in (250, 500, 1000):
        result = var.backtest(returns.mean(axis=1), window)[1]
        parts.append(result.assign(window=window))
    table = pd.concat(parts).rename_axis("model").reset_index()
    table.to_csv(ROOT / "reports" / "robustness_var.csv", index=False)
    print(table.to_string())


if __name__ == "__main__":
    main()
