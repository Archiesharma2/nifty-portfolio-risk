# NIFTY Portfolio Risk: Does Optimisation Deliver?

Tests three portfolios and four risk models on 15 large Indian stocks (July 2011 to April 2021), always judging them on data they had not seen.

## Results

**Portfolios** (August 2013 to April 2021, monthly rebalancing, after costs):

| Portfolio | Yearly return | Volatility | Sharpe | Worst fall |
|---|---|---|---|---|
| Equal weight | 17.3% | 17.3% | 0.66 | -34.2% |
| Minimum variance | 15.8% | 15.3% | 0.64 | -30.6% |
| Maximum Sharpe | 16.7% | 17.2% | 0.63 | -28.6% |

- **Minimum variance cut volatility by 12%** relative to equal weight, and by 11.8-12.0% under every setting tested.
- **Maximum Sharpe promised 1.74 and delivered 0.63**, about a third. Past average returns are poor forecasts.
- **Neither beat equal weight on Sharpe ratio** by a statistically meaningful margin.

**99% one-day VaR** (1,933 days, about 19 breaches expected):

| Model | Breaches | Kupiec p | Christoffersen p | Passes both? |
|---|---|---|---|---|
| Historical | 30 | 0.024 | 0.010 | No |
| Normal | 36 | 0.001 | 0.031 | No |
| EWMA | 37 | <0.001 | 0.229 | No |
| GARCH-t | 34 | 0.002 | 0.270 | No |

**Every model underestimated risk.** EWMA and GARCH-t fixed the clustering of breaches but not their number. GARCH-t treats gains and losses symmetrically, yet losses broke the limit 34 times and gains only 19. Of its 34 breaches, 13 came in 2020.

![Growth](reports/figures/growth.png)
![VaR backtest](reports/figures/var_backtest.png)

## Method
1. **Repair prices:** adjust for 16 splits and bonuses and 2 rights issues that look like crashes in the raw data. ICICI Bank's 2017 bonus looks like an ordinary 9% fall.
2. **Walk forward:** each month, choose weights from the previous 504 trading days only. Long-only, at most 25% per stock, 0.1% trading cost.
3. **Estimate risk:** Ledoit-Wolf shrinkage covariance.
4. **Backtest VaR:** 500-day window; Kupiec (number of breaches) and Christoffersen (clustering) tests.

## Assumptions and limitations
- **Survivorship bias:** the 15 stocks were picked because they are large today, so returns are flattering for all three portfolios.
- Dividends are not included. The risk-free rate is assumed to be a constant 6%.
- The Tata Steel rights adjustment covers only the fully paid shares, so it is approximate.
- VaR is measured on a daily-rebalanced equal-weight portfolio.
- All four VaR models also failed with 250-day and 1,000-day windows (`reports/robustness_var.csv`).
- Next step: a model that allows larger losses than gains, tested on data after April 2021.

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
python -m nifty_risk.pipeline    # writes reports/metrics.json
python -m nifty_risk.robustness  # other windows, weight limits and costs
jupyter notebook notebooks/portfolio_risk_analysis.ipynb
```

## Data
Daily NSE closing prices from the [NIFTY-50 Stock Market Data](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data) dataset on Kaggle, taken from a [public GitHub copy](https://github.com/regardsvaibhav/NIFTY-50-ANALYSIS) and reduced to 15 stocks.
