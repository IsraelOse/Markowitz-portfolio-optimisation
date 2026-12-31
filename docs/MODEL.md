# The portfolio model

Used by every forecasting model in this project, so that the comparison between them is fair.
The code is in `src/allocation.py`.

## Decision variables

| Symbol | Meaning |
|---|---|
| $w_i$ | share of account equity in stock $i$ |
| $y_i \in \{0,1\}$ | 1 if stock $i$ is held |
| $h, b$ | cash held and money borrowed |
| $u_i, v_i$ | amounts bought and sold |

## Inputs

| Symbol | Meaning | How it is estimated |
|---|---|---|
| $\mu_i$ | expected yearly return | $r_f + \beta_i \pi + \varphi \cdot (f_i - \bar f)$ |
| $f_i$, $\bar f$ | yearly forecast return, and the average forecast | the forecasting model |
| $\varphi$ | trust in the forecasts, 0 to 1 | slope of past outcomes on past forecasts, once there is a year of evidence and it is clearly above zero |
| $\Sigma$, $\sigma_i$ | yearly covariance and volatility | two years of returns, Ledoit-Wolf shrinkage |
| $\beta_i$ | sensitivity to the market | two years against SPY, shrunk towards 1 |
| $\pi$ | reward for market risk | assumed 5% a year |
| $r_f$, $r_b$ | cash rate and borrowing rate | US Treasury bill yield, and 2.5 points more |
| $AA^\top$ | covariance of the error in $\mu$ | $\Sigma$ divided by the years of data |
| $k$, $\gamma$ | caution and risk aversion | tuned on 2016 to 2022 |
| $\kappa$, $H$ | trading cost, and times a year a holding is replaced | 0.05% per dollar traded, and 1 |

## Objective

$$\max\; \mu^\top w + r_f h - r_b b - k\lVert A^\top w\rVert_2 - \gamma\, w^\top\Sigma w - H\kappa\sum_i (u_i + v_i)$$

## Constraints

| Rule | Formula | Value |
|---|---|---|
| Money adds up | $\sum_i w_i + h - b = 1$ | |
| Risk limit | $\sqrt{w^\top\Sigma w} \le \sigma^*$ | 10%, or 15% with margin |
| Borrowing | $0 \le b \le G - 1$ | $G$ = 1, or 1.5 with margin |
| Smallest position | $w_i \ge \ell y_i$ | 1% |
| Largest position | $w_i \le \min(10\%,\ 0.25\,\sigma^*/\sigma_i)\, y_i$ | |
| Sector exposure | $\sum_{i \in s} w_i \le 30\%$ | |
| Market exposure | $\sum_i \beta_i w_i \le 1$ | |
| Trades | $w_i - w_i^0 = u_i - v_i$ | |
| No short selling | $w, h, b, u, v \ge 0$ | |

Holding only cash always satisfies these rules, so a solution always exists. The yes-or-no
variables and the risk limit make this a mixed-integer second-order cone problem, solved with SCIP.

## What a reviewer may ask

**Why not cap each stock's share of total risk?** That limit is not convex, which would make the
problem much harder to solve. The largest position uses the stock's own risk instead.

**Why does the expected return include a market reward?** Without it, a model with no forecasting
skill would hold only cash. With it, such a model holds a diversified, risk-limited portfolio.

**Why compare forecasts with their average?** The forecasts should choose between stocks. They
should not decide how much to invest.

**Is this protected against overfitting?** Partly. Settings are tuned on 2016 to 2022 only, and
2023 onwards stays unopened until all five models are finished. Several settings are tried, so the
2016 to 2022 results are still optimistic.

**What about survivorship bias?** The stock list is today's large companies, which flatters every
past result. Equal weights of the same list share that bias, so that comparison is the fairer one.
