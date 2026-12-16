# ADR 0001 - Initial architecture and approach

Date: 2026-12-11
Status: Accepted

## Context
Portfolio project to build internship-ready experience: forecast next-day stock
closes and allocate a simulated portfolio across them.

## Decisions
1. Build this forecasting + optimization project before the live-data ELT project.
2. Forecast with Prophet, accepting that Prophet is weak on raw price series. Backtest
   every result against a naive "tomorrow = today" baseline.
3. Allocate with Markowitz mean-variance: expected returns from the forecasts, risk
   from the historical covariance matrix of returns, weights on the efficient frontier.
4. Constrain the optimizer from day one (long-only, max weight per stock) to avoid
   unstable, noise-driven allocations (mean-variance error maximization).
5. Local-first for heavy compute (model training, simulations); cloud is fine for
   storage (Supabase), scheduling (GitHub Actions), and hosting (KVM VM).

## Open questions
- Repo public or private.
- Starting universe (which 3-5 tickers).
- Division of CI duties between CircleCI and GitHub Actions.
