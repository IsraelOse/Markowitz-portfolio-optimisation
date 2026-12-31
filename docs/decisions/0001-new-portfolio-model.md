# 1. Replace the allocation rule

Date: 2026-12-31. Status: accepted, awaiting tuning results.

**Problem.** The first live version gave every stock at least 5% and had no maximum. On December 30,
2026 it put 45% in one stock on a +0.54% forecast. Its 60-day backtest had a yearly volatility of 41%.

**Decision.** Use the model in `docs/MODEL.md`, with a 10% risk limit. It extends the robust and
mixed-integer models from an earlier group study of US industry portfolios.

**Consequences.** The account often holds cash. The margin account may not need to borrow.
