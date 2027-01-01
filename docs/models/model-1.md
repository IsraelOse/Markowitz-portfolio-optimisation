# Model 1: Prophet with the new portfolio model

This is the short version. The [plain-language report](model-1-report.pdf) adds
the method and charts. The [academic report](model-1-academic-report.pdf) adds the literature, statistical tests and
full results.

**Question.** Was the first version held back by its forecasts, or by how it split the money?

**Answer.** Both, and the forecasts could not be rescued. Prophet showed no skill on 100 large US stocks.
The new portfolio rules reduced risk, but did not beat equal weights.

## Forecast skill, 2016 to 2022

| Horizon | Direction right | Always guessing up | Average miss | Assuming no change |
|---|---|---|---|---|
| 1 day | 50.3% | 52.6% | 1.35% | 1.27% |
| 5 days | 50.6% | 56.0% | 3.30% | 2.90% |
| 21 days | 52.2% | 59.1% | 7.77% | 6.08% |

The trust score stayed at 0 on every date, so the chosen model ignores Prophet.

## Simulated $100,000, January 5, 2016 to December 30, 2022

| | Ended with | Sharpe ratio | Yearly volatility | Largest fall |
|---|---|---|---|---|
| Model 1 | $187,611 | 0.69 | 12.7% | -26.0% |
| Model 1 with margin | $187,697 | 0.60 | 15.3% | -30.8% |
| Equal weights | $303,591 | 0.87 | 19.0% | -35.1% |
| S&P 500 fund | $215,258 | 0.62 | 19.0% | -33.7% |
| Prophet fully trusted, daily | $105,174 | 0.03 | 11.8% | -27.5% |

Chosen settings, out of 54: daily rebalancing, risk aversion 1, no extra caution.

## What a reviewer may ask

**Does Model 1 beat the S&P 500?** Not convincingly. Its Sharpe ratio is higher, but by far less than seven
years of data can tell apart from luck, and it ended with less money.

**Why does trusting Prophet do so badly?** Its rankings change every day. Following them cost $58,494 in
trading costs on an account that started at $100,000.

**Why was volatility 12.7% when the limit is 10%?** The limit applies to estimated risk, based on the past two
years. When markets change suddenly, as in 2020, that estimate is too slow. This is the reason for Model 2.

**Why did margin add nothing?** The account borrowed on only 135 days. Extra risk and interest used up the gain.

**How reliable are these numbers?** They are optimistic. The settings were chosen on the same years, and the list
holds today's successful companies. The design was also corrected once after a first run, as explained in
[decision 4](../decisions/0004-correct-costs-and-trust.md). The years from 2023 are still unopened.

**What is a known weakness of Prophet here?** It learns each holiday's effect from three or four examples. A few
forecasts after holidays were extreme, such as a one-day fall of 39%.
