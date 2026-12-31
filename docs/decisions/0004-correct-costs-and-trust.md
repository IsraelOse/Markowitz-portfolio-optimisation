# 4. Correct how costs and trust are counted

Date: 2026-12-31. Status: accepted. Decided after seeing the first full run on 2016 to 2022.

**Problem.** The best of 54 settings had a Sharpe ratio of 1.41, although the forecasts had no skill.
Two design mistakes explain it.

- Trading costs were multiplied by the number of rebalances in a year. With daily rebalancing, buying
  was charged as 12.6% a year, more than the 5% market reward, so without forecasts the model held only cash.
- Trust could be earned after 26 days. In early 2016 a lucky spell earned some, which triggered purchases
  of stocks such as NVIDIA and AMD. Trust then faded, and the cost charge stopped the model from selling.
  The result came from a few early purchases held for years.

**Decision.** Costs are spread over an expected holding period of one year, the same for every rebalancing
frequency. Trust needs a year of evidence and a slope more than twice its standard error. Both values were
fixed before the second run. The 1.41 is not used anywhere as a result.

**Consequences.** All 54 settings are run again on the saved forecasts. As the first results had been seen,
2016 to 2022 is less of a fair test than before. The locked period from 2023 is unaffected.
