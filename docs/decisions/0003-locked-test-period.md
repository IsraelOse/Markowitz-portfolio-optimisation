# 3. Lock away the final test period

Date: 2026-12-31. Status: accepted.

**Problem.** Trying five models raises the chance that one looks good by luck.

**Decision.** Models are tuned on 2016 to 2022. Prices from 2023 onwards are not downloaded by the
tuning scripts. They are used once, after all five models are finished.

**Consequences.** Until then, the website shows only 2016 to 2022 results and live results.
