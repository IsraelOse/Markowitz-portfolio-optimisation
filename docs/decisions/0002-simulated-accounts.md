# 2. Simulated $100,000 accounts

Date: 2026-12-31. Status: accepted.

**Problem.** The website measured returns from the previous close, but weights were worked out after
that close. It counted overnight moves that could not have been captured.

**Decision.** Decisions apply to the next market opening and trade at the opening price, with
costs and interest. Each decision is added to `decisions.json` on the `account-data` branch, whose
history shows when it was made. Account values are recalculated from that list every day.

**Consequences.** Past values can change slightly when the data provider corrects a price or
adjusts for a dividend. No database is needed for the accounts.
