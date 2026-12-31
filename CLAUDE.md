# Claude Code - working agreement for this repo

IO asked Claude to write the code for the five-model rebuild (2026-12-31). IO owns the modelling
decisions and explains them to reviewers, and says openly that AI helped with the coding.
Every model needs a plain-language explanation in `docs/`, covering what a reviewer may ask.

Stack: Python + Poetry, yfinance, Prophet, CVXPY with SCIP, CircleCI, GitHub Actions, Supabase,
Streamlit.

Heavy compute (ML training, simulations) runs locally on IO's PC.
Prices from 2023 onwards are the final test period. Do not use them for tuning
(`docs/decisions/0003-locked-test-period.md`).
