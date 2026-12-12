# Contributing

1. Open an issue describing the research question or defect.
2. Keep data, alpha, portfolio, risk, and execution responsibilities separated.
3. Add tests for new calculations and for information-timing assumptions.
4. Include the exact configuration and data-source assumptions in research reports.
5. Run `pytest` and `ruff check src tests` before submitting a pull request.
6. Do not add credentials, proprietary datasets, broker identifiers, or cached market data to commits.

A signal that improves an in-sample metric is not sufficient evidence for merging. Describe walk-forward and holdout behavior, turnover, cost sensitivity, and known limitations.
