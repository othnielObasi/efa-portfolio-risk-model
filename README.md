# EFA Portfolio Risk Model

How much of an eight-stock portfolio’s monthly movement can a few shared factors describe? This Python study fits an exploratory factor analysis (EFA) model to monthly excess returns and estimates the portfolio’s exposure to each factor with ordinary least squares (OLS).

[Open the executed notebook](notebooks/efa_portfolio.ipynb) · [Read the shared implementation](scripts/efa_portfolio.py) · [Review the tests](tests/test_efa.py)

## Findings

The [notebook](notebooks/efa_portfolio.ipynb) uses 120 monthly closing dates from January 2015 through December 2024. That gives 119 monthly returns for AAPL, MSFT, AMZN, JPM, GE, KO, WMT and PFE.

| Measure | Recorded run | Interpretation |
| --- | ---: | --- |
| KMO measure | 0.718 | Above the 0.60 screening threshold |
| Bartlett’s test of sphericity | χ²(28) = 260.24, p < 0.001 | Evidence of correlation among the series |
| Leading three correlation eigenvalues | 67.67% | Cumulative share used to choose the number of factors |
| Three fitted common factors | 53.51% | Share of standardised stock variance represented by the EFA loadings |
| Portfolio regression R² | 0.974 | In-sample fit to contemporaneous equal-weight portfolio returns |

The first factor loads most heavily on AMZN, MSFT and AAPL. The second depends heavily on GE, whose loading is close to one. This concentration makes the second factor sensitive to the choice of stocks. KO has the highest loading on the third factor. The analysis uses neutral factor names. Identifying market, size or value exposures would require comparisons with independent benchmarks.

**Why can the regression fit be so high?** The model constructs its factor scores and the portfolio from the same stocks over the same months. Averaging across stocks can reduce asset-specific variation. The regression describes the variation of one aggregate series, while the EFA variance calculation covers all eight series. The regression provides no evidence of out-of-sample predictive accuracy.

## Method

1. **Match return periods.** Use adjusted closes from Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance). For each month, take all eight prices from the same final trading date. The download ends on 1 January 2025, exclusive, to include the final trading day of 2024.
2. **Estimate the cash return.** [FRED DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) is an annual US Treasury yield quoted on an investment basis. Use the latest observation dated on or before the starting close, rejecting quotes older than seven calendar days. Multiply the decimal yield by the actual days between closes divided by 365. This simple ACT/365 fixed proxy approximates interest for that interval. It does not capture a realised holding-period return on a Treasury security.
3. **Calculate excess returns.** Subtract the interval’s cash proxy from each stock’s simple return. Standardise the series and inspect the correlation matrix. The smallest number of eigenvalues accounting for at least 65% of total variance sets the factor count. The Kaiser criterion is a separate comparison. Both selected three in this sample.
4. **Estimate shared variation.** Stop if KMO is below 0.60 or Bartlett’s p-value is at least 0.05. Fit a minimum residual factor model and apply Varimax rotation. For each factor, divide the sum of squared loadings by the number of stocks to get its share of standardised variance.
5. **Estimate portfolio exposures.** Regress the monthly average of the eight excess returns on contemporaneous factor scores with an intercept. Report heteroskedasticity and autocorrelation consistent standard errors with three lags and a small-sample correction. These conditional estimates omit uncertainty from extracting the factors. Centred scores make the intercept the sample mean excess return, so it does not establish abnormal performance.

The sample is limited to eight selected stocks. For forecasting, define a future target, fit all transformations on prior data and compare predictions on unseen months with a baseline.

## Run the analysis

Use Python 3.12 and a fresh virtual environment. Run the commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/efa_portfolio.py --plot diagnostics.png
python -m jupyterlab notebooks/efa_portfolio.ipynb
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` for activation. In JupyterLab, select the environment’s Python kernel and restart it before running all cells. The notebook calls the same functions as the command-line script.

The default run needs access to Yahoo Finance and FRED. Data vendors can revise adjusted prices and yields, so fresh downloads can change the last digits. The table above reports the saved run. Raw vendor datasets are excluded from the repository.

### Run with local data

Prepare a directory containing these CSV files. The first column of each file must contain unique dates in YYYY-MM-DD format.

| File | Columns following the date | Coverage |
| --- | --- | --- |
| `prices.csv` | AAPL, MSFT, AMZN, JPM, GE, KO, WMT, PFE | Adjusted closing prices for each trading day or the actual final trading day of each month in 2015–2024 |
| `treasury.csv` | DGS3MO | Annual yield in percentage points, e.g. 4.25 for 4.25%, covering all interval starts |

```bash
python scripts/efa_portfolio.py --data-dir data --plot diagnostics.png
```

For the same local run in the notebook, set `DATA_DIR = root / "data"` in the first code cell.

### Test without network access

```bash
python -m unittest discover -s tests -v
```

The tests exercise date alignment, missing and stale quotes, leap-year intervals, negative rates, factor selection, rejection of unsuitable input, fitted variance, the centred-score intercept and a clean execution of the notebook cells on synthetic data.
