"""Explain an equal-weight portfolio using factors estimated on the same returns."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
import warnings

from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper


TICKERS = ("AAPL", "MSFT", "AMZN", "JPM", "GE", "KO", "WMT", "PFE")
START, END = "2015-01-01", "2025-01-01"  # End is exclusive in yfinance.
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"
TARGET = 0.65


@dataclass(frozen=True)
class Analysis:
    spectrum: pd.DataFrame
    kaiser_count: int
    kmo: float
    bartlett_chi2: float
    bartlett_p: float
    loadings: pd.DataFrame
    variance: pd.DataFrame
    scores: pd.DataFrame
    regression: RegressionResultsWrapper


def load_inputs(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Read adjusted closes and annual investment yields in percentage points."""
    if data_dir is None:
        import yfinance as yf

        raw = yf.download(list(TICKERS), start=START, end=END, auto_adjust=False,
                          progress=False, threads=False, timeout=20)
        if raw.empty or "Adj Close" not in raw:
            raise ValueError("Yahoo returned no adjusted closes. Retry or use --data-dir.")
        prices = raw["Adj Close"]
        with urlopen(FRED, timeout=30) as response:
            treasury = pd.read_csv(response, index_col=0, parse_dates=True, na_values=".")
    else:
        prices = pd.read_csv(data_dir / "prices.csv", index_col=0, parse_dates=True)
        treasury = pd.read_csv(data_dir / "treasury.csv", index_col=0,
                               parse_dates=True, na_values=".")
    if "DGS3MO" not in treasury:
        raise ValueError("Expected a DGS3MO column in the Treasury data.")
    prices = prices.reindex(columns=list(TICKERS)).sort_index().loc[START:"2024-12-31"]
    if prices.empty or prices.isna().all().any():
        raise ValueError("Expected adjusted closes for all eight equities in 2015–2024.")
    expected = pd.period_range(START, "2024-12", freq="M")
    if not prices.index.to_period("M").unique().equals(expected):
        raise ValueError("The example requires at least one close in each month of 2015–2024.")
    return prices, treasury["DGS3MO"]


def monthly_excess(prices: pd.DataFrame, yields_pct: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use actual close-to-close dates and the latest yield observed by interval start."""
    for data in (prices, yields_pct):
        idx = data.index
        if (not isinstance(idx, pd.DatetimeIndex) or idx.hasnans or idx.tz is not None
                or not idx.equals(idx.normalize()) or not idx.is_unique):
            raise ValueError("Inputs require unique, timezone-naive calendar dates.")
    if prices.empty or not prices.columns.is_unique:
        raise ValueError("Provide a non-empty panel with distinct stock symbols.")
    prices = prices.sort_index()
    # Select the same row for every stock. Never combine different closes with .last().
    months = prices.index.to_period("M")
    closes = prices.loc[~months.duplicated(keep="last")].astype(float)
    periods = closes.index.to_period("M")
    if len(closes) < 2 or not np.all(np.diff(periods.asi8) == 1):
        raise ValueError("Need at least two consecutive months without gaps.")
    if not np.isfinite(closes.to_numpy()).all() or (closes <= 0).any().any():
        raise ValueError("Every stock needs a finite positive price on each closing date.")

    quotes = yields_pct.dropna().sort_index().astype(float)
    if quotes.empty or not np.isfinite(quotes).all():
        raise ValueError("Missing or non-finite Treasury yields.")
    starts, ends = closes.index[:-1], closes.index[1:]
    pos = quotes.index.get_indexer(starts, method="pad", tolerance=pd.Timedelta(days=7))
    if (pos < 0).any():
        missing = starts[pos < 0][0]
        raise ValueError(f"No Treasury quote within seven days on or before {missing.date()}.")
    intervals = pd.DataFrame({
        "start": starts,
        "quote_date": quotes.index[pos],
        "yield_pct": quotes.iloc[pos].to_numpy(),
        "days": (ends - starts).days,
    }, index=ends)
    # DGS3MO is an annual investment yield, not a bank discount rate.
    # Simple ACT/365 fixed accrual is a short-rate proxy, not a realised bond return.
    intervals["rf_proxy"] = intervals["yield_pct"] / 100 * intervals["days"] / 365
    returns = closes.pct_change(fill_method=None).iloc[1:]
    return returns.sub(intervals["rf_proxy"], axis=0), intervals


def analyse(excess: pd.DataFrame) -> Analysis:
    """Fit a descriptive, same-sample EFA and portfolio regression."""
    n, p = excess.shape
    if p < 3 or n <= p or not np.isfinite(excess.to_numpy()).all():
        raise ValueError("Need complete returns with more observations than assets.")
    z = StandardScaler().fit_transform(excess)
    if np.linalg.matrix_rank(z) < p:
        raise ValueError("The return panel has constant or linearly dependent columns.")
    eigs = np.linalg.eigvalsh(np.corrcoef(z, rowvar=False))[::-1]
    cumulative = eigs.cumsum() / eigs.sum()
    spectrum = pd.DataFrame({"Eigenvalue": eigs, "Cumulative share": cumulative},
                            index=pd.RangeIndex(1, p + 1, name="Component"))
    kaiser_count = int(np.count_nonzero(eigs > 1))
    count = int(np.searchsorted(cumulative, TARGET)) + 1
    chi2, pval = calculate_bartlett_sphericity(z)
    _, kmo = calculate_kmo(z)
    if not (np.isfinite([chi2, pval, kmo]).all() and pval < 0.05 and kmo >= 0.60):
        raise ValueError(f"Factorability screen failed (KMO={kmo:.3f}, Bartlett p={pval:.3g}).")
    if count >= p or ((p - count) ** 2 - p - count) < 0:
        raise ValueError("Too many factors for the panel. Reconsider the assets or retention rule.")

    names = [f"Factor {i + 1}" for i in range(count)]
    efa = FactorAnalyzer(n_factors=count, method="minres",
                         rotation="varimax" if count > 1 else None)
    with warnings.catch_warnings():
        # factor-analyzer 0.5.1 uses scikit-learn's deprecated keyword.
        warnings.filterwarnings("ignore", message="'force_all_finite' was renamed.*",
                                category=FutureWarning)
        efa.fit(z)
        scores = pd.DataFrame(efa.transform(z), index=excess.index, columns=names)
    loadings = pd.DataFrame(efa.loadings_, index=excess.columns, columns=names)
    variance = pd.DataFrame(
        np.asarray(efa.get_factor_variance()).T, index=names,
        columns=["Sum of squared loadings", "Share", "Cumulative share"],
    )
    # Same constituents, same dates. Scores are estimated and centred in this sample.
    portfolio = excess.mean(axis=1).rename("Portfolio")
    regression = sm.OLS(portfolio, sm.add_constant(scores), missing="raise").fit(
        cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": True}
    )
    return Analysis(spectrum, kaiser_count, float(kmo), float(chi2), float(pval),
                    loadings, variance, scores, regression)


def plot_diagnostics(result: Analysis):
    """Return the figure so that a notebook or a headless CLI can render it."""
    import matplotlib.pyplot as plt

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    result.spectrum["Eigenvalue"].plot(ax=ax, marker="o", color="#165c80")
    ax.axhline(1, color="#ac5535", linestyle="--")
    ax.set(title="Correlation eigenvalues", ylabel="Eigenvalue")
    result.loadings.plot.bar(ax=bx, rot=45, color=["#165c80", "#168474", "#c47638"])
    bx.set(title="Factor loadings", ylabel="Loading", xlabel="")
    bx.legend(fontsize=8)
    result.regression.resid.plot(ax=cx, color="#165c80", linewidth=1)
    cx.axhline(0, color="#ac5535", linestyle="--")
    cx.set(title="In-sample OLS residuals", ylabel="Monthly return", xlabel="")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Use local prices.csv and treasury.csv")
    parser.add_argument("--plot", type=Path, help="Save the diagnostics figure to this path")
    args = parser.parse_args()
    excess, intervals = monthly_excess(*load_inputs(args.data_dir))
    result = analyse(excess)
    print("First intervals and ACT/365 fixed proxy\n", intervals.head())
    print("\nCorrelation spectrum (pre-extraction)\n", result.spectrum)
    print(f"Kaiser count: {result.kaiser_count}. Retained at {TARGET:.0%}: {len(result.variance)}")
    print(f"Bartlett chi-square={result.bartlett_chi2:.2f}, p={result.bartlett_p:.3g}. "
          f"KMO={result.kmo:.3f}")
    print("\nLoadings\n", result.loadings.round(3))
    print("\nFitted EFA variance\n", result.variance.round(4))
    print("\nDescriptive in-sample fit to the same stocks. No forecast or alpha test.")
    print(result.regression.summary())
    if args.plot:
        plot_diagnostics(result).savefig(args.plot, dpi=160)


if __name__ == "__main__":
    main()
