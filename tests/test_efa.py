"""Offline checks for the return calendar, EFA and notebook entry point."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import efa_portfolio as model


def example_panel():
    """A fixed, synthetic panel with three correlated groups and no network I/O."""
    rng = np.random.default_rng(602)
    factors = rng.normal(size=(119, 3))
    signal = factors[:, [0, 0, 0, 1, 1, 2, 2, 2]]
    changes = 0.005 + 0.03 * signal + rng.normal(scale=0.012, size=signal.shape)
    dates = pd.date_range("2015-01-01", periods=120, freq="BME")
    levels = np.vstack([np.ones(8), np.cumprod(1 + changes, axis=0)])
    return pd.DataFrame(100 * levels, index=dates, columns=model.TICKERS), pd.Series(3., index=dates)


class CalendarTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-28"])
        self.prices = pd.DataFrame({"a": [100., 102., 102.], "b": [50., 50., 51.]},
                                   index=self.dates)
        self.rates = pd.Series([3.65, 7.30, 12.0], index=self.dates)

    def test_yield_is_in_percent_and_accrues_over_actual_days(self):
        excess, info = model.monthly_excess(self.prices, self.rates)
        self.assertEqual(info.days.tolist(), [29, 28])
        np.testing.assert_allclose(info.rf_proxy, [0.0029, 0.0056])
        np.testing.assert_allclose(excess, [[.0171, -.0029], [-.0056, .0144]])
        self.assertTrue(excess.index.equals(self.dates[1:]))

    def test_missing_quote_uses_only_earlier_information(self):
        quotes = pd.Series([2., np.nan, 99.],
                           index=pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01"]))
        _, info = model.monthly_excess(self.prices.iloc[:2], quotes)
        self.assertEqual(info.quote_date.iloc[0], pd.Timestamp("2024-01-30"))
        self.assertAlmostEqual(info.rf_proxy.iat[0], 0.02 * 29 / 365)

    def test_future_and_stale_yields_are_rejected(self):
        for day in ["2024-02-01", "2024-01-23"]:
            with self.subTest(day=day), self.assertRaisesRegex(ValueError, "Treasury quote"):
                model.monthly_excess(self.prices, pd.Series([3.], index=pd.to_datetime([day])))

    def test_duplicate_dates_and_missing_month_are_rejected(self):
        for prices in [self.prices.iloc[[0, 2]], self.prices.iloc[[0, 0, 1]]]:
            with self.assertRaises(ValueError):
                model.monthly_excess(prices, self.rates)

    def test_incomplete_common_close_is_rejected(self):
        prices = self.prices.copy()
        prices.loc[pd.Timestamp("2024-02-28")] = [101., 51.]
        prices.loc[self.dates[1], "b"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite positive"):
            model.monthly_excess(prices, self.rates)

    def test_last_trading_day_and_negative_rate(self):
        prices = self.prices.copy()
        prices.loc[pd.Timestamp("2024-01-29")] = [70., 60.]
        excess, meta = model.monthly_excess(prices, -self.rates)
        self.assertAlmostEqual(excess.iloc[0, 0], .0229)
        self.assertTrue((meta.quote_date <= meta.start).all())


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.panel = example_panel()
        self.returns, _ = model.monthly_excess(*self.panel)

    def test_spectrum_and_fitted_variance_are_separate(self):
        result = model.analyse(self.returns)
        expected = np.linalg.eigvalsh(self.returns.corr())[::-1]
        np.testing.assert_allclose(result.spectrum["Eigenvalue"], expected)
        np.testing.assert_allclose(result.variance["Share"], result.loadings.pow(2).mean())
        self.assertGreater(result.spectrum.iloc[1, 1], result.variance.iloc[-1, -1])
        # Here the thresholds disagree. Use the prespecified cumulative rule,
        # even though both the Kaiser criterion and the generator suggest three.
        self.assertLess(result.spectrum.iloc[0, 1], model.TARGET)
        self.assertGreaterEqual(result.spectrum.iloc[1, 1], model.TARGET)
        self.assertEqual(result.kaiser_count, 3)
        self.assertEqual(list(result.loadings), ["Factor 1", "Factor 2"])
        self.assertTrue(result.scores.index.equals(self.returns.index))
        self.assertAlmostEqual(result.regression.params["const"], self.returns.mean().mean())
        self.assertEqual(result.regression.cov_type, "HAC")

    def test_local_csv_loader_sorts_prices_and_checks_month_coverage(self):
        prices, rates = self.panel
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            rates.rename("DGS3MO").to_csv(path / "treasury.csv")
            prices.iloc[::-1].to_csv(path / "prices.csv")
            local, _ = model.monthly_excess(*model.load_inputs(path))
            pd.testing.assert_frame_equal(local, self.returns, check_freq=False)
            prices.iloc[:-1].to_csv(path / "prices.csv")
            with self.assertRaisesRegex(ValueError, "each month"):
                model.load_inputs(path)

    def test_bartlett_failure_blocks_extraction_even_with_adequate_kmo(self):
        with patch.object(model, "calculate_bartlett_sphericity", return_value=(1., .05)), \
             patch.object(model, "FactorAnalyzer") as estimator:
            with self.assertRaisesRegex(ValueError, "Factorability"):
                model.analyse(self.returns)
            estimator.assert_not_called()

    def test_factorability_rejection_stops_before_extraction(self):
        with patch.object(model, "calculate_kmo", return_value=(None, .4)), \
             patch.object(model, "FactorAnalyzer") as estimator:
            with self.assertRaisesRegex(ValueError, "Factorability"):
                model.analyse(self.returns)
            estimator.assert_not_called()

    def test_singular_panel_is_rejected(self):
        self.returns.iloc[:, 0] = 1.
        with self.assertRaisesRegex(ValueError, "constant"):
            model.analyse(self.returns)

    def test_notebook_cells_run_in_order_without_preexisting_variables(self):
        import nbformat
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        path = Path(__file__).resolve().parents[1] / "notebooks" / "efa_portfolio.ipynb"
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        namespace = {"__name__": "__main__"}
        with patch.object(model, "load_inputs", return_value=self.panel) as loader, \
             patch("builtins.print"), patch("IPython.display.display"), patch.object(plt, "show"):
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    exec(compile(cell.source, str(path), "exec"), namespace)
            loader.assert_called_once()
        self.assertEqual(namespace["result"].regression.nobs, 119)
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
