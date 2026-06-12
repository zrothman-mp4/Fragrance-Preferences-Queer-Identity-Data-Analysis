"""Unit tests for the fragrance research analysis functions in module.py."""

import unittest
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # prevents charts from popping up during tests

import module


class TestFragranceAnalysis(unittest.TestCase):
    """
    Unit tests for all five functions in module.py.

    Attributes
    ----------
    df : pd.DataFrame
        The cleaned survey DataFrame loaded once before all tests run.
    """

    # setUpClass runs once before all tests and loads the data
    # so we don't have to reload the CSV for every single test
    @classmethod
    def setUpClass(cls):
        cls.df = module.load_data("Fragrance & Sexuality Research.csv")

    # ── Test 1: load_data ─────────────────────────────────────────────────────

    def test_load_data_returns_dataframe(self):
        """
        Check that load_data returns a pandas DataFrame.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.assertIsInstance(self.df, pd.DataFrame)

    def test_load_data_has_correct_columns(self):
        """
        Check that the expected short column names exist after renaming.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        # These are the short column names we expect after load_data renames them
        expected_columns = ["gender", "sexuality", "wear_least", "top_bottom", "masc_fem"]
        for col in expected_columns:
            self.assertIn(col, self.df.columns)

    def test_load_data_has_responses(self):
        """
        Check that the DataFrame has at least one row of data.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.assertGreater(len(self.df), 0)

    # ── Test 2: count_responses ───────────────────────────────────────────────

    def test_count_responses_returns_series(self):
        """
        Check that count_responses returns a pandas Series.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        result = module.count_responses(self.df, "gender")
        self.assertIsInstance(result, pd.Series)

    def test_count_responses_correct_total(self):
        """
        Check that counts add up to the number of non-blank responses.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        result = module.count_responses(self.df, "gender")
        # The sum of all counts should equal the number of non-missing values
        expected_total = self.df["gender"].notna().sum()
        self.assertEqual(result.sum(), expected_total)

    def test_count_responses_no_blanks(self):
        """
        Check that blank/missing values are not included in the counts.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        result = module.count_responses(self.df, "gender")
        # pd.NA and None should not appear as keys in the result
        self.assertNotIn(pd.NA, result.index)

    # ── Test 3: make_pie_chart ────────────────────────────────────────────────

    def test_make_pie_chart_runs(self):
        """
        Check that make_pie_chart runs without raising an error.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        # If this line completes without crashing, the test passes
        try:
            module.make_pie_chart(self.df, "gender", "Test Pie Chart")
        except Exception as e:
            self.fail(f"make_pie_chart raised an error: {e}")

    # ── Test 4: make_side_by_side_bar ─────────────────────────────────────────

    def test_make_side_by_side_bar_runs(self):
        """
        Check that make_side_by_side_bar runs without raising an error.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        try:
            module.make_side_by_side_bar(
                self.df, "masc_fem", "wear_least",
                "Masc", "Fem", "Test Side By Side"
            )
        except Exception as e:
            self.fail(f"make_side_by_side_bar raised an error: {e}")

    # ── Test 5: make_heatmap ──────────────────────────────────────────────────

    def test_make_heatmap_runs(self):
        """
        Check that make_heatmap runs without raising an error.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        try:
            module.make_heatmap(
                self.df, "top_bottom", "repelled_by",
                "Test Heatmap", exclude_groups=["Side"]
            )
        except Exception as e:
            self.fail(f"make_heatmap raised an error: {e}")


if __name__ == "__main__":
    unittest.main()