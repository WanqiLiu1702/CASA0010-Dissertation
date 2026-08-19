from pathlib import Path
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "london" / "outputs" / "tables"


class ReleasedResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.accessibility = pd.read_csv(
            TABLES / "multidomain" / "nine_domain_accessibility_grid.csv"
        )
        cls.choice = pd.read_csv(
            TABLES / "multidomain" / "nine_domain_opportunity_depth_grid.csv"
        )

    @staticmethod
    def weighted_percentage(frame, indicator):
        weights = frame["population_2024"]
        return 100 * (frame[indicator] * weights).sum() / weights.sum()

    def test_analysis_population_and_grid(self):
        self.assertEqual(len(self.accessibility), 6_672)
        self.assertEqual(self.accessibility["cell_id"].nunique(), 6_672)
        self.assertAlmostEqual(
            self.accessibility["population_2024"].sum(), 9_089_515.973, places=3
        )

    def test_all_nine_domains_headline(self):
        cell_percentage = 100 * self.accessibility["all_9_domains_15min"].mean()
        population_percentage = self.weighted_percentage(
            self.accessibility, "all_9_domains_15min"
        )
        self.assertAlmostEqual(cell_percentage, 54.751199, places=6)
        self.assertAlmostEqual(population_percentage, 80.331929, places=6)

    def test_two_facilities_in_every_domain(self):
        cell_percentage = 100 * self.choice[
            "all_9_domains_two_facilities_15min"
        ].mean()
        population_percentage = self.weighted_percentage(
            self.choice, "all_9_domains_two_facilities_15min"
        )
        self.assertAlmostEqual(cell_percentage, 36.900480, places=6)
        self.assertAlmostEqual(population_percentage, 62.162153, places=6)

    def test_reported_core_model_performance(self):
        summary = pd.read_csv(
            TABLES / "nine_domain_models" / "section_4_3_model_summary.csv"
        ).set_index("outcome")
        self.assertAlmostEqual(
            summary.loc["domain_count", "oof_cell_r2"], 0.785397, places=6
        )
        self.assertAlmostEqual(
            summary.loc["mean_time", "oof_cell_r2"], 0.802574, places=6
        )
        self.assertAlmostEqual(
            summary.loc["facility_count", "oof_cell_r2"], 0.738129, places=6
        )


if __name__ == "__main__":
    unittest.main()
