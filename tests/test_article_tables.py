"""The archived data must give the values printed in the article."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import reproduce_tables as r  # noqa: E402


class ArticleTables(unittest.TestCase):
    def test_abstract(self):
        self.assertEqual(r.headline().Value.tolist(), [
            "0.48–0.87", "0.43–0.63", "1 of 4", "11.10 and 6.30", "12 of 60", "6 and 6",
            "3.61 and 0.53", "3.09", "1.11 (−0.94 to 2.50)"])

    def test_table_2(self):
        rows = r.table_2().iloc[:, 1:].values.tolist()
        self.assertEqual(rows[0], ["VGG19", "0.8122", "0.8678", "+5.56 (0.00 to 14.00)", "0.5215", "0.5185",
                                   "−0.30 (−4.40 to 3.75)", "+5.86 (−1.05 to 15.38)"])
        self.assertEqual(rows[4], ["VGG19", "0.7000", "0.8125", "+11.25 (1.25 to 23.75)", "0.5449", "0.5565",
                                   "+1.16 (−1.20 to 3.61)", "+10.09 (0.05 to 23.24)"])
        self.assertEqual([x[7].split()[0] for x in rows],
                         ["+5.86", "+6.11", "+8.67", "+6.36", "+10.09", "+1.90", "+2.13", "−1.39"])

    def test_table_3(self):
        t = r.table_3()
        self.assertEqual(t["Its external rank"].tolist(), ["3 of 4", "2 of 4", "3 of 4", "1 of 4"])
        self.assertEqual(t["Shortfall (pp)"].tolist(), ["11.10", "8.40", "6.30", "0.00"])

    def test_table_4(self):
        self.assertEqual(r.table_4().iloc[:, 2:].values.tolist(), [
            [9, 4, 5, 2, 9], [9, 3, 6, 2, 9], [15, 2, 3, 0, 5], [15, 3, 1, 1, 4], [48, 12, 15, 5, 27]])

    def test_supporting_tables(self):
        self.assertEqual(r.table_s8b().iloc[-1, 2:].tolist(), ["27", "43.66", "12", "26.52"])
        self.assertEqual(r.table_s9a().iloc[0, 1:].tolist(),
                         ["2.50 (1.11 to 4.56)", "1.11 (−0.94 to 2.50)", "86.6%", "5.05", "1.18%"])


if __name__ == "__main__":
    unittest.main()
