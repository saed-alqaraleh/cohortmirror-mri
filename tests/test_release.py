from pathlib import Path
import unittest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def table(n):
    return pd.read_csv(next((ROOT / 'Data').glob(f'S{n}_*.csv')))

class ReleaseTests(unittest.TestCase):
    def test_design(self):
        m = table(1)
        self.assertEqual(len(m), 160)
        self.assertEqual(set(m.experiment), set('ABCD'))
        self.assertTrue((m.groupby(['experiment','architecture','overlap_pct']).size() == 5).all())
    def test_selection(self):
        s = table(12)
        self.assertEqual((s.source_leader != s.external_leader).sum(), 3)
        self.assertAlmostEqual(s.external_auc_shortfall.max(), .111)
    def test_attenuation(self):
        r = table(14).iloc[0]
        self.assertAlmostEqual(r.median_source-r.median_external,r.difference)
        self.assertEqual(r.n_attenuated,8)
    def test_no_individual_records(self):
        for path in (ROOT / 'Data').glob('*.csv'):
            self.assertNotIn('subject_id', pd.read_csv(path,nrows=0).columns)

if __name__ == '__main__':
    unittest.main()
