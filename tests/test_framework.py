"""Checks of the cohortmirror package on simulated scores."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "examples", ROOT / "Analysis"):
    sys.path.insert(0, str(folder))
import cohortmirror as cm  # noqa: E402
import matched_size_auc  # noqa: E402
from make_synthetic_scores import simulate  # noqa: E402


class FrameworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = cm.validate(simulate())

    def test_auc_counts_ties_as_half(self):
        g = pd.DataFrame({"source_cohort": "x", "test_cohort": "x", "candidate": "m", "condition": 0, "fold": 1,
                          "label": [1, 1, 0, 0], "score": [0.9, 0.4, 0.4, 0.1]})
        self.assertEqual(cm.fold_auc(g).auc.item(), 3.5 / 4)

    def test_training_effects(self):
        t = cm.training_effects(self.scores)
        np.testing.assert_allclose(t.gap, t.delta_source - t.delta_external)
        reverse = cm.training_effects(self.scores, baseline="overlap")
        np.testing.assert_allclose(reverse.gap, -t.gap)

    def test_model_selection(self):
        t = cm.model_selection(self.scores)
        self.assertTrue((t.shortfall >= 0).all())
        self.assertTrue(((t.shortfall == 0) == (t.external_rank == 1)).all())

    def test_label_transitions(self):
        self.assertEqual(len(cm.label_transitions(self.scores)), 60)
        never = self.scores.assign(threshold=np.where(self.scores.test_cohort == "cohort_1", 2.0, 2.0))
        self.assertEqual(set(cm.label_transitions(never).transition), {"one to one"})

    def test_intervals(self):
        a = cm.paired_intervals(self.scores, draws=300, seed=1)
        pd.testing.assert_frame_equal(a, cm.paired_intervals(self.scores, draws=300, seed=1))
        self.assertTrue(((a.ci95_low <= a.estimate) & (a.estimate <= a.ci95_high)).all())

    def test_matched_size_keeps_the_signed_contrast(self):
        for reuse in ("minimum", "independent"):
            summary, detail = cm.matched_size(self.scores, draws=4000, seed=1, reuse=reuse)
            np.testing.assert_allclose(detail.delta_external_matched_mean, detail.delta_external_full, atol=0.006)
            self.assertGreaterEqual(summary.median_external_matched.item(), summary.median_external_full.item())

    def test_invalid_designs_are_rejected(self):
        s = self.scores
        changed = s.copy()
        changed.loc[changed.index[0], "threshold"] += 0.1
        for bad in (s.drop(columns="threshold"), s.iloc[1:], changed, pd.concat([s, s.iloc[:1]]),
                    s[s.candidate.ne("model_a") | s.source_cohort.ne("cohort_1")]):
            with self.assertRaises(ValueError):
                cm.validate(bad)

    def test_study_allocations(self):
        """Minimum reuse spreads participants evenly; independent draws do not."""
        def spread(mode):
            picks = matched_size_auc.sample(np.random.default_rng(1), 20, [5, 6, 6, 5, 5], 200, mode)
            count = np.stack([np.bincount(np.concatenate([p[i] for p in picks]), minlength=20) for i in range(200)])
            self.assertTrue((count.sum(axis=1) == 27).all())
            return count.max(axis=1) - count.min(axis=1)
        self.assertTrue((spread("balanced_minimum_reuse") <= 1).all())
        self.assertTrue((spread("independent_folds") > 1).any())
        with self.assertRaises(ValueError):
            spread("independent")


if __name__ == "__main__":
    unittest.main()
