"""Check reporting units against known predictions, independently of training."""

import unittest

import numpy as np

from scripts.evaluate_final import paired_bootstrap, summarize_split


class EvaluationProtocolTests(unittest.TestCase):
    def test_short_drawings_use_last_prefix_and_full_is_outside_four_budget_mean(self):
        records, baseline, final = [], [], []
        for label in range(15):
            records.append({"label_id": label, "num_strokes": 2, "offset": 2 * label,
                            "prefix_hashes": {str(k): f"{label}:{k}" for k in (1, 2, 3)}})
            correct = np.eye(15, dtype=np.float32)[label]
            wrong = np.eye(15, dtype=np.float32)[(label + 1) % 15]
            baseline.extend([correct, correct])
            final.extend([wrong, correct])
        report = summarize_split(records, np.stack(baseline), np.stack(final))
        self.assertEqual(report["drawings"], 15)
        self.assertEqual(report["prefix_frames"], 30)
        self.assertEqual(report["budgets"]["1"]["temporal_C_saved"]["accuracy"], 0)
        for budget in ("2", "3", "5", "full"):
            self.assertEqual(report["budgets"][budget]["temporal_C_saved"]["accuracy"], 1)
        self.assertEqual(report["mean_budget_accuracy"]["temporal_C_saved"], 0.75)
        self.assertEqual(report["mean_budget_accuracy"]["image_A_saved"], 1)
        self.assertEqual(report["incomplete_only"]["2"]["drawings"], 0)
        self.assertEqual(report["budgets"]["1"]["paired"]["base_right_final_wrong"], 15)

    def test_paired_bootstrap_keeps_each_drawings_four_budget_mean_together(self):
        differences = np.full(30, -0.25)
        labels = np.repeat(np.arange(15), 2)
        report = paired_bootstrap(differences, labels)
        self.assertEqual(report["difference_pp"], -25)
        np.testing.assert_allclose(report["paired_stratified_bootstrap_95pct_ci_pp"], [-25, -25])
        self.assertEqual(report["bootstrap_repetitions"], 2000)


if __name__ == "__main__":
    unittest.main()
