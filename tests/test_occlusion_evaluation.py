"""Scientific protocol checks: known outputs, matched controls and cluster resampling."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/deep_learning"))

from occlusion_protocol import ARMS, CONDITIONS, channels_from_raw, condition_metrics
from occlusion_analysis import bootstrap_intervals, evaluate_subsets, make_paired_rows
from predict import prepare_features


class OcclusionTests(unittest.TestCase):
    def test_f1_supported_classes_keeps_predictions_to_absent_class_as_errors(self):
        y = np.array([0, 1])
        p = np.array([[.8, .1, .1], [.1, .2, .7]])
        metrics, report, cm = condition_metrics(y, p, ["a", "b", "c"])
        self.assertEqual(metrics["accuracy"], .5)
        self.assertEqual(metrics["macro_f1_supported"], .5)
        self.assertAlmostEqual(metrics["macro_f1_all_classes"], 1/3)
        np.testing.assert_array_equal(cm, [[1, 0, 0], [0, 0, 1], [0, 0, 0]])
        self.assertEqual(report[2]["predicted"], 1)

    def test_occlusion_control_uses_matching_subjects_and_rejects_unpaired_arms(self):
        # Subject b lacks hair. Its neutral error must not inflate the hair drop.
        rows = []
        for arm in ARMS:
            for condition in CONDITIONS:
                for subject in ("a", "b"):
                    if condition == "O_HAIR" and subject == "b":
                        continue
                    rows.append({"arm": arm, "seed": 17, "condition": condition, "subject": subject,
                                 "correct": int(subject == "a" and condition == "N_N")})
        paired, correct = make_paired_rows(rows, [17], ["a", "b"], ["a"])
        hair = next(r for r in paired if r["scope"] == "all_available" and r["condition"] == "O_HAIR")
        self.assertEqual(hair["samples"], 1)
        self.assertEqual(hair["registered_matched_neutral_accuracy"], 1)
        self.assertEqual(hair["registered_occlusion_drop_pp"], 100)
        with self.assertRaisesRegex(ValueError, "coverage"):
            make_paired_rows(rows[:-1], [17], ["a", "b"], ["a"])

    def test_bootstrap_keeps_seeds_conditions_and_arms_paired(self):
        # Identical arms give exactly zero paired difference in every draw,
        # even though accuracy itself varies between resampled subjects.
        correct = np.zeros((2, 2, 8, 5))
        correct[:, :, :4] = 1
        correct[:, 1, 4:6] = 1
        correct[:, :, 7, 3] = np.nan
        settings = {"resamples": 200, "seed": 20261107, "confidence": .95}
        rows = bootstrap_intervals(correct, settings)
        self.assertEqual(rows, bootstrap_intervals(correct, settings))
        for row in rows:
            if row["metric"] == "registration_effect_pp":
                self.assertEqual((row["estimate"], row["lower"], row["upper"]), (0, 0, 0))
        neutral = next(r for r in rows if r["arm_or_comparison"] == "registered" and r["condition"] == "N_N")
        self.assertEqual(neutral["estimate"], 62.5)
        self.assertLess(neutral["lower"], neutral["estimate"])
        self.assertGreater(neutral["upper"], neutral["estimate"])

    def test_common_subset_and_pooled_occlusions_keep_all_output_classes(self):
        arrays = {}
        for condition in CONDITIONS:
            y = np.array([0, 1]) if condition != "O_HAIR" else np.array([0])
            p = np.array([[.1, .1, .8], [.1, .8, .1]])[:len(y)]
            arrays[condition] = y, p, np.array([f"{s}_{condition}" for s in ("a", "b")][:len(y)]), np.array(["a", "b"][:len(y)])
        rows, details = evaluate_subsets("registered", 17, arrays, ["a", "b", "c"], ["a"])
        pooled = next(r for r in rows if r["scope"] == "all_available" and r["condition"] == "O_ALL")
        self.assertEqual((pooled["samples"], pooled["correct"]), (7, 3))
        common = next(r for r in rows if r["scope"] == "common_subjects" and r["condition"] == "O_ALL")
        self.assertEqual((common["samples"], common["correct"]), (4, 0))
        self.assertEqual(details["common_subjects", "O_ALL"][2].shape, (3, 3))

    def test_batch_representation_matches_frozen_inference_without_refitting(self):
        import torch
        raw = np.random.default_rng(1).uniform(.1, 10, size=(2, 106, 33)).astype(np.float32)
        checkpoint = {"channel_mean": torch.full((1, 3, 1, 1), .1), "channel_std": torch.full((1, 3, 1, 1), .2)}
        batch = (channels_from_raw(raw) - checkpoint["channel_mean"].numpy()) / checkpoint["channel_std"].numpy()
        np.testing.assert_array_equal(batch[0], prepare_features(raw[0], checkpoint)[0])
        changed = raw.copy()
        changed[1] *= np.arange(1, 34)
        np.testing.assert_array_equal(channels_from_raw(raw)[0], channels_from_raw(changed)[0])


if __name__ == "__main__":
    unittest.main()
