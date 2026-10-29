"""Tests for leakage prevention, metric definitions, learning and persisted inference."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/deep_learning"))

from metrics import classification_metrics
from model import ThreeChannelCNN
from protocol import load_protocol
from run_cnn import train_seed, evaluate_seed, load_checkpoint, set_seed
from predict import prepare_features


def make_archive(path, test_scale=1):
    rng = np.random.default_rng(7)
    subjects, ids, numbers, matrices = [], [], [], []
    for subject, count in (("bs000", 4), ("bs001", 4), ("bs002", 3)):
        for number in range(count):
            raw = rng.uniform(.1, 10, size=(1, 106, 33)).astype(np.float32)
            if number == 3:
                raw[:, :, :11] *= test_scale
                raw[:, :, 0] *= test_scale
            matrices.append(raw)
            subjects.append(subject)
            ids.append(f"{subject}_N_N_{number}")
            numbers.append(number)
    raw = np.stack(matrices)
    blocks = raw[:, 0].reshape(-1, 106, 3, 11)
    X = (blocks / blocks.sum(-1, keepdims=True)).transpose(0, 2, 1, 3)
    np.savez(path, X_raw=raw, X_three_channel=X, subjects=np.array(subjects),
             sample_ids=np.array(ids), sample_numbers=np.array(numbers))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "dataset.npz"
        make_archive(self.path)
        self.protocol = {"required_samples": [0, 1, 2, 3], "train_samples": [0, 1],
                         "validation_samples": [2], "test_samples": [3], "expected_subjects": 2}

    def test_subject_filter_labels_and_disjoint_acquisitions(self):
        data = load_protocol(self.path, self.protocol)
        self.assertEqual(data["classes"], ["bs000", "bs001"])
        self.assertEqual({k: len(v) for k, v in data["indices"].items()}, {"train": 4, "validation": 2, "test": 2})
        self.assertEqual(len(data["excluded"]), 1)
        sets = [set(data["sample_ids"][indices]) for indices in data["indices"].values()]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(len(set.union(*sets)), 8)

    def test_test_values_cannot_change_training_statistics(self):
        before = load_protocol(self.path, self.protocol)
        make_archive(self.path, test_scale=1000)
        after = load_protocol(self.path, self.protocol)
        np.testing.assert_array_equal(before["mean"], after["mean"])
        np.testing.assert_array_equal(before["std"], after["std"])
        np.testing.assert_array_equal(before["X"][before["indices"]["train"]], after["X"][after["indices"]["train"]])

    def test_protocol_overlap_and_corrupt_channels_rejected(self):
        with self.assertRaises(ValueError):
            load_protocol(self.path, {**self.protocol, "test_samples": [2]})
        with np.load(self.path) as d:
            arrays = {k: d[k] for k in d.files}
        arrays["X_three_channel"][0, 0, 0, 0] = -99
        np.savez(self.path, **arrays)
        with self.assertRaises(ValueError):
            load_protocol(self.path, self.protocol)

    def test_metric_known_confusion_and_zero_predicted_support(self):
        y = np.array([0, 1, 2])
        probabilities = np.array([[.8, .1, .1], [.7, .2, .1], [.1, .1, .8]])
        metrics, report, cm = classification_metrics(y, probabilities, ["a", "b", "c"])
        self.assertAlmostEqual(metrics["accuracy"], 2/3)
        self.assertAlmostEqual(metrics["macro_f1"], 5/9)
        self.assertEqual(report[1]["precision"], 0)
        np.testing.assert_array_equal(cm, [[1, 0, 0], [1, 0, 0], [0, 0, 1]])
        self.assertLess(metrics["accuracy_wilson95"][0], 2/3)
        self.assertGreater(metrics["accuracy_wilson95"][1], 2/3)
        with self.assertRaises(ValueError):
            classification_metrics(y, probabilities * 2, ["a", "b", "c"])

    def test_checkpoint_roundtrip_and_evaluation_artifacts(self):
        data = load_protocol(self.path, self.protocol)
        output = self.root / "training"
        output.mkdir()
        model_config = {"channels": [4, 8], "pooled_shape": [3, 2], "hidden": 8, "dropout": .1}
        settings = {"epochs": 3, "batch_size": 4, "learning_rate": .01, "weight_decay": .001,
                    "patience": 3, "min_delta": .0001, "scheduler_patience": 2,
                    "scheduler_factor": .5, "minimum_learning_rate": .00001}
        torch.set_num_threads(1)
        config = {"training": settings, "model": model_config, "protocol": self.protocol}
        result = train_seed(data, config, output, 17, torch.device("cpu"))
        self.assertGreaterEqual(result["best_epoch"], 1)
        self.assertFalse((output / "seed_17/metrics.json").exists())
        evaluated = evaluate_seed(data, output, 17, torch.device("cpu"))
        self.assertEqual(evaluated["test"]["samples"], 2)
        model, checkpoint = load_checkpoint(output / "seed_17/best.pt", torch.device("cpu"))
        test_X = torch.from_numpy(data["X"][data["indices"]["test"]])
        with torch.no_grad():
            probabilities = model(test_X).softmax(1).numpy()
        with np.load(output / "seed_17/predictions.npz", allow_pickle=False) as d:
            np.testing.assert_allclose(probabilities, d["test_probabilities"], atol=1e-7)
        self.assertEqual(checkpoint["classes"], ["bs000", "bs001"])
        with np.load(self.path) as source:
            raw = source["X_raw"][3, 0]
        np.testing.assert_array_equal(prepare_features(raw, checkpoint)[0], data["X"][data["indices"]["test"][0]])

    def test_model_can_learn_and_repeat_given_seed(self):
        torch.set_num_threads(1)
        settings = {"channels": [4, 8], "pooled_shape": [3, 2], "hidden": 16, "dropout": 0}
        X = torch.zeros(4, 3, 106, 11)
        X[2:, :, :53] = 1
        y = torch.tensor([0, 0, 1, 1])
        set_seed(17)
        model = ThreeChannelCNN(2, settings)
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        set_seed(17)
        repeat = ThreeChannelCNN(2, settings)
        self.assertTrue(all(torch.equal(v, repeat.state_dict()[k]) for k, v in initial.items()))
        optimizer = torch.optim.Adam(model.parameters(), lr=.02)
        for _ in range(30):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(X), y)
            loss.backward()
            optimizer.step()
        self.assertTrue(torch.equal(model(X).argmax(1), y))


if __name__ == "__main__":
    unittest.main()
