"""Multiclass metrics, fixed class support and per-run Wilson intervals."""
import numpy as np


def classification_metrics(y: np.ndarray, probabilities: np.ndarray, classes: list[str]) -> tuple[dict, list[dict], np.ndarray]:
    k = len(classes)
    if probabilities.shape != (len(y), k) or not len(y):
        raise ValueError("Probabilities must have shape samples × classes")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid class probabilities")
    y = np.asarray(y)
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or (y < 0).any() or (y >= k).any():
        raise ValueError("Invalid integer ground-truth classes")
    pred = probabilities.argmax(1)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    support, predicted = cm.sum(1), cm.sum(0)
    tp = np.diag(cm)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(k), where=precision + recall > 0)
    ranked = np.argsort(-probabilities, axis=1, kind="stable")
    ranks = np.argmax(ranked == y[:, None], axis=1) + 1
    correct, n = int(tp.sum()), len(y)
    accuracy = correct / n
    z = 1.959963984540054
    denominator = 1 + z*z/n
    center = (accuracy + z*z/(2*n)) / denominator
    radius = z*np.sqrt(accuracy*(1-accuracy)/n + z*z/(4*n*n)) / denominator
    metrics = {"samples": n, "correct": correct, "accuracy": accuracy,
               "balanced_accuracy": float(recall[support > 0].mean()),
               "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
               "macro_f1": float(f1.mean()), "top5_accuracy": float((ranks <= min(5, k)).mean()),
               "cross_entropy": float(-np.log(np.maximum(probabilities[np.arange(n), y], 1e-12)).mean()),
               "accuracy_wilson95": [float(center-radius), float(center+radius)],
               "chance_accuracy": 1/k}
    rows = [{"subject": classes[i], "class_index": i, "precision": float(precision[i]),
             "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i]),
             "predicted": int(predicted[i])} for i in range(k)]
    return metrics, rows, cm
