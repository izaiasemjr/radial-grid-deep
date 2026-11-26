"""Paired analysis of neutral-trained models, preserving subjects across conditions."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from occlusion_protocol import ARMS, CONDITIONS, OCCLUSIONS, condition_metrics, require


def summarize(rows, group_keys, metric_keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_keys)].append(row)
    results = []
    for key, values in groups.items():
        result = dict(zip(group_keys, key))
        result["seeds"] = len(values)
        if "samples" in values[0]:
            require(len({r["samples"] for r in values}) == 1, "Different support across seeds")
            result["samples_per_seed"] = values[0]["samples"]
        for metric in metric_keys:
            array = np.array([r[metric] for r in values])
            result[f"{metric}_mean"] = float(array.mean())
            result[f"{metric}_std"] = float(array.std(ddof=1)) if len(array) > 1 else 0.
        results.append(result)
    return results


def make_paired_rows(predictions, seeds, classes, common):
    indexed = {(r["arm"], r["seed"], r["condition"], r["subject"]): r for r in predictions}
    require(len(indexed) == len(predictions), "Duplicate per-subject prediction")
    rows = []
    correct = np.full((len(ARMS), len(seeds), len(classes), len(CONDITIONS)), np.nan)
    for ai, arm in enumerate(ARMS):
        for si, seed in enumerate(seeds):
            for ci, condition in enumerate(CONDITIONS):
                for ui, subject in enumerate(classes):
                    if (arm, seed, condition, subject) in indexed:
                        correct[ai, si, ui, ci] = indexed[arm, seed, condition, subject]["correct"]
    require(np.array_equal(np.isnan(correct), np.broadcast_to(np.isnan(correct[:1, :1]), correct.shape)), "Unpaired coverage across arms/seeds")
    for scope, chosen in (("all_available", set(classes)), ("common_subjects", set(common))):
        for seed in seeds:
            for condition in CONDITIONS:
                subjects = [s for s in classes if s in chosen and (ARMS[0], seed, condition, s) in indexed]
                if not subjects:
                    continue
                values = [np.array([indexed[arm, seed, condition, s]["correct"] for s in subjects]) for arm in ARMS]
                neutral = [np.array([indexed[arm, seed, "N_N", s]["correct"] for s in subjects]) for arm in ARMS]
                a, b = values
                row = {"scope": scope, "seed": seed, "condition": condition, "samples": len(subjects),
                       "registered_correct": int(a.sum()), "unregistered_correct": int(b.sum()),
                       "registered_accuracy": float(a.mean()), "unregistered_accuracy": float(b.mean()),
                       "registration_effect_pp": float(100 * (a.mean() - b.mean())),
                       "both_correct": int(((a == 1) & (b == 1)).sum()),
                       "only_registered_correct": int(((a == 1) & (b == 0)).sum()),
                       "only_unregistered_correct": int(((a == 0) & (b == 1)).sum()),
                       "both_wrong": int(((a == 0) & (b == 0)).sum())}
                for arm, value, baseline in zip(ARMS, values, neutral):
                    row[f"{arm}_matched_neutral_accuracy"] = float(baseline.mean())
                    row[f"{arm}_occlusion_drop_pp"] = float(100 * (baseline.mean() - value.mean()))
                    row[f"{arm}_neutral_only_correct"] = int(((baseline == 1) & (value == 0)).sum())
                    row[f"{arm}_occlusion_only_correct"] = int(((baseline == 0) & (value == 1)).sum())
                rows.append(row)
    return rows, correct


def bootstrap_intervals(correct, settings):
    """Percentile CIs: resample subject clusters, keep all seeds/arms/conditions together.

    Missing occlusions remain missing in each draw. Categories use their available
    denominator and matched neutral controls; no imputation and no seed resampling.
    """
    a, s, n, c = correct.shape
    require((a, c) == (2, 5), "Expected two arms and five conditions")
    mask = np.isfinite(correct[0, 0])
    require(mask[:, 0].all(), "Missing neutral control")
    require(np.array_equal(np.isfinite(correct), np.broadcast_to(mask, correct.shape)), "Unpaired bootstrap availability")
    require(settings["resamples"] > 1 and 0 < settings["confidence"] < 1, "Invalid bootstrap settings")
    rng = np.random.default_rng(settings["seed"])
    weights = rng.multinomial(n, np.full(n, 1/n), size=settings["resamples"])
    support = np.isfinite(correct).sum(axis=1)
    means = np.divide(np.nansum(correct, axis=1), support, out=np.full((a, n, c), np.nan), where=support > 0)
    estimates, draws = {}, {}
    for ai, arm in enumerate(ARMS):
        categories = []
        for ci, condition in enumerate(CONDITIONS):
            available = mask[:, ci]
            denominator = weights[:, available].sum(1)
            require((denominator > 0).all(), "Bootstrap draw has no observations for category")
            key = (arm, condition, "accuracy_pct")
            estimates[key] = float(means[ai, available, ci].mean() * 100)
            draws[key] = (weights[:, available] @ means[ai, available, ci]) / denominator * 100
            if condition != "N_N":
                categories.append(draws[key])
                difference = means[ai, available, 0] - means[ai, available, ci]
                drop_key = (arm, condition, "occlusion_drop_pp")
                estimates[drop_key] = float(difference.mean() * 100)
                draws[drop_key] = weights[:, available] @ difference / denominator * 100
        estimates[arm, "O_CATEGORY_MEAN", "accuracy_pct"] = float(np.mean([estimates[arm, c, "accuracy_pct"] for c in OCCLUSIONS]))
        draws[arm, "O_CATEGORY_MEAN", "accuracy_pct"] = np.mean(categories, axis=0)
        per_subject_correct = np.nansum(means[ai, :, 1:], axis=1)
        per_subject_support = mask[:, 1:].sum(1)
        estimates[arm, "O_ALL", "accuracy_pct"] = float(per_subject_correct.sum() / per_subject_support.sum() * 100)
        draws[arm, "O_ALL", "accuracy_pct"] = weights @ per_subject_correct / (weights @ per_subject_support) * 100
    for condition in (*CONDITIONS, "O_ALL", "O_CATEGORY_MEAN"):
        key = ("registered_minus_unregistered", condition, "registration_effect_pp")
        estimates[key] = estimates[ARMS[0], condition, "accuracy_pct"] - estimates[ARMS[1], condition, "accuracy_pct"]
        draws[key] = draws[ARMS[0], condition, "accuracy_pct"] - draws[ARMS[1], condition, "accuracy_pct"]
    alpha = (1 - settings["confidence"]) / 2
    rows = []
    for (arm, condition, metric), values in draws.items():
        low, high = np.quantile(values, [alpha, 1-alpha])
        rows.append({"scope": "all_available", "arm_or_comparison": arm, "condition": condition, "metric": metric,
                     "estimate": estimates[arm, condition, metric], "lower": float(low), "upper": float(high),
                     "confidence": settings["confidence"], "resamples": settings["resamples"], "bootstrap_seed": settings["seed"],
                     "subject_clusters": n, "method": "paired subject-cluster percentile bootstrap; seeds fixed"})
    return rows


def evaluate_subsets(arm, seed, arrays, classes, common):
    """Metrics on full output classes; supported-class F1 does not change predictions."""
    rows, details = [], {}
    for scope in ("all_available", "common_subjects"):
        pooled_y, pooled_probabilities = [], []
        category_accuracies = []
        for condition in CONDITIONS:
            y, p, ids, subjects = arrays[condition]
            mask = np.ones(len(y), dtype=bool) if scope == "all_available" else np.isin(subjects, common)
            require(mask.any(), f"Empty {scope}/{condition}")
            y, p = y[mask], p[mask]
            metrics, report, cm = condition_metrics(y, p, classes)
            rows.append({"arm": arm, "seed": seed, "scope": scope, "condition": condition,
                         **{k: v for k, v in metrics.items() if isinstance(v, (float, int))}})
            details[scope, condition] = (metrics, report, cm)
            if condition != "N_N":
                pooled_y.append(y)
                pooled_probabilities.append(p)
                category_accuracies.append(metrics["accuracy"])
        metrics, report, cm = condition_metrics(np.concatenate(pooled_y), np.concatenate(pooled_probabilities), classes)
        rows.append({"arm": arm, "seed": seed, "scope": scope, "condition": "O_ALL",
                     **{k: v for k, v in metrics.items() if isinstance(v, (float, int))}})
        details[scope, "O_ALL"] = (metrics, report, cm)
        # Equal weight per condition, not a pooled classification report.
        details[scope, "O_CATEGORY_MEAN"] = {"accuracy": float(np.mean(category_accuracies)), "categories": len(OCCLUSIONS)}
    return rows, details
