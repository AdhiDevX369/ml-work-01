import numpy as np
from sklearn.metrics import f1_score

from hr_attrition.metrics import balance_report, best_f1_threshold, confusion_at


def test_majority_positive_f1_is_zero():
    report = balance_report(np.array([0, 0, 0, 0, 1]))
    assert report["majority_positive_f1"] == 0.0
    assert report["majority_accuracy"] == 0.8
    assert report["no_per_yes"] == 4


def test_best_f1_matches_confusion_and_sklearn():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=400)
    scores = rng.random(400)
    chosen = best_f1_threshold(y, scores)
    checked = confusion_at(y, scores, chosen["threshold"])
    assert abs(checked["f1"] - chosen["f1"]) < 1e-12
    predicted = (scores >= chosen["threshold"]).astype(int)
    assert abs(f1_score(y, predicted, pos_label=1) - chosen["f1"]) < 1e-12


def test_tied_scores_stay_in_one_group():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.5, 0.5, 0.2, 0.2])
    chosen = best_f1_threshold(y, scores)
    assert chosen["threshold"] in {0.5, 0.2}
    assert 0.0 <= chosen["f1"] <= 1.0
