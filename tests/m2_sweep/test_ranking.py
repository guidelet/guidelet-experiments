from gx.hintdata.judge.calibrate import classification
from gx.m2_sweep.ranking import Score, best_condition, rank_models


def test_condition_and_rank_use_pooled_median_to_break_ties() -> None:
    scores = [
        Score("a", "c1", 42, 0.5, (1, 8, 9)),
        Score("b", "c1", 42, 0.5, (1, 8, 9)),
        Score("a", "c2", 42, 0.6, (2, 2, 2)),
        Score("b", "c2", 42, 0.4, (3, 3, 3)),
    ]
    assert best_condition(scores) == "c2"
    scores.extend([
        Score("a", "c2", 1234, 0.4, (2, 2, 2)),
        Score("b", "c2", 1234, 0.6, (3, 3, 3)),
    ])
    assert rank_models(scores, "c2", {42, 1234}) == [("a", 0.5, 2), ("b", 0.5, 3)]


def test_calibration_confusion_matrix_and_kappa() -> None:
    report = classification([(False, False), (False, True), (True, True), (True, True)])
    assert (report["tn"], report["fp"], report["fn"], report["tp"]) == (1, 1, 0, 2)
    assert report["agreement"] == 0.75
    assert report["kappa"] == 0.5
    assert report["precision"] == 2 / 3
    assert report["recall"] == 1
    assert report["f1"] == 0.8
