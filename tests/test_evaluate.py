"""Unit tests for evaluate.py (metric calculations and command line)."""

import pytest

import evaluate


def test_f1_matches_harmonic_mean():
    assert evaluate.f1_score(0.5, 1.0) == pytest.approx(2 / 3)


def test_f1_is_one_for_perfect_precision_and_recall():
    assert evaluate.f1_score(1.0, 1.0) == pytest.approx(1.0)


def test_f1_is_zero_when_precision_and_recall_are_zero():
    assert evaluate.f1_score(0.0, 0.0) == 0.0


def test_per_class_metrics_rows_are_in_class_order():
    names = {1: "lightsaber", 0: "dalek"}
    rows = evaluate.per_class_metrics(names, [0.9, 0.4], [0.8, 0.5], [0.85, 0.3])
    assert [r["name"] for r in rows] == ["dalek", "lightsaber"]
    assert rows[1]["precision"] == pytest.approx(0.4)
    assert rows[1]["recall"] == pytest.approx(0.5)
    assert rows[1]["ap50"] == pytest.approx(0.3)
    assert rows[1]["f1"] == pytest.approx(evaluate.f1_score(0.4, 0.5))


def test_format_report_lists_overall_and_every_class():
    rows = evaluate.per_class_metrics({0: "cat", 1: "dog"}, [1, 0.5], [1, 0.5], [0.9, 0.4])
    report = evaluate.format_report(0.65, rows)
    assert "Overall mAP@0.5: 0.6500" in report
    assert "cat" in report and "dog" in report
    assert len(report.splitlines()) == 3


def test_parse_args_defaults_to_best_model_and_test_split():
    args = evaluate.parse_args([])
    assert args.weights == "weights/coco_frozen.pt"
    assert args.data == "data_v2.yaml"
    assert args.split == "test"


def test_parse_args_rejects_unknown_split():
    with pytest.raises(SystemExit):
        evaluate.parse_args(["--split", "holdout"])
