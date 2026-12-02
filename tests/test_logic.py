from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.logic import (
    Detection,
    HysteresisAlert,
    SlidingCountSmoother,
    check_split_leakage,
    compute_iou,
    evaluate_lot,
    validate_yolo_label_line,
)


def test_evaluate_lot_empty():
    decision = evaluate_lot([], conf_threshold=0.4)
    assert decision.status == "EMPTY"
    assert decision.total_count == 0
    assert decision.spoilage_rate == 0.0


def test_evaluate_lot_pass_and_filters_low_conf():
    dets = [
        Detection("fresh_fruit", 0.85, (10, 10, 100, 100)),
        Detection("fresh_fruit", 0.72, (120, 10, 220, 110)),
        Detection("rotten_fruit", 0.30, (240, 10, 320, 90)),  # uncertain, below 0.40
    ]
    decision = evaluate_lot(dets, conf_threshold=0.40, uncertain_margin=0.12)
    assert decision.status == "PASS"
    assert decision.fresh_count == 2
    assert decision.rotten_count == 0
    assert decision.uncertain_count == 1


def test_evaluate_lot_sort_and_cross_contamination():
    dets = [
        Detection("fresh_fruit", 0.90, (0, 0, 100, 100)),
        Detection("fresh_fruit", 0.88, (200, 0, 300, 100)),
        Detection("fresh_fruit", 0.87, (400, 0, 500, 100)),
        Detection("fresh_fruit", 0.86, (400, 200, 500, 300)),
        Detection("fresh_fruit", 0.85, (200, 200, 300, 300)),
        Detection("rotten_fruit", 0.82, (85, 0, 185, 100)),  # touches first fresh fruit
    ]
    decision = evaluate_lot(dets, conf_threshold=0.40, reject_rate=0.20, min_reject_count=2)
    assert decision.status == "SORT_REQUIRED"
    assert decision.rotten_count == 1
    assert decision.total_count == 6
    assert len(decision.cross_contamination_pairs) >= 1
    assert "lây mốc chéo" in decision.action


def test_evaluate_lot_reject_by_rate_or_count():
    dets = [
        Detection("fresh_fruit", 0.90, (0, 0, 100, 100)),
        Detection("rotten_fruit", 0.85, (300, 300, 400, 400)),
    ]
    decision = evaluate_lot(dets, conf_threshold=0.40, reject_rate=0.20, min_reject_count=2)
    assert decision.status == "REJECT_LOT"
    assert decision.spoilage_rate == 0.5
    assert decision.cross_contamination_pairs == ()


def test_hysteresis_alert_prevents_flicker():
    alert = HysteresisAlert(on_frames=3, off_frames=4)
    # Single false positive spike should NOT trigger
    assert alert.update(True) is False
    assert alert.update(False) is False
    # Two true frames then 1 missed frame should NOT trigger yet
    assert alert.update(True) is False
    assert alert.update(True) is False
    assert alert.update(False) is False
    # 3 consecutive true frames trigger alert
    assert alert.update(True) is False
    assert alert.update(True) is False
    assert alert.update(True) is True
    # Brief 1-3 missed frames stay ON
    assert alert.update(False) is True
    assert alert.update(False) is True
    assert alert.update(False) is True
    # 4th consecutive missed frame turns OFF
    assert alert.update(False) is False


def test_sliding_count_smoother():
    smoother = SlidingCountSmoother(window_size=5)
    assert smoother.update(3, 1) == (3, 1)
    assert smoother.update(3, 1) == (3, 1)
    assert smoother.update(9, 5) == (3, 1)  # outlier spike suppressed by median
    assert smoother.update(3, 1) == (3, 1)
    assert smoother.update(3, 1) == (3, 1)


def test_check_split_leakage_detects_overlap():
    clean_rows = [
        {"split": "train", "source_group": "author_a", "sha1": "h1"},
        {"split": "train", "source_group": "author_a", "sha1": "h2"},
        {"split": "val", "source_group": "author_b", "sha1": "h3"},
        {"split": "test", "source_group": "author_c", "sha1": "h4"},
    ]
    assert check_split_leakage(clean_rows) == {"source_group_leaks": [], "sha1_leaks": []}

    leaky_rows = clean_rows + [
        {"split": "test", "source_group": "author_a", "sha1": "h1"},
    ]
    leaks = check_split_leakage(leaky_rows)
    assert leaks["source_group_leaks"] == ["author_a"]
    assert leaks["sha1_leaks"] == ["h1"]


def test_validate_yolo_label_line_and_iou():
    assert validate_yolo_label_line("0 0.5 0.5 0.3 0.4") == (True, "ok")
    assert validate_yolo_label_line("1 0.1 0.9 0.2 0.2") == (True, "ok")
    assert validate_yolo_label_line("2 0.5 0.5 0.3 0.4")[0] is False
    assert validate_yolo_label_line("0 1.2 0.5 0.3 0.4")[0] is False
    assert validate_yolo_label_line("0 0.5 0.5 0.0 0.4")[0] is False
    assert abs(compute_iou((0, 0, 10, 10), (5, 5, 15, 15)) - (25 / 175)) < 1e-6
