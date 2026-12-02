"""Pure decision logic, video anti-flicker hysteresis, and dataset checks."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import statistics
from typing import Iterable, Sequence

CLASS_NAMES: tuple[str, str] = ("fresh_fruit", "rotten_fruit")


@dataclass(frozen=True)
class Detection:
    """Single object detection in pixel coordinates (x1, y1, x2, y2)."""

    label: str
    confidence: float
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class LotDecision:
    """Actionable lot-level inspection result derived from detections."""

    fresh_count: int
    rotten_count: int
    total_count: int
    uncertain_count: int
    spoilage_rate: float
    status: str  # "EMPTY", "PASS", "SORT_REQUIRED", "REJECT_LOT"
    cross_contamination_pairs: tuple[tuple[int, int], ...]
    message: str
    action: str


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def normalized_center_distance(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Scale-invariant center distance normalized by average box diagonal."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    acx, acy = (ax1 + ax2) * 0.5, (ay1 + ay2) * 0.5
    bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
    diag_a = math.hypot(max(1.0, ax2 - ax1), max(1.0, ay2 - ay1))
    diag_b = math.hypot(max(1.0, bx2 - bx1), max(1.0, by2 - by1))
    avg_diag = 0.5 * (diag_a + diag_b)
    return math.hypot(acx - bcx, acy - bcy) / max(1.0, avg_diag)


def find_cross_contamination_pairs(
    accepted: Sequence[Detection],
    proximity_ratio: float = 0.85,
) -> tuple[tuple[int, int], ...]:
    """Return index pairs (rotten_idx, fresh_idx) that are close enough to spread mold."""
    rotten_indices = [i for i, d in enumerate(accepted) if d.label == "rotten_fruit"]
    fresh_indices = [i for i, d in enumerate(accepted) if d.label == "fresh_fruit"]
    pairs: list[tuple[int, int]] = []
    for ri in rotten_indices:
        for fi in fresh_indices:
            if normalized_center_distance(accepted[ri].bbox, accepted[fi].bbox) <= proximity_ratio:
                pairs.append((ri, fi))
    return tuple(pairs)


def evaluate_lot(
    detections: Iterable[Detection],
    conf_threshold: float = 0.35,
    uncertain_margin: float = 0.12,
    reject_rate: float = 0.20,
    min_reject_count: int = 2,
    proximity_ratio: float = 0.85,
) -> LotDecision:
    """Convert raw detections into counts, contamination warnings, and lot decisions."""
    all_dets = list(detections)
    accepted = [
        d for d in all_dets if d.label in CLASS_NAMES and d.confidence >= conf_threshold
    ]
    floor = max(0.0, conf_threshold - uncertain_margin)
    uncertain = [
        d for d in all_dets if d.label in CLASS_NAMES and floor <= d.confidence < conf_threshold
    ]

    fresh_count = sum(1 for d in accepted if d.label == "fresh_fruit")
    rotten_count = sum(1 for d in accepted if d.label == "rotten_fruit")
    total_count = fresh_count + rotten_count
    spoilage_rate = (rotten_count / total_count) if total_count > 0 else 0.0
    pairs = find_cross_contamination_pairs(accepted, proximity_ratio=proximity_ratio)

    if total_count == 0:
        status = "EMPTY"
        message = "Không phát hiện trái cây/nông sản đạt ngưỡng tin cậy."
        action = "Kiểm tra lại góc chụp, ánh sáng hoặc hạ nhẹ ngưỡng nếu mẫu bị khuất."
    elif rotten_count == 0:
        status = "PASS"
        message = f"Lô đạt chuẩn: {fresh_count} quả khỏe, 0 quả hỏng (0.0% hư hỏng)."
        action = "Cho phép đóng gói / nhập kho."
    elif spoilage_rate >= reject_rate or rotten_count >= min_reject_count:
        status = "REJECT_LOT"
        message = (
            f"CẢNH BÁO ĐỎ - TỪ CHỐI LÔ: {rotten_count}/{total_count} quả hỏng "
            f"({spoilage_rate * 100:.1f}%)."
        )
        action = "Cách ly toàn bộ khay/lô hàng ngay để tránh lây mốc lan rộng."
    else:
        status = "SORT_REQUIRED"
        message = (
            f"CẢNH BÁO VÀNG - CẦN PHÂN LOẠI: phát hiện {rotten_count}/{total_count} quả hỏng "
            f"({spoilage_rate * 100:.1f}%)."
        )
        action = "Nhặt bỏ quả hỏng khỏi khay trước khi đóng gói."

    if pairs:
        action += f" Phát hiện {len(pairs)} cặp quả hỏng tiếp xúc sát quả tươi (nguy cơ lây mốc chéo)."
    if uncertain:
        action += f" Có {len(uncertain)} vật thể độ tin cậy sát ngưỡng cần nhân viên nhìn lại."

    return LotDecision(
        fresh_count=fresh_count,
        rotten_count=rotten_count,
        total_count=total_count,
        uncertain_count=len(uncertain),
        spoilage_rate=spoilage_rate,
        status=status,
        cross_contamination_pairs=pairs,
        message=message,
        action=action,
    )


@dataclass
class HysteresisAlert:
    """Anti-flicker N-on / M-off state machine for video streams."""

    on_frames: int = 3
    off_frames: int = 5
    on_run: int = 0
    off_run: int = 0
    alert: bool = False

    def __post_init__(self) -> None:
        if self.on_frames < 1 or self.off_frames < 1:
            raise ValueError("on_frames and off_frames must be >= 1")

    def update(self, seen: bool) -> bool:
        """Update state with current frame detection flag and return stabilized alert."""
        if seen:
            self.on_run += 1
            self.off_run = 0
        else:
            self.on_run = 0
            self.off_run += 1

        if self.on_run >= self.on_frames:
            self.alert = True
        if self.off_run >= self.off_frames:
            self.alert = False
        return self.alert

    def reset(self) -> None:
        self.on_run = 0
        self.off_run = 0
        self.alert = False


@dataclass
class SlidingCountSmoother:
    """Median count smoother over recent W frames."""

    window_size: int = 10
    _fresh_hist: deque[int] = field(init=False)
    _rotten_hist: deque[int] = field(init=False)

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        self._fresh_hist = deque(maxlen=self.window_size)
        self._rotten_hist = deque(maxlen=self.window_size)

    def update(self, fresh_count: int, rotten_count: int) -> tuple[int, int]:
        self._fresh_hist.append(int(fresh_count))
        self._rotten_hist.append(int(rotten_count))
        smooth_fresh = round(statistics.median(self._fresh_hist))
        smooth_rotten = round(statistics.median(self._rotten_hist))
        return smooth_fresh, smooth_rotten


def check_split_leakage(rows: Iterable[dict[str, str]]) -> dict[str, list[str]]:
    """Verify no source_group or sha1 leaks across train/val/test splits."""
    group_splits: dict[str, set[str]] = {}
    sha_splits: dict[str, set[str]] = {}
    for row in rows:
        split = (row.get("split") or "").strip()
        group = (row.get("source_group") or "").strip()
        sha = (row.get("sha1") or "").strip()
        if group:
            group_splits.setdefault(group, set()).add(split)
        if sha:
            sha_splits.setdefault(sha, set()).add(split)

    group_leaks = sorted(g for g, sp in group_splits.items() if len(sp) > 1)
    sha_leaks = sorted(s for s, sp in sha_splits.items() if len(sp) > 1)
    return {"source_group_leaks": group_leaks, "sha1_leaks": sha_leaks}


def validate_yolo_label_line(line: str, num_classes: int = 2) -> tuple[bool, str]:
    """Validate one YOLO label row: `<cls> <cx> <cy> <w> <h>` in [0, 1]."""
    parts = line.strip().split()
    if len(parts) != 5:
        return False, f"expected 5 fields, got {len(parts)}"
    try:
        cls_id = int(parts[0])
        coords = [float(x) for x in parts[1:]]
    except ValueError as exc:
        return False, f"parse error: {exc}"

    if not (0 <= cls_id < num_classes):
        return False, f"class id {cls_id} out of [0, {num_classes - 1}]"

    cx, cy, w, h = coords
    if not all(0.0 <= v <= 1.0 for v in coords):
        return False, "coordinates out of [0, 1]"
    if w <= 0.0 or h <= 0.0:
        return False, "width and height must be > 0"
    return True, "ok"
