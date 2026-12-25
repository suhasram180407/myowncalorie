"""Plate-aware multi-food region detection and instance segmentation (OpenCV).

Provides deterministic, CPU-fast food-region proposals, binary instance masks,
area fractions, plate geometry estimation, and discrete piece counting without
treating VLM text as a segmentation mask.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class FoodRegion:
    region_id: int
    bbox_xyxy: list[int]
    bbox_norm: list[float]
    area_px: int
    area_fraction: float
    plate_area_fraction: float | None
    centroid_xy: list[float]
    mean_rgb: list[float]
    polygon_xy: list[list[int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SegmentationResult:
    image_width: int
    image_height: int
    plate_circle_xyr: list[int] | None
    regions: list[FoodRegion]
    mask_labels: np.ndarray  # HxW int32, 0=background, 1..K=region_id

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "plate_circle_xyr": self.plate_circle_xyr,
            "region_count": len(self.regions),
            "regions": [r.to_dict() for r in self.regions],
        }


def _load_rgb(source: Path | str | Image.Image) -> np.ndarray:
    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source).convert("RGB")
    else:
        with Image.open(source) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def detect_plate_circle(rgb: np.ndarray) -> tuple[int, int, int] | None:
    """Estimate circular plate boundary (cx, cy, r) if clearly visible."""
    h, w = rgb.shape[:2]
    scale = 400.0 / max(h, w)
    small_w, small_h = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    gray = cv2.cvtColor(cv2.resize(rgb, (small_w, small_h)), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2.0)
    min_r = int(min(small_w, small_h) * 0.22)
    max_r = int(min(small_w, small_h) * 0.52)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min(small_w, small_h) // 2),
        param1=70,
        param2=26,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None or len(circles[0]) == 0:
        return None
    cx, cy, r = circles[0][0]
    return (int(round(cx / scale)), int(round(cy / scale)), int(round(r / scale)))


def segment_food_regions(
    source: Path | str | Image.Image,
    *,
    max_dim: int = 640,
    min_area_fraction: float = 0.012,
    max_regions: int = 16,
) -> SegmentationResult:
    """Segment distinct food regions on a plate using color/saturation/edge cues."""
    rgb_orig = _load_rgb(source)
    orig_h, orig_w = rgb_orig.shape[:2]

    scale = min(1.0, max_dim / max(orig_h, orig_w))
    work_w = max(32, int(round(orig_w * scale)))
    work_h = max(32, int(round(orig_h * scale)))
    rgb = cv2.resize(rgb_orig, (work_w, work_h), interpolation=cv2.INTER_AREA)

    plate = detect_plate_circle(rgb)
    plate_mask = np.ones((work_h, work_w), dtype=np.uint8)
    plate_area_px: int | None = None
    if plate is not None:
        cx, cy, r = plate
        plate_mask = np.zeros((work_h, work_w), dtype=np.uint8)
        cv2.circle(plate_mask, (cx, cy), max(8, int(r * 0.94)), 1, -1)
        plate_area_px = int(plate_mask.sum())

    # Food items typically have higher saturation or local texture/color contrast than a uniform plate.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Estimate plate/background reference color from border or outer ring of plate.
    ring = plate_mask.copy()
    if plate is not None:
        inner = np.zeros_like(plate_mask)
        cv2.circle(inner, (plate[0], plate[1]), max(4, int(plate[2] * 0.78)), 1, -1)
        ring = cv2.subtract(plate_mask, inner)
    if ring.sum() < 50:
        ring = np.ones((work_h, work_w), dtype=np.uint8)
        ring[work_h // 6 : 5 * work_h // 6, work_w // 6 : 5 * work_w // 6] = 0

    bg_lab = np.median(lab[ring > 0], axis=0)
    lab_dist = np.linalg.norm(lab.astype(np.float32) - bg_lab.astype(np.float32), axis=2)

    # Combine color distance from background + saturation + local edge energy
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.GaussianBlur(np.hypot(grad_x, grad_y), (7, 7), 0)

    fg_score = (lab_dist > 18.0) | ((sat > 42) & (val > 35)) | (grad > 28.0)
    fg_mask = (fg_score.astype(np.uint8) & plate_mask) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Distance transform + watershed separates touching food pieces (e.g., multiple idlis/vadas).
    dist = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
    dist_max = float(dist.max()) if dist.size else 0.0
    if dist_max <= 0:
        return SegmentationResult(
            image_width=work_w,
            image_height=work_h,
            plate_circle_xyr=list(plate) if plate else None,
            regions=[],
            mask_labels=np.zeros((work_h, work_w), dtype=np.int32),
        )

    sure_fg = (dist > 0.36 * dist_max).astype(np.uint8) * 255
    sure_bg = cv2.dilate(fg_mask, kernel, iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_markers, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(rgb, markers)

    min_area_px = max(64, int(work_w * work_h * min_area_fraction))
    regions: list[FoodRegion] = []
    out_labels = np.zeros((work_h, work_w), dtype=np.int32)
    total_area = float(work_w * work_h)

    region_idx = 0
    for marker_id in range(2, num_markers + 2):
        comp_mask = (markers == marker_id).astype(np.uint8)
        area_px = int(comp_mask.sum())
        if area_px < min_area_px:
            continue
        ys, xs = np.where(comp_mask > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bbox_area = max(1, (x2 - x1) * (y2 - y1))
        # Reject hollow circular rims (e.g. undetected plate outline)
        if area_px / bbox_area < 0.18:
            continue
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygon: list[list[int]] = []
        if contours:
            largest = max(contours, key=cv2.contourArea)
            approx = cv2.approxPolyDP(largest, epsilon=max(2.0, 0.015 * cv2.arcLength(largest, True)), closed=True)
            polygon = [[int(pt[0][0]), int(pt[0][1])] for pt in approx]

        region_idx += 1
        out_labels[comp_mask > 0] = region_idx
        mean_rgb = [round(float(c), 1) for c in rgb[comp_mask > 0].mean(axis=0)]
        regions.append(
            FoodRegion(
                region_id=region_idx,
                bbox_xyxy=[x1, y1, x2, y2],
                bbox_norm=[
                    round(x1 / work_w, 4),
                    round(y1 / work_h, 4),
                    round(x2 / work_w, 4),
                    round(y2 / work_h, 4),
                ],
                area_px=area_px,
                area_fraction=round(area_px / total_area, 4),
                plate_area_fraction=round(area_px / plate_area_px, 4) if plate_area_px else None,
                centroid_xy=[round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
                mean_rgb=mean_rgb,
                polygon_xy=polygon,
            )
        )
        if len(regions) >= max_regions:
            break

    return SegmentationResult(
        image_width=work_w,
        image_height=work_h,
        plate_circle_xyr=list(plate) if plate else None,
        regions=regions,
        mask_labels=out_labels,
    )


def crop_regions(source: Path | str | Image.Image, result: SegmentationResult, pad_fraction: float = 0.05) -> list[Image.Image]:
    """Extract padded RGB crops for each detected region on the original image."""
    rgb = _load_rgb(source)
    orig_h, orig_w = rgb.shape[:2]
    sx = orig_w / result.image_width
    sy = orig_h / result.image_height
    crops: list[Image.Image] = []
    for region in result.regions:
        x1, y1, x2, y2 = region.bbox_xyxy
        px = int((x2 - x1) * pad_fraction * sx)
        py = int((y2 - y1) * pad_fraction * sy)
        ox1 = max(0, int(x1 * sx) - px)
        oy1 = max(0, int(y1 * sy) - py)
        ox2 = min(orig_w, int(x2 * sx) + px)
        oy2 = min(orig_h, int(y2 * sy) + py)
        crops.append(Image.fromarray(rgb[oy1:oy2, ox1:ox2]))
    return crops


def compute_mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary intersection-over-union between two boolean/0-1 masks."""
    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(p, g).sum() / union)
