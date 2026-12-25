"""Tests for plate-aware multi-food detection and instance segmentation."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from ml.food_segmentation.segmenter import compute_mask_iou, crop_regions, segment_food_regions


def _make_plate_scene(num_items: int = 3) -> Image.Image:
    img = Image.new("RGB", (400, 400), (220, 220, 220))
    draw = ImageDraw.Draw(img)
    # White circular plate
    draw.ellipse((40, 40, 360, 360), fill=(245, 245, 245), outline=(180, 180, 180), width=4)
    if num_items >= 1:
        # Orange curry bowl
        draw.ellipse((90, 100, 175, 185), fill=(210, 95, 30))
    if num_items >= 2:
        # Green poriyal
        draw.ellipse((215, 105, 300, 190), fill=(55, 150, 55))
    if num_items >= 3:
        # Golden vada
        draw.ellipse((145, 220, 245, 310), fill=(195, 145, 50))
    return img


def test_segments_multiple_food_regions_and_crops():
    plate = _make_plate_scene(3)
    res = segment_food_regions(plate, min_area_fraction=0.01)
    assert len(res.regions) >= 3
    crops = crop_regions(plate, res)
    assert len(crops) == len(res.regions)
    assert all(c.width > 10 and c.height > 10 for c in crops)


def test_empty_plate_returns_zero_or_no_food_regions():
    img = Image.new("RGB", (320, 320), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    draw.ellipse((30, 30, 290, 290), fill=(245, 245, 245), outline=(210, 210, 210), width=2)
    res = segment_food_regions(img, min_area_fraction=0.015)
    assert len(res.regions) == 0


def test_mask_iou_computation():
    a = np.zeros((10, 10), dtype=np.uint8)
    b = np.zeros((10, 10), dtype=np.uint8)
    a[2:6, 2:6] = 1
    b[2:6, 2:6] = 1
    assert compute_mask_iou(a, b) == 1.0
    b[2:6, 2:6] = 0
    b[4:8, 4:8] = 1
    iou = compute_mask_iou(a, b)
    assert 0.1 < iou < 0.2
