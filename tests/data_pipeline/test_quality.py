"""Image integrity, deterministic manifests, deduplication and leakage tests."""
import json
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from data_pipeline.deduplication.duplicates import duplicate_components
from data_pipeline.preprocessing.manifest import build_manifest, write_manifest
from data_pipeline.splitting.groups import check_leakage, split_records
from data_pipeline.validation.images import inspect_image


def photo(path: Path, *, invert: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (128, 96), "white" if invert else "black")
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 5, 64, 72), fill="black" if invert else "white")
    image.save(path)


def test_corruption_bomb_and_resolution(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a PNG")
    assert not inspect_image(bad).valid
    path = tmp_path / "good.png"
    photo(path)
    assert inspect_image(path).valid
    assert not inspect_image(path, max_pixels=100).valid
    assert not inspect_image(path, min_side=129).valid
    assert not inspect_image(path, max_bytes=8).valid
    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (1, 1)).save(tiny)
    assert not inspect_image(tiny).valid
    flat = tmp_path / "flat.png"
    Image.new("RGB", (128, 128), "gray").save(flat)
    assert inspect_image(flat).blurry is True


def test_exif_orientation(tmp_path):
    image = Image.new("RGB", (128, 96), "white")
    exif = Image.Exif()
    exif[274] = 6
    rotated = tmp_path / "oriented.jpg"
    image.save(rotated, exif=exif)
    result = inspect_image(rotated)
    assert result.valid and (result.width, result.height) == (96, 128)


def test_duplicate_components_and_leakage():
    rows = [{"id": "a", "group_id": "one", "sha256": "X", "dhash": "0000000000000000"},
            {"id": "b", "group_id": "two", "sha256": "X", "dhash": "ffffffffffffffff"},
            {"id": "c", "group_id": "three", "sha256": "Y", "dhash": "ffffffffffffffff"},
            {"id": "d", "group_id": "three", "sha256": "Z", "dhash": "aaaaaaaaaaaaaaaa"}]
    assert duplicate_components(rows) == [["a", "b", "c"], ["d"]]
    assignment = split_records(rows)
    assert len(set(assignment.values())) == 1
    with pytest.raises(ValueError, match="duplicate leakage"):
        check_leakage(rows, {"a": "train", "b": "test", "c": "test", "d": "test"})
    with pytest.raises(ValueError, match="Group leakage"):
        check_leakage(rows, {"a": "train", "b": "train", "c": "train", "d": "test"}, max_distance=0)


def test_perceptual_duplicate_with_different_file_bytes(tmp_path):
    png = tmp_path / "first.png"
    bmp = tmp_path / "second.bmp"
    photo(png)
    with Image.open(png) as image:
        image.save(bmp)
    left = inspect_image(png)
    right = inspect_image(bmp)
    assert left.valid and right.valid
    assert left.sha256 != right.sha256
    assert left.dhash == right.dhash
    assert duplicate_components([{"id": "png", "sha256": left.sha256, "dhash": left.dhash},
                                 {"id": "bmp", "sha256": right.sha256, "dhash": right.dhash}]) == [["bmp", "png"]]


def test_manifest_determinism_corrupt_and_duplicate(tmp_path):
    root = tmp_path / "images"
    first = root / "dish_one" / "rgb.png"
    second = root / "dish_two" / "rgb.png"
    photo(first)
    second.parent.mkdir(parents=True)
    second.write_bytes(first.read_bytes())
    third = root / "dish_three" / "rgb.png"
    third.parent.mkdir(parents=True)
    third.write_bytes(b"corrupted")
    manifest = build_manifest(root)
    assert manifest == build_manifest(root)
    assert manifest["duplicate_components"] == [["dish_one/rgb.png", "dish_two/rgb.png"]]
    lookup = {row["id"]: row for row in manifest["records"]}
    assert lookup["dish_one/rgb.png"]["split"] == lookup["dish_two/rgb.png"]["split"]
    assert lookup["dish_three/rgb.png"]["split"] is None
    output = tmp_path / "result.json"
    write_manifest(manifest, output)
    original = output.read_bytes()
    write_manifest(build_manifest(root), output)
    assert original == output.read_bytes()
    assert json.loads(original)["image_root"] == "."


def test_reject_symlink_and_root_without_group(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    photo(root / "rgb.png")
    with pytest.raises(ValueError, match="group required"):
        build_manifest(root)
    (root / "rgb.png").unlink()
    target = tmp_path / "outside.png"
    photo(target)
    link = root / "dish_one" / "rgb.png"
    link.parent.mkdir()
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError, match="symlinked"):
        build_manifest(root)
