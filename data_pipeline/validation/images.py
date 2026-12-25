"""Bounded, orientation-aware validation of untrusted image files.

Run inspection with an isolated Python interpreter (-I) when reading downloaded data.
A returned blur flag is a review signal, not a corrupted-image diagnosis.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import warnings

from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError


@dataclass(frozen=True)
class ImageResult:
    path: str
    valid: bool
    sha256: str | None = None
    width: int | None = None
    height: int | None = None
    blur_score: float | None = None
    blurry: bool | None = None
    dhash: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def inspect_image(path: str | Path, *, max_bytes: int = 20_000_000,
                  max_pixels: int = 20_000_000, min_side: int = 64,
                  max_side: int = 8192, blur_threshold: float = 20.0) -> ImageResult:
    """Verify full decode, reject bombs and bad dimensions, normalize EXIF and hash.

    Blur uses grayscale FIND_EDGES variance after shrinking to 256px maximum;
    the threshold is heuristic and should be calibrated for a given camera.
    File bytes (not decoded pixels) are SHA-256 hashed; dHash uses oriented pixels.
    """
    source = Path(path)
    if min(max_bytes, max_pixels, min_side, max_side) <= 0 or blur_threshold < 0:
        raise ValueError("Image limits must be positive and blur threshold nonnegative")
    if min_side < 3:
        raise ValueError("min_side must be at least 3 for edge estimation")
    try:
        size = source.stat().st_size
        if not source.is_file() or not 0 < size <= max_bytes:
            raise ValueError("empty file or file exceeds byte limit")
        sha = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
        # Never mutate Pillow's process-wide pixel limit (other threads may decode).
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source) as image:
                if image.width * image.height > max_pixels:
                    raise ValueError("pixel limit exceeded")
                image.verify()
            with Image.open(source) as image:
                oriented = ImageOps.exif_transpose(image)
                oriented.load()  # fail on truncated/corrupt compressed image data
                width, height = oriented.size
                if min(width, height) < min_side or max(width, height) > max_side:
                    raise ValueError("image dimensions outside allowed range")
                gray = oriented.convert("L")
                small = gray.copy()
                small.thumbnail((256, 256), Image.Resampling.LANCZOS)
                edges = small.filter(ImageFilter.FIND_EDGES)
                # FIND_EDGES injects a bright artificial border even for flat
                # images; exclude it before computing focus variance.
                edges = edges.crop((1, 1, edges.width - 1, edges.height - 1))
                score = round(ImageStat.Stat(edges).var[0], 4)
                sample = gray.resize((9, 8), Image.Resampling.LANCZOS)
                values = list(sample.getdata())
                bits = 0
                for row in range(8):
                    for col in range(8):
                        bits = (bits << 1) | (values[row * 9 + col] > values[row * 9 + col + 1])
                return ImageResult(str(source), True, sha.hexdigest(), width, height,
                                   score, score < blur_threshold, f"{bits:016x}")
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        return ImageResult(str(source), False, error=f"{type(exc).__name__}: {exc}")
