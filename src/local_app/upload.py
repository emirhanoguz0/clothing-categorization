"""EXP-018 bounded JPEG/PNG upload validation; no model imports."""
from __future__ import annotations

MAX_PHOTO_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 35_000_000
MAX_LIVE_BYTES = 2 * 1024 * 1024
MAX_LIVE_EDGE = 960


class InputError(ValueError):
    def __init__(self, message, *, code='INPUT_INVALID'):
        super().__init__(message)
        self.code = code


def validate_image_bytes(raw: bytes, content_type: str, *, live: bool = False) -> str:
    """Bounded image decode check; avoid trusting filename/MIME supplied by the browser."""
    if live and not 0 < len(raw) <= MAX_LIVE_BYTES:
        raise InputError("Live frame exceeds its byte limit", code='LIVE_FRAME_INVALID')
    if live and content_type != 'image/jpeg':
        raise InputError("Live frame must be JPEG", code='LIVE_FRAME_INVALID')
    if not 0 < len(raw) <= MAX_PHOTO_BYTES:
        raise InputError("Photo must be 1 byte to 30 MiB", code='PHOTO_SIZE_INVALID')
    if content_type == "image/png" and raw.startswith(b"\x89PNG\r\n\x1a\n"):
        ext, fmt = ".png", "PNG"
    elif content_type == "image/jpeg" and raw.startswith(b"\xff\xd8\xff"):
        ext, fmt = ".jpg", "JPEG"
    else:
        raise InputError("Only genuine JPEG or PNG images are accepted", code='PHOTO_FORMAT_INVALID')
    from io import BytesIO
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format != fmt or image.width < 1 or image.height < 1:
                raise InputError("Unexpected image format or dimensions", code='PHOTO_FORMAT_INVALID')
            if image.width * image.height > MAX_PIXELS:
                raise InputError("Photo dimensions exceed 35 megapixels", code='PHOTO_DIMENSIONS_INVALID')
            if live and max(image.width, image.height) > MAX_LIVE_EDGE:
                raise InputError("Live frame exceeds its dimension limit", code='LIVE_FRAME_INVALID')
            image.verify()
    except InputError:
        raise
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as exc:
        raise InputError("Could not decode photo safely", code='PHOTO_DECODE_FAILED') from exc
    return ext
