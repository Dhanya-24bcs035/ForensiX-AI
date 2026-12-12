"""Safe upload handling. Uploaded names are never used as paths."""
from __future__ import annotations

import io
import re
import shutil
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

ALLOWED = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
MAGIC = {"JPEG": (b"\xff\xd8\xff",), "PNG": (b"\x89PNG\r\n\x1a\n",)}


def clean_filename(name: str | None) -> str:
    base = Path((name or "image").replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base)[:120]
    return base or "image"


async def read_and_validate(file: UploadFile, max_mb: int, max_pixels: int):
    """Returns (bytes, format, width, height). Raises HTTPException on any problem."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(415, "Only JPG, JPEG and PNG images are supported.")
    limit = max_mb * 1024 * 1024
    buf = bytearray()
    while chunk := await file.read(1024 * 1024):
        buf.extend(chunk)
        if len(buf) > limit:
            raise HTTPException(413, f"File is larger than {max_mb} MB.")
    data = bytes(buf)
    if not data:
        raise HTTPException(400, "The file is empty.")
    fmt = ALLOWED[ext]
    if not any(data.startswith(m) for m in MAGIC[fmt]):
        raise HTTPException(415, "File content does not match its extension.")
    try:
        Image.MAX_IMAGE_PIXELS = max_pixels
        with Image.open(io.BytesIO(data)) as im:
            if im.format != fmt:
                raise HTTPException(415, "File content does not match its extension.")
            w, h = im.size
            im.verify()
        if w * h > max_pixels:
            raise HTTPException(413, "Image resolution is too large.")
        if min(w, h) < 32:
            raise HTTPException(400, "Image is too small (minimum 32x32).")
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, Exception):
        raise HTTPException(400, "The file is not a valid image.")
    return data, fmt, w, h


class Storage:
    def __init__(self, base: Path):
        self.base = base

    def dir(self, user_id: str, analysis_id: str) -> Path:
        d = self.base / "analyses" / user_id / analysis_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def delete_analysis(self, user_id: str, analysis_id: str):
        d = self.base / "analyses" / user_id / analysis_id
        if d.exists() and d.is_dir() and self.base.resolve() in d.resolve().parents:
            shutil.rmtree(d, ignore_errors=True)

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex
