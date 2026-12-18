"""Input validation and decoding. Identify by content (magic bytes), not by extension alone."""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .errors import CorruptInputError, InputTooLargeError, UnsupportedInputError

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


@dataclass
class MediaItem:
    path: Path
    kind: str  # image | video | audio


def _sniff(head: bytes) -> str | None:
    if head[:3] == b"\xff\xd8\xff" or head[:8] == b"\x89PNG\r\n\x1a\n" or head[:2] == b"BM":
        return "image"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "image"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio"
    if head[:4] in (b"fLaC", b"OggS") or head[:3] == b"ID3" or head[:2] in (b"\xff\xfb", b"\xff\xf3"):
        return "audio"
    if head[4:8] == b"ftyp":                      # mp4/mov/m4a share this box
        return "audio" if head[8:12] in (b"M4A ", b"M4B ") else "video"
    if head[:4] == b"\x1aE\xdf\xa3" or (head[:4] == b"RIFF" and head[8:12] == b"AVI "):
        return "video"
    return None


def identify(path: str | Path, max_mb: float) -> MediaItem:
    p = Path(path)
    if not p.is_file():
        raise UnsupportedInputError(f"File not found: {p.name}")
    size_mb = p.stat().st_size / 1e6
    if size_mb == 0:
        raise CorruptInputError(f"{p.name} is empty.")
    if size_mb > max_mb:
        raise InputTooLargeError(f"{p.name} is {size_mb:.0f} MB; the limit is {max_mb:.0f} MB.")
    with open(p, "rb") as f:
        kind = _sniff(f.read(16))
    ext = p.suffix.lower()
    if kind is None:
        if ext in IMAGE_EXT | VIDEO_EXT | AUDIO_EXT:
            raise CorruptInputError(f"{p.name} has a media extension but its contents are not a recognised format.")
        raise UnsupportedInputError(
            f"{p.name}: unsupported type. Use an image (jpg/png/webp), video (mp4/mov/webm) or audio (wav/mp3/flac)."
        )
    return MediaItem(p, kind)


def load_image(path: Path, max_side: int) -> tuple[Image.Image, np.ndarray]:
    """Return (PIL image with EXIF intact, RGB uint8 array resized to max_side)."""
    try:
        pil = Image.open(path)
        pil.load()
    except (UnidentifiedImageError, OSError) as e:
        raise CorruptInputError(f"Could not decode image {path.name}: {e}") from e
    rgb = pil.convert("RGB")
    scale = max_side / max(rgb.size)
    if scale < 1:
        rgb = rgb.resize((round(rgb.width * scale), round(rgb.height * scale)), Image.LANCZOS)
    return pil, np.asarray(rgb)


def sample_frames(path: Path, n: int, max_seconds: float) -> tuple[list[np.ndarray], float]:
    """Uniformly sample n RGB frames. Returns (frames, fps)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise CorruptInputError(f"Could not open video {path.name}.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if total <= 0:
        cap.release()
        raise CorruptInputError(f"{path.name} has no readable frames.")
    total = min(total, int(max_seconds * fps))
    idx = np.linspace(0, total - 1, num=min(n, total)).astype(int)
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < 2:
        raise CorruptInputError(f"Only {len(frames)} frame(s) could be decoded from {path.name}.")
    return frames, fps


def load_audio(path: Path, sr: int, max_seconds: float) -> np.ndarray | None:
    """Decode audio (or a video's soundtrack) to mono float32 at `sr` via ffmpeg. None if no audio track."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
               "-t", str(max_seconds), "-f", "wav", tmp.name]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=120)
        except FileNotFoundError as e:
            raise CorruptInputError("ffmpeg is required for audio/video input; see README setup.") from e
        if r.returncode != 0:
            msg = r.stderr.decode(errors="ignore")
            if "does not contain any stream" in msg or "Output file is empty" in msg or "matches no streams" in msg:
                return None
            raise CorruptInputError(f"Could not decode audio from {path.name}.")
        import soundfile as sf
        try:
            y, _ = sf.read(tmp.name, dtype="float32")
        except Exception:
            return None
    return y if y.size else None
