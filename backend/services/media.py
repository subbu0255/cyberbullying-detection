"""ffmpeg helpers shared by the audio and video pipelines."""

import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

SAMPLE_RATE = 16_000


def ffmpeg_exe() -> str:
    """Return a usable ffmpeg binary (system first, then imageio-ffmpeg)."""
    system = shutil.which("ffmpeg")
    if system:
        return system

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on host
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg or `pip install imageio-ffmpeg`."
        ) from exc


@contextmanager
def temp_file(data: bytes, suffix: str = "") -> Iterator[Path]:
    fd, name = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        yield Path(name)
    finally:
        try:
            os.remove(name)
        except OSError:
            pass


def suffix_for(filename: Optional[str], default: str) -> str:
    if filename and "." in filename:
        return "." + filename.rsplit(".", 1)[-1].lower()
    return default


def _run_ffmpeg(args: list) -> subprocess.CompletedProcess:
    return subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        timeout=600,
    )


def extract_wav(source: Path) -> Optional[bytes]:
    """Convert any audio/video file to 16 kHz mono WAV bytes.

    Returns None when the file has no audio stream.
    """
    fd, out_name = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        proc = _run_ffmpeg(
            ["-i", str(source), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-f", "wav", out_name]
        )
        data = Path(out_name).read_bytes()
        if proc.returncode != 0 or len(data) <= 44:
            return None
        return data
    finally:
        try:
            os.remove(out_name)
        except OSError:
            pass


def wav_to_array(wav_bytes: bytes) -> np.ndarray:
    """Decode 16-bit PCM WAV bytes into a float32 numpy array."""
    import io
    import wave

    with wave.open(io.BytesIO(wav_bytes)) as wav:
        frames = wav.readframes(wav.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def wav_duration(wav_bytes: bytes) -> float:
    import io
    import wave

    with wave.open(io.BytesIO(wav_bytes)) as wav:
        return wav.getnframes() / float(wav.getframerate() or SAMPLE_RATE)
