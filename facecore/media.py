"""Photo and video file helpers for the web app (no Streamlit imports, so testable)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from facecore.pipeline import FaceBlurPipeline

# Browsers only play H.264 (not OpenCV's default mp4v) inside an .mp4, so we encode with
# PyAV/FFmpeg. libx264 is preferred; Apple's hardware encoder is the fallback.
_H264_ENCODERS = ("libx264", "h264_videotoolbox")


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes to a BGR array. Raises ValueError if unreadable."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("That file isn't a readable image (JPG, PNG, BMP or WebP).")
    return image


def encode_png(image_bgr: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Could not encode the result as PNG.")
    return buffer.tobytes()


@dataclass(frozen=True)
class VideoStats:
    frames: int
    blurred_frames: int
    fps: float


def _open_h264_stream(container, fps: float, width: int, height: int):
    rate = Fraction(fps).limit_denominator(1001)
    for codec in _H264_ENCODERS:
        try:
            stream = container.add_stream(codec, rate=rate)
        except (av.error.FFmpegError, ValueError):
            continue
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        return stream
    raise RuntimeError(f"No H.264 encoder available (tried {', '.join(_H264_ENCODERS)}).")


def process_video(
    input_path: Path,
    output_path: Path,
    pipeline: FaceBlurPipeline,
    on_progress: Callable[[int, int], None] | None = None,
) -> VideoStats:
    """Blur a video file frame by frame into a browser-playable H.264 .mp4.

    Audio is not copied. on_progress(done_frames, total_frames) is called every
    few frames; total may be 0 if the container doesn't say.
    """
    reader = cv2.VideoCapture(str(input_path))
    if not reader.isOpened():
        raise ValueError("Couldn't open that video. Try MP4 or MOV.")
    fps = reader.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 30.0
    total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
    pipeline.tracker.reset()

    frames = blurred = 0
    try:
        with av.open(str(output_path), mode="w") as container:
            stream = None
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                # yuv420p needs even dimensions; drop a stray last row/column if odd.
                frame = frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2]
                if stream is None:
                    stream = _open_h264_stream(container, fps, frame.shape[1], frame.shape[0])

                result = pipeline.process(frame)
                blurred += result.blurred_box is not None
                video_frame = av.VideoFrame.from_ndarray(result.image, format="bgr24")
                container.mux(stream.encode(video_frame))
                frames += 1
                if on_progress and frames % 10 == 0:
                    on_progress(frames, total)

            if stream is None:
                raise ValueError("That video has no readable frames.")
            container.mux(stream.encode(None))  # flush frames buffered in the encoder
    finally:
        reader.release()

    if on_progress:
        on_progress(frames, frames)
    return VideoStats(frames, blurred, fps)
