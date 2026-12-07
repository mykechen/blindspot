"""Stage 3: blur only your face, with tracking so the blur stays put and doesn't flicker.

Enroll first with stage2_recognize.py (click your face) or stage2_enroll.py (photos).

Usage:
    python stage3_blur.py                                   # live webcam
    python stage3_blur.py --image photo.jpg --output out.jpg
    python stage3_blur.py --video clip.mp4 --output out.mp4

Options: --method pixelate|gaussian  --pixels 14  --padding 0.05  --threshold 0.363
         --resolution 1280x720  --no-boxes

Webcam keys:
    [ / ]  bigger / smaller pixels        m   switch pixelate / gaussian
    + / -  threshold up / down            b   show / hide boxes
    q / Esc  quit
"""

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from facecore.blur import BLUR_METHODS
from facecore.detector import FaceDetector
from facecore.enrollment import DEFAULT_ENROLLMENT_PATH, load_enrollment
from facecore.pipeline import MAX_PRIVATE_PIXEL_BLOCKS, FaceBlurPipeline, PipelineSettings
from facecore.recognizer import DEFAULT_MATCH_THRESHOLD, FaceRecognizer
from facecore.visualize import draw_status

WINDOW_NAME = "Stage 3 - Blur (q quit, [ ] pixel size, m method, b boxes)"
THRESHOLD_STEP = 0.02
PIXEL_BLOCK_STEP = 2
MIN_PIXEL_BLOCKS, MAX_PIXEL_BLOCKS = 6, 30
MAX_CONSECUTIVE_FAILED_READS = 60


def parse_resolution(text: str) -> tuple[int, int]:
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT like 1280x720, got {text!r}") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("width and height must be positive")
    return width, height


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="Blur a still photo")
    source.add_argument("--video", type=Path, help="Blur a video file")
    parser.add_argument("--output", type=Path, help="Where to save the image/video result")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--resolution", type=parse_resolution, default=(1280, 720),
        help="Webcam resolution to request (default 1280x720; 1080p is ~2x the work per frame)",
    )
    parser.add_argument("--enrollment", type=Path, default=DEFAULT_ENROLLMENT_PATH)
    parser.add_argument("--threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
    parser.add_argument("--method", choices=BLUR_METHODS, default="pixelate")
    parser.add_argument(
        "--pixels", type=int, default=14,
        help=f"Pixelate: about how many blocks across your face (above {MAX_PRIVATE_PIXEL_BLOCKS} may stay recognizable)",
    )
    parser.add_argument("--padding", type=float, default=0.05, help="Extra margin around the face, as a fraction")
    parser.add_argument("--no-boxes", action="store_true", help="Don't draw boxes or labels")
    parser.add_argument("--no-mirror", action="store_true", help="Webcam: don't mirror the display")
    args = parser.parse_args()
    if args.video and not args.output:
        parser.error("--video needs --output")
    return args


def run_on_image(args, pipeline: FaceBlurPipeline) -> int:
    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Could not read image {args.image}", file=sys.stderr)
        return 1
    result = pipeline.process(image)
    print(f"{len(result.candidates)} face(s); blurred: {'yes' if result.blurred_box else 'no match'}")
    if args.output:
        cv2.imwrite(str(args.output), result.image)
        print(f"Saved {args.output}")
    else:
        cv2.imshow(WINDOW_NAME, result.image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_on_video(args, pipeline: FaceBlurPipeline) -> int:
    reader = cv2.VideoCapture(str(args.video))
    if not reader.isOpened():
        print(f"Could not open video {args.video}", file=sys.stderr)
        return 1
    fps = reader.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)), int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        print(f"Could not create output video {args.output}", file=sys.stderr)
        return 1

    frames = blurred = 0
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            result = pipeline.process(frame)
            writer.write(result.image)
            frames += 1
            blurred += result.blurred_box is not None
            if frames % 30 == 0:
                print(f"\r{frames}/{total or '?'} frames", end="", flush=True)
    finally:
        reader.release()
        writer.release()
    print(f"\rProcessed {frames} frames; your face blurred in {blurred}. Saved {args.output}")
    return 0


@dataclass
class SessionStats:
    """Where each frame's time went, so a low FPS can be pinned on a cause."""

    states: dict[str, int] = field(default_factory=lambda: {"tracking": 0, "coasting": 0, "lost": 0})
    camera_s: float = 0.0
    processing_s: float = 0.0
    display_s: float = 0.0
    frame_size: tuple[int, int] | None = None

    def print_summary(self, seconds: float) -> None:
        frames = sum(self.states.values())
        if frames == 0:
            print("No frames processed.")
            return
        blurred = self.states["tracking"] + self.states["coasting"]
        per_frame = lambda total: total / frames * 1000  # noqa: E731
        width, height = self.frame_size
        print(
            f"{frames} frames at {width}x{height} in {seconds:.0f}s ({frames / max(seconds, 1e-6):.0f} fps avg). "
            f"Your face blurred in {blurred / frames:.0%} of frames "
            f"(tracking {self.states['tracking']}, coasting {self.states['coasting']}, "
            f"not found {self.states['lost']}).\n"
            f"Per frame: waiting for camera {per_frame(self.camera_s):.1f} ms, "
            f"processing {per_frame(self.processing_s):.1f} ms, display {per_frame(self.display_s):.1f} ms."
        )


def open_camera(index: int, resolution: tuple[int, int]) -> cv2.VideoCapture | None:
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        return None
    # A request, not a guarantee: the camera picks its closest supported mode.
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    return capture


def handle_key(key: int, pipeline: FaceBlurPipeline) -> bool:
    """Apply a keyboard command. Returns False when the user wants to quit."""
    settings = pipeline.settings
    if key in (ord("q"), 27):
        return False
    if key == ord("m"):
        index = BLUR_METHODS.index(settings.blur_method)
        settings.blur_method = BLUR_METHODS[(index + 1) % len(BLUR_METHODS)]
    elif key == ord("b"):
        settings.draw_boxes = not settings.draw_boxes
    elif key == ord("]"):
        settings.pixel_blocks = min(settings.pixel_blocks + PIXEL_BLOCK_STEP, MAX_PIXEL_BLOCKS)
    elif key == ord("["):
        settings.pixel_blocks = max(settings.pixel_blocks - PIXEL_BLOCK_STEP, MIN_PIXEL_BLOCKS)
    elif key in (ord("+"), ord("=")):
        settings.match_threshold = min(settings.match_threshold + THRESHOLD_STEP, 1.0)
    elif key in (ord("-"), ord("_")):
        settings.match_threshold = max(settings.match_threshold - THRESHOLD_STEP, 0.0)
    return True


def run_on_webcam(args, pipeline: FaceBlurPipeline) -> int:
    capture = open_camera(args.camera, args.resolution)
    if capture is None:
        print(f"Could not open camera {args.camera}. Check camera permissions.", file=sys.stderr)
        return 1

    settings = pipeline.settings
    stats = SessionStats()
    failed_reads = 0
    smoothed_fps, last = 0.0, time.perf_counter()
    started = last
    try:
        while True:
            t_read = time.perf_counter()
            ok, frame = capture.read()
            t_process = time.perf_counter()
            if not ok:
                failed_reads += 1
                if failed_reads > MAX_CONSECUTIVE_FAILED_READS:
                    print("Camera returned no frames.", file=sys.stderr)
                    return 1
                cv2.waitKey(50)
                continue
            failed_reads = 0
            stats.frame_size = (frame.shape[1], frame.shape[0])

            result = pipeline.process(frame, mirror=not args.no_mirror)
            stats.states[result.track.state] += 1
            t_display = time.perf_counter()

            fps = 1.0 / max(t_display - last, 1e-6)
            smoothed_fps = fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * fps
            last = t_display
            if settings.blur_method == "gaussian":
                pixel_info = "gaussian"
            else:
                pixel_info = f"{settings.pixel_blocks} blocks"
                if settings.pixel_blocks > MAX_PRIVATE_PIXEL_BLOCKS:
                    pixel_info += " (may be recognizable!)"
            draw_status(
                result.image,
                f"{pixel_info}  threshold {settings.match_threshold:.3f}  {result.track.state}  {smoothed_fps:.0f} fps",
            )
            cv2.imshow(WINDOW_NAME, result.image)
            keep_going = handle_key(cv2.waitKey(1) & 0xFF, pipeline)
            t_done = time.perf_counter()

            stats.camera_s += t_process - t_read
            stats.processing_s += t_display - t_process
            stats.display_s += t_done - t_display
            if not keep_going:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        stats.print_summary(time.perf_counter() - started)
    return 0


def main() -> int:
    args = parse_args()
    try:
        # Lower than Stage 1's 0.8: turned or tilted faces score 0.6-0.8, and missing them
        # is what makes the blur drop. The tracker keeps false positives harmless.
        detector = FaceDetector(score_threshold=0.6)
        recognizer = FaceRecognizer()
        references = load_enrollment(args.enrollment)
    except (FileNotFoundError, ValueError) as exc:
        print(f"{exc}\nTip: run `python stage2_recognize.py` and click your face to enroll.", file=sys.stderr)
        return 1

    settings = PipelineSettings(
        match_threshold=args.threshold,
        blur_method=args.method,
        padding=args.padding,
        pixel_blocks=args.pixels,
        draw_boxes=not args.no_boxes,
    )
    pipeline = FaceBlurPipeline(detector, recognizer, references, settings)

    if args.image:
        return run_on_image(args, pipeline)
    if args.video:
        return run_on_video(args, pipeline)
    return run_on_webcam(args, pipeline)


if __name__ == "__main__":
    sys.exit(main())
