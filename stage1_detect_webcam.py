"""Stage 1: detect every face on the webcam and draw a bounding box around each.

Run:   python stage1_detect_webcam.py
Keys:  q or Esc = quit,  l = toggle landmarks
"""

import argparse
import sys
import time

import cv2

from facecore.detector import DEFAULT_MODEL_PATH, FaceDetector, draw_faces

WINDOW_NAME = "Stage 1 - Face detection (q to quit)"
# ~3 seconds at 50 ms per retry: enough for a camera to warm up, short enough to fail fast.
MAX_CONSECUTIVE_FAILED_READS = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (0 = default webcam)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to the YuNet .onnx file")
    parser.add_argument("--score-threshold", type=float, default=0.8, help="Min detection confidence, 0..1")
    parser.add_argument("--no-mirror", action="store_true", help="Don't flip the image horizontally")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        detector = FaceDetector(args.model, score_threshold=args.score_threshold)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print(
            f"Could not open camera {args.camera}. On macOS, allow camera access for your "
            "terminal app in System Settings → Privacy & Security → Camera, then restart the terminal.",
            file=sys.stderr,
        )
        return 1

    show_landmarks = True
    failed_reads = 0
    smoothed_fps = 0.0
    last_time = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                # macOS cameras often return empty frames while warming up or right after
                # permission is granted, so only give up after a sustained run of failures.
                failed_reads += 1
                if failed_reads > MAX_CONSECUTIVE_FAILED_READS:
                    print(
                        f"Camera returned no frames for {MAX_CONSECUTIVE_FAILED_READS} attempts. "
                        "Check that no other app is using it and that camera access is allowed.",
                        file=sys.stderr,
                    )
                    return 1
                time.sleep(0.05)
                continue
            failed_reads = 0

            # Mirror so moving left moves you left on screen. We flip BEFORE detecting,
            # so the boxes line up with what you see.
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            faces = detector.detect(frame)
            draw_faces(frame, faces, show_landmarks=show_landmarks)

            # Exponential moving average keeps the FPS readout from jittering —
            # the same smoothing idea we'll use for the blur box in Stage 3.
            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            smoothed_fps = instant_fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instant_fps
            last_time = now

            cv2.putText(
                frame, f"faces: {len(faces)}  fps: {smoothed_fps:.0f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("l"):
                show_landmarks = not show_landmarks
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
