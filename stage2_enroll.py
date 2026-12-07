"""Stage 2a: enroll your face from one or more reference photos.

Usage:
    python stage2_enroll.py enroll_photos/              # every image in a folder
    python stage2_enroll.py me1.jpg me2.jpg me3.png     # specific files
    python stage2_enroll.py --forget                    # delete your stored embedding

Tips for good reference photos: 3-5 photos, only you in frame, good light, a mix of
straight-on and slight left/right angles, with and without glasses if you wear them.
"""

import argparse
import sys
from pathlib import Path

import cv2

from facecore.detector import FaceDetector
from facecore.enrollment import DEFAULT_ENROLLMENT_PATH, delete_enrollment, enroll, save_enrollment
from facecore.recognizer import FaceRecognizer

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="*", type=Path, help="Image files and/or folders of images")
    parser.add_argument("--output", type=Path, default=DEFAULT_ENROLLMENT_PATH, help="Where to save embeddings")
    parser.add_argument("--forget", action="store_true", help="Delete the stored embedding and exit")
    return parser.parse_args()


def expand_photo_paths(inputs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        if item.is_dir():
            paths.extend(sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS))
        else:
            paths.append(item)
    return paths


def main() -> int:
    args = parse_args()

    if args.forget:
        deleted = delete_enrollment(args.output)
        print(f"Deleted {args.output}" if deleted else f"Nothing to delete at {args.output}")
        return 0

    photo_paths = expand_photo_paths(args.photos)
    if not photo_paths:
        print("Give at least one photo or folder. See --help.", file=sys.stderr)
        return 1

    images = []
    for path in photo_paths:
        image = cv2.imread(str(path))  # returns None (no exception) for missing/unreadable files
        if image is None:
            print(f"✗ {path}: not found or not a readable image", file=sys.stderr)
            continue
        images.append((path.name, image))

    try:
        detector = FaceDetector(score_threshold=0.6)  # permissive: we judge quality ourselves
        recognizer = FaceRecognizer()
        report = enroll(images, detector, recognizer)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Enrollment failed: {exc}", file=sys.stderr)
        return 1

    for name in report.used:
        print(f"✓ {name}")
    for name, reason in report.skipped:
        print(f"✗ {name}: {reason}")
    for warning in report.warnings:
        print(f"⚠ {warning}")

    save_enrollment(report.embeddings, args.output)
    print(f"\nSaved {len(report.used)} reference embedding(s) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
