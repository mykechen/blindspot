"""Stage 2b: detect every face, label which one is you, and enroll by clicking.

Your face gets a RED box labeled "YOU", everyone else a GREEN box. Each label shows the
similarity score, so you can see how far above or below the threshold each face is.

Usage:
    python stage2_recognize.py                               # live webcam
    python stage2_recognize.py --image group.jpg             # still photo in a window
    python stage2_recognize.py --image group.jpg --output out.jpg   # save, no window

Webcam controls:
    click a face        enroll it as you (replaces any existing enrollment)
    shift + click       add more samples of you (e.g. a new angle or glasses on)
    f                   forget: delete your stored enrollment
    + / -               raise / lower the match threshold by 0.02
    q / Esc             quit
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from facecore.detector import Face, FaceDetector
from facecore.enrollment import (
    DEFAULT_ENROLLMENT_PATH,
    LiveEnrollmentSession,
    delete_enrollment,
    face_at_point,
    load_enrollment,
    matches_existing,
    save_enrollment,
)
from facecore.recognizer import DEFAULT_MATCH_THRESHOLD, EMBEDDING_SIZE, FaceRecognizer, best_similarity
from facecore.visualize import ME_COLOR, OTHER_COLOR, draw_labeled_box, draw_status, mirror_box

WINDOW_NAME = "Stage 2 - Recognition (click your face to enroll, q to quit)"
THRESHOLD_STEP = 0.02
MAX_CONSECUTIVE_FAILED_READS = 60
MESSAGE_SECONDS = 4.0
ENROLLING_COLOR = (0, 215, 255)  # yellow
NO_REFERENCES = np.empty((0, EMBEDDING_SIZE), np.float32)


@dataclass(frozen=True)
class RecognizedFace:
    face: Face
    similarity: float | None  # None when nobody is enrolled yet
    is_me: bool


@dataclass
class Click:
    x: int
    y: int
    add_to_existing: bool


class WebcamUI:
    """Mutable state shared between the frame loop and the mouse callback."""

    def __init__(self) -> None:
        self.pending_click: Click | None = None
        self.message = ""
        self.message_until = 0.0

    def on_mouse(self, event: int, x: int, y: int, flags: int, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pending_click = Click(x, y, add_to_existing=bool(flags & cv2.EVENT_FLAG_SHIFTKEY))

    def flash(self, text: str) -> None:
        print(text)
        self.message = text
        self.message_until = time.monotonic() + MESSAGE_SECONDS

    def current_message(self) -> str:
        return self.message if time.monotonic() < self.message_until else ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, help="Process a still photo instead of the webcam")
    parser.add_argument("--output", type=Path, help="With --image: save the result here instead of showing it")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--enrollment", type=Path, default=DEFAULT_ENROLLMENT_PATH)
    parser.add_argument("--threshold", type=float, default=DEFAULT_MATCH_THRESHOLD, help="Cosine match threshold")
    parser.add_argument("--no-mirror", action="store_true", help="Webcam: don't mirror the display")
    return parser.parse_args()


def recognize_faces(
    image_bgr: np.ndarray,
    faces: list[Face],
    recognizer: FaceRecognizer,
    references: np.ndarray,
    threshold: float,
) -> list[RecognizedFace]:
    if len(references) == 0:
        return [RecognizedFace(face, None, False) for face in faces]
    results = []
    for face in faces:
        similarity = best_similarity(recognizer.embed(image_bgr, face), references)
        results.append(RecognizedFace(face, similarity, similarity >= threshold))
    return results


def annotate(frame_bgr: np.ndarray, results: list[RecognizedFace], mirror: bool) -> np.ndarray:
    """Draw results. If mirror=True, flip the frame for display and move the boxes with it.

    Why recognize on the UN-mirrored frame? Faces aren't perfectly symmetric (hair part,
    moles, asymmetric smile). Your enrolled samples are unmirrored, so comparing against a
    mirrored face would lower your score. We only mirror what you *see*.
    """
    display = cv2.flip(frame_bgr, 1) if mirror else frame_bgr.copy()
    width = frame_bgr.shape[1]
    for result in results:
        box = mirror_box(result.face.box, width) if mirror else result.face.box
        if result.similarity is None:
            draw_labeled_box(display, box, "?", OTHER_COLOR)
        elif result.is_me:
            draw_labeled_box(display, box, f"YOU {result.similarity:.2f}", ME_COLOR)
        else:
            draw_labeled_box(display, box, f"{result.similarity:.2f}", OTHER_COLOR)
    return display


def run_on_image(args, detector, recognizer, references) -> int:
    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Could not read image {args.image}", file=sys.stderr)
        return 1

    results = recognize_faces(image, detector.detect(image), recognizer, references, args.threshold)
    for result in results:
        tag = "YOU  " if result.is_me else "other"
        score = "n/a (nobody enrolled)" if result.similarity is None else f"{result.similarity:.3f}"
        print(f"{tag} similarity={score} box={result.face.box}")
    if not results:
        print("No faces detected.")

    output = annotate(image, results, mirror=False)
    draw_status(output, f"threshold {args.threshold:.3f}")
    if args.output:
        cv2.imwrite(str(args.output), output)
        print(f"Saved {args.output}")
    else:
        cv2.imshow(WINDOW_NAME, output)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def start_session_from_click(
    click: Click, faces: list[Face], frame_width: int, mirror: bool, ui: WebcamUI
) -> LiveEnrollmentSession | None:
    # The click is in display coordinates; faces are in original-frame coordinates.
    x = frame_width - 1 - click.x if mirror else click.x
    face = face_at_point(faces, x, click.y)
    if face is None:
        ui.flash("Click inside a face box to enroll it.")
        return None
    ui.flash("Enrolling... look at the camera and turn your head slightly.")
    return LiveEnrollmentSession(face.box)


def finish_session(
    session: LiveEnrollmentSession, add_to_existing: bool, references: np.ndarray, args, ui: WebcamUI
) -> np.ndarray:
    """Save the session's samples and return the new reference set."""
    new_samples = session.embeddings()
    if add_to_existing:
        # Guard against shift-clicking someone else and quietly blurring them forever.
        if not matches_existing(new_samples, references, args.threshold):
            ui.flash("That face doesn't match your enrollment. Plain click to replace it instead.")
            return references
        updated = np.concatenate([references, new_samples])
    else:
        updated = new_samples
    save_enrollment(updated, args.enrollment)
    ui.flash(f"Enrolled! {len(updated)} samples saved.")
    return updated


def run_on_webcam(args, detector, recognizer, references) -> int:
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print(f"Could not open camera {args.camera}. Check camera permissions.", file=sys.stderr)
        return 1

    mirror = not args.no_mirror
    threshold = args.threshold
    failed_reads = 0
    session: LiveEnrollmentSession | None = None
    session_adds = False
    ui = WebcamUI()
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, ui.on_mouse)
    if len(references) == 0:
        ui.flash("Nobody enrolled yet. Click your face to enroll.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                failed_reads += 1
                if failed_reads > MAX_CONSECUTIVE_FAILED_READS:
                    print("Camera returned no frames.", file=sys.stderr)
                    return 1
                cv2.waitKey(50)
                continue
            failed_reads = 0

            faces = detector.detect(frame)

            if ui.pending_click and session is None:
                click, ui.pending_click = ui.pending_click, None
                if click.add_to_existing and len(references) == 0:
                    click.add_to_existing = False  # nothing to add to yet
                session = start_session_from_click(click, faces, frame.shape[1], mirror, ui)
                session_adds = click.add_to_existing
            ui.pending_click = None  # ignore clicks made while a session is running

            if session is not None:
                session.update(frame, faces, recognizer)
                if session.done:
                    references = finish_session(session, session_adds, references, args, ui)
                    session = None
                elif session.failure:
                    ui.flash(session.failure)
                    session = None

            results = recognize_faces(frame, faces, recognizer, references, threshold)
            display = annotate(frame, results, mirror)

            if session is not None:
                box = mirror_box(session.box, frame.shape[1]) if mirror else session.box
                label = f"enrolling {session.sample_count}/{session.samples_needed}"
                draw_labeled_box(display, box, label, ENROLLING_COLOR)

            status = f"threshold {threshold:.3f}  enrolled samples: {len(references)}"
            draw_status(display, ui.current_message() or status)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("+"), ord("=")):
                threshold = min(threshold + THRESHOLD_STEP, 1.0)
            elif key in (ord("-"), ord("_")):
                threshold = max(threshold - THRESHOLD_STEP, 0.0)
            elif key == ord("f"):
                delete_enrollment(args.enrollment)
                references = NO_REFERENCES
                session = None
                ui.flash("Enrollment deleted. Click your face to enroll again.")
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    args = parse_args()
    try:
        detector = FaceDetector()
        recognizer = FaceRecognizer()
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    try:
        references = load_enrollment(args.enrollment)
        print(f"Loaded {len(references)} enrolled sample(s); threshold {args.threshold:.3f}")
    except FileNotFoundError:
        references = NO_REFERENCES
        print("No enrollment yet." + ("" if args.image else " Click your face in the window to enroll."))
    except ValueError as exc:
        print(f"{exc}\nDelete it with `python stage2_enroll.py --forget` and enroll again.", file=sys.stderr)
        return 1

    if args.image:
        return run_on_image(args, detector, recognizer, references)
    return run_on_webcam(args, detector, recognizer, references)


if __name__ == "__main__":
    sys.exit(main())
