"""Record the README demo GIF from a video clip, with no webcam involved.

    pip install -r requirements-dev.txt && python -m playwright install chromium
    python scripts/record_demo.py my_clip.mov                  # writes docs/demo.gif
    python scripts/record_demo.py my_clip.mov --enroll-from me_alone.mov

How it works:
1. The person to hide is enrolled straight from the clip (frames where exactly one face
   is visible; or from --enroll-from). The enrollment goes into the headless browser's
   own localStorage only, so the GIF never shows the face un-hidden.
2. The static server (server.py) starts on its own port.
3. Headless Chromium plays the clip as its "webcam" (Chrome's fake-capture flags), and a
   script walks the UI: intro, effect gallery, x-ray, while screenshots are taken.
4. ffmpeg turns the screenshots into a GIF with a shared palette.

Requires ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from facecore.detector import FaceDetector  # noqa: E402
from facecore.recognizer import FaceRecognizer  # noqa: E402

VIEWPORT = {"width": 1280, "height": 800}
ENROLL_SAMPLES = 10

# (seconds to hold, action before holding). Actions run in the page.
TIMELINE: list[tuple[float, str]] = [
    (2.4, "intro"),
    (0.0, "start"),
    (3.0, "effect:ascii"),
    (1.6, "effect:pixelate"),
    (1.6, "effect:dither"),
    (1.6, "effect:halftone"),
    (1.6, "effect:thermal"),
    (1.6, "effect:glitch"),
    (3.4, "xray"),
]


def die(message: str) -> None:
    sys.exit(f"record_demo: {message}")


# ---------------------------------------------------------------- 1. enrollment

def read_frames(path: Path, every: int = 3, limit: int = 600) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        die(f"can't open video {path}")
    frames, index = [], 0
    while len(frames) < limit:
        ok, frame = capture.read()
        if not ok:
            break
        if index % every == 0:
            frames.append(frame)
        index += 1
    capture.release()
    if not frames:
        die(f"no frames could be read from {path}")
    return frames


def enroll_from_clip(path: Path) -> list[list[float]]:
    """Embed the face from frames that show exactly one person. The web app analyzes
    frames unmirrored (it only mirrors the picture it shows), so enrollment does too."""
    detector, recognizer = FaceDetector(score_threshold=0.6), FaceRecognizer()
    candidates = []
    for frame in read_frames(path):
        faces = detector.detect(frame)
        if len(faces) == 1 and faces[0].score >= 0.85:
            candidates.append((frame, faces[0]))
    if len(candidates) < 3:
        die(f"{path.name}: found only {len(candidates)} frames with exactly one clear face; "
            "start the clip with the person alone, or pass --enroll-from")
    picks = np.linspace(0, len(candidates) - 1, min(ENROLL_SAMPLES, len(candidates))).astype(int)
    embeddings = np.stack([recognizer.embed(*candidates[i]) for i in picks])
    print(f"enrolled {len(embeddings)} samples from {path.name}")
    return [[round(float(v), 6) for v in e] for e in embeddings]


# ---------------------------------------------------------------- 2. server

def start_server(port: int) -> subprocess.Popen:
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "server.py"), "--port", str(port)],
        cwd=ROOT,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if server.poll() is not None:
            die(f"the server exited early (code {server.returncode}); is port {port} free?")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
            return server
        except OSError:
            time.sleep(0.3)
    server.terminate()
    die("the server didn't start within 30 s")


# ---------------------------------------------------------------- 3. browser

def to_mjpeg(clip: Path, out: Path) -> None:
    """Chrome's fake camera reads .mjpeg (or .y4m) files; it loops them."""
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(clip),
         "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30",
         "-q:v", "3", "-an", str(out)],
        check=True,
    )


def run_action(page, action: str) -> None:
    if action == "intro":
        return
    if action == "start":
        page.click("#start")
        # #frame-wait starts out hidden inside the hidden app, so wait for a real frame
        # (the first run downloads ~22 MB of models).
        page.wait_for_function(
            "!document.getElementById('app').hidden && document.getElementById('frame-wait').hidden",
            timeout=90_000,
        )
        page.wait_for_timeout(1200)  # let the tracker settle on the face
    elif action.startswith("effect:"):
        page.click(f'[data-method="{action.split(":", 1)[1]}"]')
    elif action == "xray":
        page.click("#xray-toggle")
        page.click('[data-method="ascii"]')


def record(port: int, mjpeg: Path, enrollment: list[list[float]], frames_dir: Path,
           fps: float) -> list[tuple[Path, float]]:
    from playwright.sync_api import sync_playwright  # optional dev dependency

    shots: list[tuple[Path, float]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=[
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-video-capture={mjpeg}",
        ])
        page = browser.new_page(viewport=VIEWPORT)
        # Chrome names its fake camera after the temp file; show a plain name instead.
        page.add_init_script("""
            const enumerate = navigator.mediaDevices.enumerateDevices.bind(navigator.mediaDevices);
            navigator.mediaDevices.enumerateDevices = async () => (await enumerate()).map((d) =>
                d.kind === "videoinput" ? { kind: d.kind, deviceId: d.deviceId, groupId: d.groupId, label: "camera" } : d);
        """)
        # The app reads its enrollment from localStorage; this profile is thrown away after.
        page.add_init_script(f"localStorage.setItem('blindspot.enrollment', {json.dumps(json.dumps(enrollment))});")
        page.goto(f"http://localhost:{port}/")

        def hold(seconds: float) -> None:
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                started = time.monotonic()
                path = frames_dir / f"{len(shots):05d}.png"
                page.screenshot(path=str(path))
                shots.append((path, started))
                time.sleep(max(0.0, 1 / fps - (time.monotonic() - started)))

        for seconds, action in TIMELINE:
            run_action(page, action)
            hold(seconds)
        browser.close()
    return shots


# ---------------------------------------------------------------- 4. gif

def make_gif(shots: list[tuple[Path, float]], out: Path, width: int, work: Path) -> None:
    concat = work / "frames.txt"
    lines = []
    for (path, at), (_, next_at) in zip(shots, shots[1:] + [(None, shots[-1][1] + 0.1)]):
        lines += [f"file '{path}'", f"duration {max(next_at - at, 0.02):.3f}"]
    lines.append(f"file '{shots[-1][0]}'")  # concat demuxer needs the last file twice
    concat.write_text("\n".join(lines) + "\n")
    scale = f"scale={width}:-1:flags=lanczos"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat),
         "-vf", f"{scale},split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
                "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
         "-loop", "0", str(out)],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("clip", type=Path, help="video of the person to hide (any format ffmpeg reads)")
    parser.add_argument("--enroll-from", type=Path, help="clip of that person alone (default: the main clip)")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "demo.gif")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--width", type=int, default=880, help="GIF width in px")
    parser.add_argument("--fps", type=float, default=10)
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        die("ffmpeg is required (brew install ffmpeg)")
    for path in filter(None, [args.clip, args.enroll_from]):
        if not path.is_file():
            die(f"no such file: {path}")

    with tempfile.TemporaryDirectory(prefix="blindspot-demo-") as tmp:
        work = Path(tmp)
        enrollment = enroll_from_clip(args.enroll_from or args.clip)
        to_mjpeg(args.clip, work / "camera.mjpeg")
        frames_dir = work / "frames"
        frames_dir.mkdir()
        server = start_server(args.port)
        try:
            shots = record(args.port, work / "camera.mjpeg", enrollment, frames_dir, args.fps)
        finally:
            server.terminate()
            server.wait(timeout=10)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        make_gif(shots, args.out, args.width, work)
    size_mb = args.out.stat().st_size / 1e6
    print(f"wrote {args.out} ({len(shots)} frames, {size_mb:.1f} MB)")
    if size_mb > 10:
        print("note: GitHub shows GIFs up to 10 MB; try --width 720 or --fps 8")


if __name__ == "__main__":
    main()
