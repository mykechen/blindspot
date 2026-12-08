"""Blindspot web server.

Run:  python server.py        then open http://localhost:8000
      python server.py --port 8001 --enrollment /tmp/demo_face.npz   (a separate profile)

How the live view works (and why not WebRTC): the browser captures the webcam itself at
1280×720, sends each frame as a JPEG over a WebSocket on localhost, and gets back the
anonymized frame plus JSON describing what was found. Unlike WebRTC, nothing downscales
the stream to save bandwidth, so the resolution you capture is the resolution you see.
The client waits for each reply before sending the next frame, so frames never queue up
and latency stays at one round trip.

Privacy: the server listens on 127.0.0.1 only, refuses WebSocket connections from other
web pages (Origin check), and never writes frames to disk.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from facecore.blur import BLUR_METHODS
from facecore.effects import EFFECT_METHODS
from facecore.enrollment import DEFAULT_ENROLLMENT_PATH, load_enrollment
from facecore.live import NO_REFERENCES, LiveBlurProcessor, LiveStatus
from facecore.pipeline import PipelineSettings

HOST, DEFAULT_PORT = "127.0.0.1", 8000
WEB_DIR = Path(__file__).parent / "web"
MAX_FRAME_BYTES = 4 * 1024 * 1024
MAX_FRAME_PIXELS = 1920 * 1080
JPEG_QUALITY = 88

log = logging.getLogger("blindspot")
app = FastAPI(title="Blindspot", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
# Face processing is CPU-bound OpenCV; run it off the event loop.
executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="frames")
# Set from the command line in main(); module defaults keep `uvicorn server:app` working.
config = {"port": DEFAULT_PORT, "enrollment": DEFAULT_ENROLLMENT_PATH}


def allowed_origins() -> set[str]:
    port = config["port"]
    return {f"http://localhost:{port}", f"http://127.0.0.1:{port}"}


@app.middleware("http")
async def revalidate_assets(request, call_next):
    # Local files are cheap to recheck; without this, browsers keep serving a stale
    # app.js/app.css for a while after the code is updated.
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


def load_references() -> np.ndarray:
    try:
        return load_enrollment(config["enrollment"])
    except FileNotFoundError:
        return NO_REFERENCES
    except ValueError as exc:
        log.warning("Ignoring unreadable enrollment file: %s", exc)
        return NO_REFERENCES


def status_payload(status: LiveStatus) -> dict:
    return {
        "enrolledSamples": status.enrolled_samples,
        "enrolling": status.enrolling,
        "progress": round(status.progress, 2),
        "message": status.message,
        "messageIsError": status.message_is_error,
        "revision": status.revision,
    }


def settings_from_message(message: dict) -> PipelineSettings:
    """Build pipeline settings from a client message, clamping every value to its range."""
    method = message.get("method", "pixelate")
    if method not in BLUR_METHODS + EFFECT_METHODS:
        raise ValueError(f"unknown method {method!r}")

    def number(key: str, default: float, low: float, high: float) -> float:
        value = float(message.get(key, default))
        return min(max(value, low), high)

    return PipelineSettings(
        blur_method=method,
        pixel_blocks=int(number("pixelBlocks", 14, 6, 30)),
        match_threshold=number("threshold", 0.363, 0.1, 0.9),
        padding=number("padding", 0.05, 0.0, 0.3),
        draw_boxes=False,  # the browser draws its own overlays from the metadata
    )


def process_frame(processor: LiveBlurProcessor, jpeg: bytes) -> tuple[bytes, dict]:
    """Decode → anonymize → encode. Raises ValueError for frames we refuse."""
    if len(jpeg) > MAX_FRAME_BYTES:
        raise ValueError("frame too large")
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("frame is not a decodable JPEG")
    if frame.shape[0] * frame.shape[1] > MAX_FRAME_PIXELS:
        raise ValueError("frame resolution above 1920×1080")

    started = time.perf_counter()
    image, info = processor.process_with_info(frame)
    processing_ms = (time.perf_counter() - started) * 1000
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("could not encode the processed frame")
    info["frameSize"] = [frame.shape[1], frame.shape[0]]
    info["processingMs"] = round(processing_ms, 1)
    return encoded.tobytes(), info


def handle_control(processor: LiveBlurProcessor, message: dict) -> None:
    kind = message.get("type")
    if kind == "settings":
        processor.update_settings(settings_from_message(message))
    elif kind == "enroll":
        processor.start_enrollment(add_to_existing=bool(message.get("add", False)))
    elif kind == "forget":
        processor.forget()
    else:
        raise ValueError(f"unknown message type {kind!r}")


@app.websocket("/ws")
async def live_socket(socket: WebSocket) -> None:
    # Any web page you visit could try to open ws://localhost:8000; only our own page may.
    if socket.headers.get("origin") not in allowed_origins():
        await socket.close(code=1008)
        return
    await socket.accept()

    loop = asyncio.get_running_loop()
    processor = await loop.run_in_executor(
        executor,
        lambda: LiveBlurProcessor(
            load_references(), PipelineSettings(draw_boxes=False),
            enrollment_path=config["enrollment"], draw_enrollment_box=False,
        ),
    )
    await socket.send_json({"type": "status", **status_payload(processor.status())})

    try:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                try:
                    jpeg, info = await loop.run_in_executor(executor, process_frame, processor, message["bytes"])
                except ValueError as exc:
                    await socket.send_json({"type": "error", "message": str(exc)})
                    continue
                # Metadata first, then the image, so the client can pair them.
                await socket.send_json({"type": "frame", **info, "status": status_payload(processor.status())})
                await socket.send_bytes(jpeg)
            elif message.get("text") is not None:
                try:
                    handle_control(processor, json.loads(message["text"]))
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    await socket.send_json({"type": "error", "message": f"bad control message: {exc}"})
                    continue
                await socket.send_json({"type": "status", **status_payload(processor.status())})
    except WebSocketDisconnect:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Blindspot: hides your face on camera, only yours.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port on 127.0.0.1 (default 8000)")
    parser.add_argument("--enrollment", type=Path, default=DEFAULT_ENROLLMENT_PATH,
                        help="where your face embeddings are stored (default data/my_face.npz)")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    config.update(port=args.port, enrollment=args.enrollment.expanduser().resolve())

    logging.basicConfig(level=logging.INFO)
    print(f"Blindspot running at http://localhost:{args.port}  (Ctrl-C to stop)")
    uvicorn.run(app, host=HOST, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
