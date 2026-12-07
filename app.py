"""Stage 4: the web app. Run with:  streamlit run app.py

Tabs:
  Live    – webcam in the browser; your face pixelated, everyone else boxed.
            "Enroll me" replaces click-to-enroll (you can't click a WebRTC stream).
  Photo   – upload a photo, download the blurred version.
  Video   – upload a video, download a blurred H.264 .mp4 (audio is not kept).
  Enroll from photos – the Stage 2 photo-upload enrollment, as a fallback.

Privacy: everything runs on this machine. The WebRTC connection is configured with no
STUN/TURN servers, so video never leaves localhost; Streamlit's usage stats are off
(.streamlit/config.toml). Only face embeddings are stored (data/my_face.npz), never photos.
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import av
import numpy as np
import streamlit as st
from aiortc.codecs import h264 as aiortc_h264
from aiortc.codecs import vpx as aiortc_vpx
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from facecore.blur import BLUR_METHODS
from facecore.detector import FaceDetector
from facecore.enrollment import delete_enrollment, enroll, load_enrollment, save_enrollment
from facecore.live import NO_REFERENCES, LiveBlurProcessor
from facecore.media import decode_image, encode_png, process_video
from facecore.pipeline import MAX_PRIVATE_PIXEL_BLOCKS, FaceBlurPipeline, PipelineSettings
from facecore.recognizer import DEFAULT_MATCH_THRESHOLD, FaceRecognizer

st.set_page_config(page_title="Face Blur", page_icon="🙈", layout="wide")

# Empty list = use no STUN/TURN servers. streamlit-webrtc otherwise contacts public ones
# (e.g. Google STUN), which isn't needed when browser and server are the same machine.
LOCAL_ONLY_RTC = {"iceServers": []}
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]


def raise_webrtc_bitrate() -> None:
    """Let the processed video come back to the browser in high quality.

    aiortc (the WebRTC library under streamlit-webrtc) encodes outgoing video at
    0.5 Mbps by default, capped at 1.5 Mbps. Sensible for internet calls, but 720p at
    that rate is visibly smeared and blocky. Our stream never leaves this machine, so
    bandwidth is free. aiortc reads these module constants every time it creates an
    encoder or adjusts its bitrate, so changing them here takes effect for new streams.
    """
    for codec, (default, minimum, maximum) in {
        aiortc_vpx: (6_000_000, 2_000_000, 12_000_000),
        aiortc_h264: (6_000_000, 2_000_000, 12_000_000),
    }.items():
        codec.DEFAULT_BITRATE, codec.MIN_BITRATE, codec.MAX_BITRATE = default, minimum, maximum


raise_webrtc_bitrate()
VIDEO_TYPES = ["mp4", "mov", "m4v", "avi", "mkv"]


# ---- shared resources ------------------------------------------------------------------


class FileModels:
    """Models for the photo/video tabs. A lock serializes use: OpenCV DNN isn't thread-safe."""

    def __init__(self) -> None:
        self.detector = FaceDetector(score_threshold=0.6)
        self.recognizer = FaceRecognizer()
        self.lock = threading.Lock()


@st.cache_resource
def file_models() -> FileModels:
    return FileModels()


def current_references() -> np.ndarray:
    try:
        return load_enrollment()
    except FileNotFoundError:
        return NO_REFERENCES
    except ValueError as exc:
        st.sidebar.error(f"Enrollment file is damaged ({exc}). Use 'Forget me' and enroll again.")
        return NO_REFERENCES


class WebcamProcessor(VideoProcessorBase):
    """Adapter between WebRTC frames (av.VideoFrame) and LiveBlurProcessor (numpy)."""

    def __init__(self, references: np.ndarray, settings: PipelineSettings) -> None:
        self.live = LiveBlurProcessor(references, settings)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        return av.VideoFrame.from_ndarray(self.live.process(image), format="bgr24")


# ---- sidebar: settings + enrollment status -----------------------------------------------


def sidebar_settings() -> PipelineSettings:
    st.sidebar.header("Settings")
    method = st.sidebar.radio(
        "Anonymize with", BLUR_METHODS, horizontal=True, index=BLUR_METHODS.index("pixelate"),
        format_func=lambda m: {"pixelate": "Pixelate", "gaussian": "Blur"}[m],
    )
    pixel_blocks = 14
    if method == "pixelate":
        pixel_blocks = st.sidebar.slider(
            "Pixel blocks across face", 6, 30, 14, step=2,
            help="More blocks = smaller pixels = more detail kept.",
        )
        if pixel_blocks > MAX_PRIVATE_PIXEL_BLOCKS:
            st.sidebar.warning(
                f"Above {MAX_PRIVATE_PIXEL_BLOCKS} blocks, a face recognizer could still identify you "
                "through the pixelation in our tests."
            )
    padding = st.sidebar.slider("Padding around face", 0.0, 0.3, 0.05, step=0.01)
    threshold = st.sidebar.slider(
        "Match threshold", 0.20, 0.70, DEFAULT_MATCH_THRESHOLD, step=0.01,
        help="How similar a face must be to your enrollment to count as you. "
             "Lower = blurs you more reliably but may catch lookalikes.",
    )
    draw_boxes = st.sidebar.checkbox("Show boxes and scores", value=True)
    return PipelineSettings(
        match_threshold=threshold, blur_method=method, padding=padding,
        pixel_blocks=pixel_blocks, draw_boxes=draw_boxes,
    )


def sidebar_enrollment(references: np.ndarray, live: LiveBlurProcessor | None) -> None:
    st.sidebar.header("Your face")
    if len(references):
        st.sidebar.success(f"Enrolled ({len(references)} samples)")
    else:
        st.sidebar.info("Not enrolled yet. Use **Enroll me** in the Live tab.")
    if st.sidebar.button("Forget me", disabled=not len(references), help="Delete your stored face data"):
        if live:
            live.forget()
        else:
            delete_enrollment()
        st.rerun()


# ---- tabs -----------------------------------------------------------------------------


def live_tab(references: np.ndarray, settings: PipelineSettings):
    st.caption(
        "Press **START** and allow camera access. Video is processed on this computer only. "
        "To enroll, be alone in frame, press **Enroll me**, then slowly turn your head a little."
    )
    ctx = webrtc_streamer(
        key="live",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=LOCAL_ONLY_RTC,
        media_stream_constraints={"video": {"width": 1280, "height": 720}, "audio": False},
        video_processor_factory=lambda: WebcamProcessor(references, settings),
        async_processing=True,
    )
    live = ctx.video_processor.live if ctx.video_processor else None
    if live:
        live.update_settings(settings)

    col_enroll, col_add = st.columns(2)
    if col_enroll.button("Enroll me", type="primary", disabled=live is None, width="stretch"):
        live.start_enrollment(add_to_existing=False)
    if col_add.button(
        "Add another angle", disabled=live is None or not len(references), width="stretch",
        help="Add samples (e.g. glasses on, different light) to your existing enrollment",
    ):
        live.start_enrollment(add_to_existing=True)

    live_status(ctx)
    return live


@st.fragment(run_every=0.5)
def live_status(ctx) -> None:
    """Polls the video thread for enrollment progress without rerunning the whole page."""
    live = ctx.video_processor.live if ctx.video_processor else None
    if live is None:
        st.caption("Camera is off.")
        return
    status = live.status()
    if status.enrolling:
        st.progress(status.progress, text="Enrolling... turn your head slightly")
    elif status.message:
        (st.error if status.message_is_error else st.success)(status.message)
    details = []
    if status.frame_size:
        details.append(f"camera {status.frame_size[0]}×{status.frame_size[1]}")
    if not status.enrolling and status.enrolled_samples:
        details.append(f"tracking state: {status.track_state}")
    if details:
        st.caption(" · ".join(details))

    # Enrollment changed on disk: rerun the full app so the sidebar status updates.
    if st.session_state.get("live_revision", 0) != status.revision:
        st.session_state["live_revision"] = status.revision
        st.rerun(scope="app")


def photo_tab(references: np.ndarray, settings: PipelineSettings) -> None:
    upload = st.file_uploader("Photo", type=IMAGE_TYPES, key="photo")
    if not upload:
        return
    try:
        image = decode_image(upload.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return

    models = file_models()
    with models.lock:
        pipeline = FaceBlurPipeline(models.detector, models.recognizer, references, settings)
        result = pipeline.process(image)

    if not len(references):
        st.warning("Nobody is enrolled, so no face will be blurred.")
    elif result.blurred_box is None:
        st.info(f"Found {len(result.candidates)} face(s), none of them matched you.")
    before, after = st.columns(2)
    before.image(image, channels="BGR", caption="Original")
    after.image(result.image, channels="BGR", caption="Blurred")
    st.download_button(
        "Download blurred photo", encode_png(result.image),
        file_name=f"{Path(upload.name).stem}_blurred.png", mime="image/png",
    )


def video_tab(references: np.ndarray, settings: PipelineSettings) -> None:
    upload = st.file_uploader("Video", type=VIDEO_TYPES, key="video")
    if not upload:
        st.session_state.pop("video_result", None)
        return
    if not len(references):
        st.warning("Nobody is enrolled, so no face will be blurred.")

    previous = st.session_state.get("video_result")
    if previous and previous["file_id"] != upload.file_id:
        st.session_state.pop("video_result")
        previous = None

    if st.button("Blur this video", type="primary"):
        progress = st.progress(0.0, text="Starting...")

        def on_progress(done: int, total: int) -> None:
            fraction = min(done / total, 1.0) if total else 0.0
            progress.progress(fraction, text=f"Processing frame {done}" + (f" of {total}" if total else ""))

        models = file_models()
        try:
            # Temp files are deleted as soon as the block exits; only the result stays (in memory).
            with tempfile.TemporaryDirectory() as tmp, models.lock:
                source = Path(tmp) / f"input{Path(upload.name).suffix.lower()}"
                source.write_bytes(upload.getvalue())
                output = Path(tmp) / "blurred.mp4"
                pipeline = FaceBlurPipeline(models.detector, models.recognizer, references, settings)
                stats = process_video(source, output, pipeline, on_progress)
                result_bytes = output.read_bytes()
        except (ValueError, RuntimeError, av.error.FFmpegError) as exc:
            progress.empty()
            st.error(f"Couldn't process that video: {exc}")
            return
        progress.empty()
        previous = {"file_id": upload.file_id, "bytes": result_bytes, "stats": stats, "name": upload.name}
        st.session_state["video_result"] = previous

    if previous:
        stats = previous["stats"]
        st.success(
            f"Done: {stats.frames} frames, your face blurred in {stats.blurred_frames}. "
            "Audio isn't included."
        )
        st.video(previous["bytes"])
        st.download_button(
            "Download blurred video", previous["bytes"],
            file_name=f"{Path(previous['name']).stem}_blurred.mp4", mime="video/mp4",
        )


def enroll_photos_tab(live: LiveBlurProcessor | None) -> None:
    st.caption(
        "Alternative to live enrollment: 3–5 clear photos of just you, including slight angles. "
        "Only embeddings are saved; the photos are not stored."
    )
    uploads = st.file_uploader("Reference photos", type=IMAGE_TYPES, accept_multiple_files=True, key="enroll")
    if not uploads or not st.button("Enroll from these photos", type="primary"):
        return

    images, unreadable = [], []
    for upload in uploads:
        try:
            images.append((upload.name, decode_image(upload.getvalue())))
        except ValueError:
            unreadable.append(upload.name)
    for name in unreadable:
        st.warning(f"{name}: not a readable image")

    models = file_models()
    try:
        with models.lock:
            report = enroll(images, models.detector, models.recognizer)
        save_enrollment(report.embeddings)
    except (ValueError, OSError) as exc:
        st.error(f"Enrollment failed: {exc}")
        return

    for name, reason in report.skipped:
        st.warning(f"{name}: {reason}")
    for warning in report.warnings:
        st.warning(warning)
    if live:
        live.set_references(report.embeddings)
    st.success(f"Enrolled from {len(report.used)} photo(s).")


# ---- page ------------------------------------------------------------------------------

st.title("🙈 Face Blur")
st.write("Pixelates **only your face**. Everyone else stays visible, so you can share video without showing yourself.")

settings = sidebar_settings()
references = current_references()

live_tab_ui, photo_tab_ui, video_tab_ui, enroll_tab_ui = st.tabs(["Live", "Photo", "Video", "Enroll from photos"])
with live_tab_ui:
    live = live_tab(references, settings)
with photo_tab_ui:
    photo_tab(references, settings)
with video_tab_ui:
    video_tab(references, settings)
with enroll_tab_ui:
    enroll_photos_tab(live)

# Re-read: the tabs above may have just changed the enrollment.
sidebar_enrollment(current_references(), live)
