"""Download the YuNet (detection) and SFace (recognition) ONNX models from OpenCV Zoo.

Run once:  python download_models.py
Files land in ./models/. Existing files are skipped.
"""

import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"

# OpenCV Zoo stores these in Git LFS; the /raw/ URL redirects to the real file.
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}

# A Git LFS pointer file is ~130 bytes; real models are hundreds of KB or more.
MIN_VALID_BYTES = 100_000


def download(name: str, url: str) -> None:
    target = MODELS_DIR / name
    if target.exists() and target.stat().st_size >= MIN_VALID_BYTES:
        print(f"✓ {name} already present")
        return

    print(f"↓ {name} ...", end=" ", flush=True)
    tmp = target.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)

    size = tmp.stat().st_size
    if size < MIN_VALID_BYTES:
        tmp.unlink()
        raise RuntimeError(
            f"{name} downloaded as only {size} bytes — probably a Git LFS pointer, "
            f"not the model. Download it manually from:\n  {url}"
        )
    tmp.rename(target)
    print(f"done ({size / 1024:.0f} KB)")


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    try:
        for name, url in MODELS.items():
            download(name, url)
    except (OSError, RuntimeError) as exc:
        print(f"\nDownload failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
