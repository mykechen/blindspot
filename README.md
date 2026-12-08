# Blindspot

**Hides your face on camera. Only yours. Everyone else stays visible.**

Blindspot is a webcam app that recognizes *you* and anonymizes only your face in real time: as ASCII art, pixels, halftone dots, a heat-camera look and more. Friends in the shot stay untouched. It runs entirely in your browser: the face models run on your device, and no video, photo or face data is ever uploaded.

<!-- Add a demo GIF here: docs/demo.gif -->

## Features

- **Hides only you.** A face detector finds every face; a face recognizer decides which one is you; only that one is anonymized.
- **Enroll in about 5 seconds.** Sit alone in frame, press enroll, turn your head slightly. No photo uploads.
- **8 effects.** ascii · pixel · blur · dither · halftone · thermal · glitch · eye bar. Pick from a gallery or press keys 1–8.
- **Steady, not jittery.** The anonymized area follows your face smoothly, holds its position through brief detection misses, and the effects don't flicker.
- **X-ray mode.** See what the recognizer decides: a live score meter for every face against the match line, and a 10-second timeline of your score that shows it dip when you turn away and the tracker hold the effect in place.
- **Runs in the browser, on the GPU when it can.** Both face models run on your device with [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) in a Web Worker: on the GPU via WebGPU where the browser supports it, otherwise on the CPU. It's a static site: no server, no upload, no account.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[Detect faces<br/>YuNet · Web Worker]
    B --> C[Fingerprint faces<br/>SFace · 128 numbers]
    C --> D{Close enough to<br/>your enrollment?}
    D -- yes --> E[Track & smooth<br/>your face box]
    D -- no --> F[Leave it alone]
    E --> G[Apply effect<br/>ascii, pixel, dither…]
    G --> H[Draw the mirrored frame,<br/>labels and x-ray]
```

Everything in this diagram happens inside the browser tab.

1. **Detect.** [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) finds faces and five landmarks (eyes, nose tip, mouth corners).
2. **Recognize.** [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) straightens each face and turns it into a 128-number *embedding*. Two photos of the same person point in nearly the same direction, so the cosine similarity between your live face and your enrolled samples says whether it's you (default threshold 0.363). Recognition costs more than detection, so a face that hasn't moved far keeps its last embedding for a few frames; new faces are always recognized at once.
3. **Track.** Detection alone flickers and jitters. A small tracker smooths the box (faster when you move, steadier when you're still), keeps the effect in place for up to 25 frames if detection briefly drops, and follows you by position between recognitions.
4. **Anonymize.** Effects are drawn on a grid anchored to the frame (not to your face), so cells don't "boil" when the box shifts by a pixel. ASCII, dither and halftone remember each cell across frames, with smoothing and hysteresis, so characters and dots don't flicker on webcam noise.

## Privacy, measured

Every effect is tuned so you can still see *a* face, but a face recognizer can't tell it's *you*. Each effect was tested against SFace with the attacker holding a **different photo** of the same person and knowing exactly where the face is. The match line is 0.363; lower is more private.

| Effect | Cells across the face | Worst similarity |
|---|---|---|
| ascii | 14 | 0.33 |
| pixel | 14 | 0.34 |
| dither | 30 | 0.28 |
| halftone | 24 | 0.24 |
| thermal | 16 | 0.26 |
| eye bar | n/a | 0.53 ⚠ |

Going finer breaks privacy quickly: pixel at 20 cells scores 0.54, thermal at 22 scores 0.50. The **eye bar** is the classic TV look and is for style only: a recognizer still matched a face through it.

Other privacy details:

- Frames never leave the browser tab: they're analyzed in memory and never stored or uploaded. After loading its own files, the hosted site sends only anonymous, cookieless page-view counts to Vercel Web Analytics; no camera frames, photos or face data are ever included. Run it locally and it makes no network requests at all.
- Your enrollment is stored as embeddings (128 numbers per sample) in this browser's `localStorage`, never as photos. **forget me** deletes it. Another browser or device starts with no enrollment.
- The hosting headers allow the camera for this site only and send no referrer.

## Run it

Locally, with Python 3 (standard library only, nothing to install):

```bash
git clone https://github.com/mykechen/blindspot.git
cd blindspot
python3 server.py
```

Then open **http://localhost:8000** in Chrome, Edge or Safari, press **turn on camera**, and follow the enrollment guide. The first visit downloads the face models and runtime (~45 MB with WebGPU, ~22 MB on the CPU path); after that they're cached. The status line shows `gpu` or `cpu`; add `?backend=cpu` to the URL to force the CPU. Cameras need a secure page, which `localhost` counts as.

The camera picker under the video switches cameras. Enrollment, the chosen effect and settings are remembered per browser.

### Deploy to Vercel

`web/` is a static site and `vercel.json` already sets the output directory and headers. Either import the GitHub repo at [vercel.com/new](https://vercel.com/new) (framework preset: Other, no build command), or:

```bash
npx vercel deploy --prod
```

Any static host works if it serves `.wasm` as `application/wasm` over HTTPS.

## Project layout

```
web/                   the app: a static site (plain HTML, CSS, JS)
  js/vision-worker.js  YuNet + SFace with onnxruntime-web (WebGPU or CPU), in a Web Worker
  js/engine.js         per frame: detect → recognize → track → anonymize; enrollment
  js/tracker.js        smoothing + coasting so the effect stays on your face
  js/effects.js        all 8 effects on a frame-anchored grid
  models/              the two ONNX models (see models/README.md)
  vendor/ort/          onnxruntime-web, WebGPU and CPU builds (MIT)
server.py              tiny local static server for web/
vercel.json            static hosting config and security headers
facecore/              the original Python pipeline, which the web app was ported from
  detector.py          YuNet face detection
  recognizer.py        SFace embeddings and similarity
  enrollment.py        live enrollment, saving and loading
  tracker.py           smoothing + coasting so the effect stays on your face
  pipeline.py          detect → recognize → track → anonymize
  blur.py              blur and pixelate on a frame-anchored grid
  ascii_art.py         flicker-free ASCII renderer
  effects.py           dither, halftone, thermal, glitch, eye bar
scripts/
  build_web_models.py  rebuilds web/models/: SFace for the CPU (int8 weights, 10 MB) and
                       for WebGPU (ops rewritten, float16 weights, 19 MB), output-checked
  record_demo.py       records docs/demo.gif from a video clip (no webcam needed)
stage1–3_*.py          the step-by-step build, runnable as OpenCV desktop demos
```

The `stage*.py` scripts are the project built up in stages: detection only, then recognition, then blur. Each runs on its own in an OpenCV window (`pip install -r requirements.txt`, `python download_models.py`). The privacy numbers above were measured with the Python pipeline; the browser port matches its detections exactly and its embeddings to cosine ≥ 0.99.

## Recording the demo GIF

`scripts/record_demo.py` turns any video clip into the demo GIF. It enrolls the person from the clip into the headless browser's own throwaway storage, plays the clip into headless Chromium as a fake webcam, and walks through the effects and x-ray. The face never appears un-hidden in the GIF. Start the clip with the person alone; a second person joining later shows off "only you".

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
python scripts/record_demo.py my_clip.mov
```

## Limitations

- **One person.** Only one face can be enrolled at a time.
- **Recognition has limits.** Strong side profiles, heavy occlusion (hand, mask) or very different lighting from enrollment can drop your match score below the threshold. The tracker covers short gaps, not long ones. Use **add angle** to enroll more views.
- **Speed depends on the device.** On an M-series Mac in Chrome, detection takes ~8 ms on the GPU (~20 ms on the CPU) and recognition ~7 ms per face (~28 ms on the CPU). Older phones are much slower, and browsers without WebGPU use the CPU path.
- **Small faces get less protection.** Cells have a 2 px minimum, so a face far from the camera gets more cells across it than the table above.
- **Privacy numbers come from a small test set**, against one recognizer (SFace). A stronger or differently trained model may do better. Treat Blindspot as a fun privacy tool, not a guarantee.
- **The 5 landmarks are coarse.** Effects can follow head tilt but not expressions like an open mouth or a wink.

## Credits

Face detection and recognition models are [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) from the OpenCV Model Zoo, run in the browser with [onnxruntime-web](https://github.com/microsoft/onnxruntime) (MIT). YuNet is MIT-licensed and SFace Apache 2.0; see `web/models/README.md`.
