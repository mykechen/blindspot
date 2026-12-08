# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

A static site with a hand-built HTML/CSS/JS frontend and no backend. The browser
captures the webcam itself (getUserMedia) and runs face processing on the device:
YuNet detection and SFace recognition with onnxruntime-web in a Web Worker (WebGPU, with
a CPU fallback), ported from
the Python `facecore/` package. Hosted on Vercel; no frame, photo or embedding is ever
uploaded. (An earlier Streamlit version capped the live stream at 640×360 and limited
the design; it has been removed.)

## Users

Portfolio viewers: recruiters and developers who open the hosted link, watch the author
demo it, or clone the repo and run it locally. They want to understand quickly what it does, see it work on
their own face, and judge the engineering behind it.

## Product Purpose

A live webcam app that recognizes one enrolled person and pixelates only that person's
face while everyone else stays visible. Success: a first-time viewer gets enrolled and
sees their own face disappear in under a minute, and comes away understanding the
pipeline (detect → recognize → track → pixelate).

## Positioning

Selective, identity-aware anonymization: not "blur all faces" but "blur exactly me",
running entirely on the viewer's machine with no cloud calls.

## Operating Context

- Opened in a desktop browser from the hosted link (or localhost); the first visit
  downloads ~45 MB of models and runtime (~22 MB without WebGPU).
- First run: the viewer grants camera access, enrolls by sitting alone in frame and
  turning their head slightly for ~2 seconds (10 samples), then experiments.
- Usually one person in front of a laptop camera; the demo is more convincing with a
  second face in frame (another person or a photo on a phone).

## Capabilities and Constraints

- Live enrollment only for now (photo/video upload exists in code but is hidden in the UI).
- Enrollment requires exactly one face in frame; "add another angle" only accepts the
  already-enrolled person; "forget me" deletes stored data.
- Settings: pixelate or blur, pixel blocks across face (6–30; above 14 a recognizer could
  still identify the pixelated face in tests), match threshold (default 0.363), padding,
  show boxes and scores.
- Only face embeddings (128 numbers per sample) are stored, in the browser's
  localStorage. No photos or video are saved or uploaded; after the site's own files
  load, the hosted site sends only anonymous, cookieless page-view counts (Vercel Web
  Analytics), never camera or face data. Run locally, it makes no network requests.
- Measured in Chrome on an Apple-silicon laptop: detection ~8 ms per frame on WebGPU
  (~20 ms on the CPU), recognition ~7 ms per face (~28 ms on the CPU); the CPU path
  already holds ~30 fps with two faces in frame.

## Brand Commitments

- Name: **Blindspot** (proposed by the assistant at the user's request; user may veto).
- No other visual or verbal constraints were set by the user.

## Evidence on Hand

- Working pipeline with measured results: shimmer reduced from 89% to 0% of pixels per
  frame, pixelated face unrecognizable to SFace at ≤14 blocks, tracker holds identity
  through 10 s side profiles.
- No testimonials, users, press, or metrics beyond these engineering measurements exist;
  do not fabricate any.

## Product Principles

1. Show, don't tell: the viewer's own face disappearing is the pitch.
2. Privacy is literal: no camera or face data leaves the machine, and the UI says so plainly.
3. Make the AI legible: expose scores and states so viewers can see how it decides.
4. Fail honestly: refusals (two faces, stranger) explain why and what to do.
