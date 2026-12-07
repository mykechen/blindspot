# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Python 3.10+ backend: FastAPI serving a hand-built static HTML/CSS/JS frontend. The
browser captures the webcam itself (getUserMedia) and exchanges frames with the backend
over a local WebSocket. All face processing is OpenCV (YuNet detection, SFace recognition)
in the existing `facecore/` package. Chosen by the user over Streamlit (which capped the
live stream at 640×360 and limited the design). Runs locally only (localhost).

## Users

Portfolio viewers: recruiters and developers who either watch the author demo it or clone
the repo and run it locally. They want to understand quickly what it does, see it work on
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

- Opened in a desktop browser at localhost while the backend runs in a terminal.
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
- Only face embeddings (128 numbers per sample) are stored, in `data/my_face.npz`. No
  photos or video are saved. No network calls leave localhost.
- Measured: ~15–25 ms processing per 720p frame on an Apple-silicon laptop.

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
2. Privacy is literal: nothing leaves the machine, and the UI says so plainly.
3. Make the AI legible: expose scores and states so viewers can see how it decides.
4. Fail honestly: refusals (two faces, stranger) explain why and what to do.
