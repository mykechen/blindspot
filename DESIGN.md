---
name: Blindspot
colors:
  ground: "#0F0E0C"
  ground-raised: "#171512"
  bone-ink: "#E8E2D0"
  bone-dim: "#A59E8A"
  bone-faint: "#6F6957"
  you-coral: "#FF5A36"
  you-coral-hover: "#FF7556"
  others-mint: "#7FD1C7"
typography:
  body:
    fontFamily: "ui-monospace, SF Mono, Menlo, Consolas, monospace"
    fontSize: 15px
    fontWeight: 400
    lineHeight: 1.5
  small:
    fontFamily: "ui-monospace, SF Mono, Menlo, Consolas, monospace"
    fontSize: 0.82rem
rounded:
  none: 0px
spacing:
  cell-w: 12px
  cell-h: 20px
components:
  button-primary:
    backgroundColor: "{colors.you-coral}"
    textColor: "{colors.ground}"
    rounded: "{rounded.none}"
    padding: "0.9rem 1.6rem"
  button-primary-hover:
    backgroundColor: "{colors.you-coral-hover}"
    textColor: "{colors.ground}"
  option-selected:
    backgroundColor: "{colors.bone-ink}"
    textColor: "{colors.ground}"
  statusline:
    backgroundColor: "{colors.ground-raised}"
    textColor: "{colors.bone-dim}"
---

# Design System: Blindspot

## Overview

The interface is made of the same stuff as the effect: text. The app turns your face into characters, so everything around it is characters too. It is a warm-black terminal page with a pixel-lettered wordmark, bracketed text controls, character meters and a status line. The video is the artifact and takes most of the screen. Everything else is small, monospace and quiet.

## Colors

Two signal colours, each with one meaning. Never use them as decoration.

### Primary
- **you-coral `#FF5A36`**: you, and the single primary action. Used for your face label, the enrollment box, the primary button, slider thumbs, focus rings, selection and errors. If something is coral, it is about you or it is the next thing to press.

### Secondary
- **others-mint `#7FD1C7`**: everyone who is not you, plus "ok" and live states.

### Neutral
- **ground `#0F0E0C`**: the warm black page. **ground-raised `#171512`**: the status line.
- **bone-ink `#E8E2D0`**: text. **bone-dim `#A59E8A`**: secondary text (7:1 on ground). **bone-faint `#6F6957`**: dots, brackets and shadows only, never for reading text.

### Named Rules
- **The coral rule**: coral means you. A second meaning for coral breaks the app's story.

## Typography

One monospace stack (`ui-monospace`, SF Mono, Menlo) everywhere, with tabular numerals. The grid is the medium here, not a costume. Size and colour carry hierarchy; weight is used only on the primary button and canvas labels.

### Hierarchy
- The wordmark is 5×7 pixel lettering set in `█`, with a `░` drop shadow. It is generated in `app.js` (`letterGrid`), not typed in a font. The top bar of the I is coral.
- Body: 15px. Status line and small labels: 0.82–0.85rem in bone-dim.

## Layout

The intro is only the decoding wordmark and the coral `[ turn on camera ]` button, centred in the viewport. Pressing it swaps the button for the boot log (below); errors and a retry button appear under the log. The app is a grid (top bar, stage, gallery, controls, status line) filling `100dvh`. The video frame keeps the camera's aspect ratio via container units and takes all remaining height. The top bar holds the mark, a note naming the current effect (hidden below 1100px) and the enrollment actions plus `[ x-ray ]` at the right. Controls are one row at desktop widths. Below 760px the page scrolls, and the guide and x-ray panel drop below the video instead of floating over it. The background is a faint dot field on a 12×20 character cell.

## Elevation & Depth

The page is flat. The only shadow is on the enrollment guide (`0 10px 30px rgba(0,0,0,.45)`), because it floats over moving video. The frame has a 1px bone outline at 22%, offset 6px.

## Shapes

Every corner is square (radius 0). Frames are outlines; there are no cards.

## Components

### Buttons
- **Primary** (`.cta`): solid coral with dark text and bracketed label (`[ turn on camera ]`). Disabled: raised ground with faint text.
- **Text actions** (`.link`): bracketed bone text that turns coral on hover. Destructive (`forget me`) needs two clicks; armed state is coral fill with "sure? click again" for 3s. Links keep constant inline padding so pressed and armed fills never shift their neighbours.

### Options
- **`.opt`**: grey brackets around a word; when selected it is inverted (bone fill, dark text). Used for the − / + steppers.

### Effect gallery
- A centred strip of square-cornered tiles under the video, one per effect (ascii, pixel, blur, dither, halftone, thermal, glitch, eye bar). Each tile has a 5×3 character-drawn icon, a faint number key and a name. Selected: bone fill, dark text, coral-deep icon. It is a radio group: arrow keys move within it and keys 1–8 pick directly. New effects get a tile with a character icon, never an image.

### Inputs / Fields
- Range sliders: dashed bone track with a 10×14 coral block thumb. The checkbox is drawn as `[ ]` / `[x]`. The select is square with a raised ground.

### Overlays (canvas)
- Faces get corner brackets with a label chip on a ground-coloured background. You: coral, "you · hidden · 0.97". Others: mint, "not you · 0.12". Coasting: dashed coral rectangle, "you · holding last position". Enrolling: coral brackets with a character progress bar.

### X-ray panel (match meters + timeline)
- Toggled by `[ x-ray ]` in the top bar (inverted when on, remembered). Floats over the video's top-right like the guide (90% ground, same shadow); below 760px it sits under the video. It shows the recognizer's own number, cosine similarity to the enrollment (1 = identical), never a derived picture.
- Meters: one row per face, you first: `you  [######|#####----] 0.82`. 16 cells, `#` in coral (you) or mint (others), `-` faint, and the match threshold as a bold coral `|`. Before enrollment, rows read "face 1 found · enroll to score"; while coasting, "you: no match this frame · holding".
- Timeline: the last 10 s on a canvas. Your score as a coral line, the best stranger as a mint line, the threshold dashed coral, dotted gridlines at 0, 0.5 and 1, and coasting stretches shaded coral at 14%.

### Loading and error states
- **Boot log** (intro, after the button): the camera prompt and the model download (~45 MB with WebGPU, ~22 MB on the CPU; cached after the first visit) run together, shown as guide-style lines: `> camera ...... ok`, one line per file with `9.6/19.4 MB` turning to mint `19.4 MB ok`, and `> starting up` (`compiling gpu shaders` on WebGPU). The title names where the models run: `loading face models · runs on your gpu`.
- Under it, a bar of `█` cells (bone) and `░` (faint) whose leading cell scrambles through glyphs in coral, like the wordmark decode, with a tabular percentage. Downloads fill 85%, starting up the rest. The bar eases toward real progress (never ahead of it), so a cached revisit sweeps through in a moment. At 100% the bar and percentage turn mint, hold ~0.4s, then the intro blurs out into the app. Reduced motion: no scramble, no easing.
- A blocked camera turns its line coral and shows the fix plus `[ try again ]`; the download keeps going meanwhile. A failed download marks `starting up` as failed and offers `[ reload ]`.
- The app only opens once the models are ready, so the frame cover just says `waiting for first frame`.
- If the models fail to load or stop working, the same cover turns coral and says what broke and to reload. A frozen frame must never look live.

### Enrollment guide
- Terminal lines (`> camera ...... ok`) over the lower-left of the video, with a live face count, a progress bar `[####------] 4/10` and the coral enroll button.

## Do's and Don'ts

- **Do** draw new UI from characters: brackets, dots, `#`/`-` bars, box-drawing.
- **Do** keep the decode motion (scramble → settle) for moments that matter: wordmark, enrollment success. Respect `prefers-reduced-motion`.
- **Don't** add rounded cards, pills, gradients or a second accent colour.
- **Don't** show anything coral that isn't about the user or the primary action.
