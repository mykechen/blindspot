---
version: 1
slug: "web-index-html"
primary_target: "web/index.html"
related_targets: ["web/app.js","web/app.css"]
---

# Surface: live app (web/index.html)

Scope: the whole web app, one screen. Mode: Experience. Audience: portfolio viewers trying it on their own webcam. Job: turn the camera on, enroll your face in under 15 seconds, watch only your face turn into characters. Constraints: everything local; photo/video upload hidden for now.

## Direction contract

THESIS: The interface is made of the same stuff as the effect: text. Your face is redrawn as characters, and so is everything around it. Refuses the dashboard-around-a-video arrangement (sidebar cards, pill toggles, rounded panels).

OWN-WORLD: Warm black ground (#0F0E0C), bone glyph ink (#E8E2D0), one hot coral (#FF5A36) for YOU and the primary action, one cool mint (#7FD1C7) for other people. Monospace character grid everywhere; frames drawn with box-drawing characters; controls are bracketed text `[ ascii ]`; meters are character bars `[#####-----]`; wordmark is 5×7 pixel lettering set in █ and ░.

STORY: Visitors learn it hides only them, see that nothing leaves the machine, press one button, enroll by sitting alone, and watch their face become ASCII while others stay visible.

FIRST VIEWPORT: Centred pixel-lettered BLINDSPOT decoding out of random glyphs, one line of promise under it, one coral `[ turn on camera ]`, a faint character-cell field behind. After the camera: the video owns about 80% of the viewport inside a box-drawn frame, the enrollment guide typed as terminal lines over its lower-left corner, a status line pinned at the bottom.

FORM: user-pinned, not the roll. seed: none (pinned): "i think can do the ascii art. i really like the text/pixel art." Signature interaction: glyph-decode (characters scramble then settle) used for the wordmark and for the moment enrollment completes.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
