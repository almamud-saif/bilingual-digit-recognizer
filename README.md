# Bilingual Digit Recognizer (Bangla & English)

Recognises handwritten **Bangla (০–৯)** and **English (0–9)** digits drawn in
the browser, trained on the original project's own **421 images**
(21 per digit). This is a modernised rebuild of the 2025 AI Lab project
(Java Swing + Weka); the original code, report and dataset are kept in
`legacy/` and `dataset/`.

## Run it

Double-click **`START-DIGIT-RECOGNIZER.bat`** (Windows). The browser opens
by itself; nothing needs to be installed beyond Python 3.
Or manually: `python backend/app.py` then open http://127.0.0.1:8767/

## What it does

- Draw with mouse or finger, or upload an image of a digit.
- Prediction with **top-3 guesses** and confidence bars.
- Shows the **closest training images**, so you can see why it guessed that.
- **Teach mode:** tap the correct digit and your drawing is saved to
  `data/learned.json` and used immediately — the app improves with use.
- Bilingual **user guide**, **guided tour**, quiz, dark mode, and a full
  English/Bangla language toggle.

## How it works, honestly

The original pipeline shrank the whole 250×350 canvas to 28×28 without
cropping or centring, so the same digit landed on different pixels every
time. Measured on the original data with leave-one-out testing, that
approach scores about **27%**.

This version crops to the digit, centres it, shrinks to 28×28, blurs the
thin strokes, and compares against all 421 templates (each also shifted in
seven directions for position tolerance) with a distance-weighted
3-nearest-neighbour vote. Leave-one-out accuracy on the same data:
about **68%**. The dataset is small (21 images per digit), so expect
roughly 7 out of 10 correct at first, improving as you teach it your
handwriting. No accuracy beyond what was measured is claimed.

## Audit notes (what was wrong with the old folder)

- The Swing GUI loaded `Models/ok.model`, which was missing from the
  folder, and used a hard-coded `D:\Student\...` path.
- 12 ARFF files were really 3 datasets; 8 model files were all
  RandomForest with duplicate pairs; no accuracy was recorded anywhere.
- Duplicates, `.git`, NetBeans build output and copied images were removed
  in this rebuild; originals that matter are preserved in `legacy/`.

## Layout

```text
├── START-DIGIT-RECOGNIZER.bat   one-click start on Windows
├── USER-GUIDE.md                bilingual user guide (English + Bangla)
├── backend/app.py               tiny standard-library server + teach storage
├── frontend/                    draw canvas, prediction, guide, tour, quiz
│   └── templates.json           421 preprocessed training templates
├── dataset/images/              the original 421 training images
├── legacy/                      original Java, ARFF, report, old README
└── screenshots/app.png
```

## Author

**Md. Al Mamud**

- GitHub: https://github.com/almamud-saif
- Portfolio: https://mdalmamud.netlify.app

Copyright (c) 2026 Md. Al Mamud. Released under the [MIT License](LICENSE); please keep the copyright notice when reusing this work.
