---
title: KONSEI Skin Lab
emoji: 🩺
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Educational skin-lesion classifier. Not a diagnostic tool.
---

# KONSEI Skin Lab

A personal project: a small image classifier for the seven skin-lesion categories in the
HAM10000 dataset, wrapped in a FastAPI backend and a hand-written web frontend.

**Live:** [konsei.app](https://konsei.app)

<p>
  <img src="docs/screenshots/capture-light.png" alt="Capture screen, light theme" width="49%">
  <img src="docs/screenshots/capture-dark.png" alt="Capture screen, dark theme" width="49%">
</p>
<p align="center">
  <img src="docs/screenshots/capture-mobile.png" alt="Capture screen on a phone" width="260">
</p>

A toggle switches between the HAM10000 lesion model and a second model trained on
Fitzpatrick17k (8 conditions; see [Fairness across skin tones](#fairness-across-skin-tones-fitzpatrick17k)).

Educational only. Not a medical device, not a diagnosis. If something on your skin worries
you, see a dermatologist. See [`docs/ETHICS.md`](docs/ETHICS.md) for the full limitations.

## The model

Fine-tuned EfficientNet-B0 on [HAM10000](https://www.nature.com/articles/sdata2018161)
(~10k dermatoscopic images, 7 classes), 20 epochs on a Colab T4.

A few choices worth naming:

- **Class-weighted cross-entropy.** One class (`nv`) is ~67% of the dataset. Unweighted
  training collapses to predicting the majority class.
- **Lesion-grouped train/val/test split.** Many lesions have multiple photos; splitting
  by image would leak the same lesion into both train and test.
- **Model selection by macro-F1, not accuracy.** On an imbalanced set, accuracy is
  dominated by the majority class and doesn't track per-class performance.

### Results

| Metric | Value |
|---|---|
| Validation macro-F1 | 0.730 |
| Melanoma (`mel`) recall | 67.9% |
| Training images | ~10,000 |
| Classes | 7 |

67.9% melanoma recall means the model misses roughly 1 in 3 real melanomas. This is why
the UI shows top-3 guesses, surfaces a "couldn't identify" path when the top-1 confidence
is below a threshold, and never phrases a result as a diagnosis. Training longer didn't
help much (5 → 20 epochs moved recall from 64.2% → 67.9%); the bottleneck is class
imbalance, not optimization time.

### Calibration

Softmax outputs from image classifiers are usually over-confident — a "70%" answer
doesn't actually mean 70% real-world probability. I fit a post-hoc temperature scalar
(Guo et al., 2017) on the HAM10000 validation set by minimizing NLL via LBFGS. T\* came
out to **1.37**, i.e. the model was confident by about 37% more than it should have been.

| Metric | Before | After |
|---|---|---|
| Expected calibration error (ECE) | 0.064 | 0.020 |
| Negative log-likelihood (NLL) | 0.584 | 0.550 |

A 69% drop in ECE, with no change to argmax (so classification accuracy is identical). The
deployed app at [konsei.app](https://konsei.app) uses this T; the fit is committed as
[`calibration.json`](calibration.json) and loaded at startup by [`backend/calibration.py`](backend/calibration.py).

## Fairness across skin tones (Fitzpatrick17k)

A second EfficientNet-B0, trained on [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k)
using the 8 conditions with at least 100 images, evaluated per Fitzpatrick group with
1,000-sample bootstrap 95% confidence intervals.

| Group | n (test) | Top-1 | Top-3 | Macro-F1 |
|---|---|---|---|---|
| Light (I–II) | 51 | 0.766 [0.647, 0.882] | 0.940 [0.863, 1.000] | 0.563 [0.434, 0.715] |
| Medium (III–IV) | 98 | 0.795 [0.714, 0.868] | 0.969 [0.929, 1.000] | 0.771 [0.676, 0.863] |
| Dark (V–VI) | 51 | 0.882 [0.803, 0.961] | 0.981 [0.941, 1.000] | 0.816 [0.653, 0.949] |

Light minus Dark gap (bootstrap CI on the difference):

- Top-1: −0.123 [−0.255, 0.000], not significant
- Top-3: −0.042 [−0.118, +0.020], not significant
- Macro-F1: −0.265 [−0.451, −0.057], significant, in favor of darker skin

This is the opposite of the usual result, and it isn't evidence the model is fairer on
dark skin. The test groups contain very different conditions:

| Test images | Light (I–II) | Dark (V–VI) |
|---|---|---|
| Basal + squamous cell carcinoma | 33 of 51 | 11 of 51 |
| Pityriasis rubra pilaris + lichen planus | 1 of 51 | 28 of 51 |

The light-skin group is mostly the two carcinomas, which look alike and are hard to tell
apart. The dark-skin group is mostly two inflammatory conditions that look more
distinctive, and one of them (PRP) never appears in the light group at all. So the groups
are being graded on different problems. The honest conclusion: at this sample size I
found no evidence the model does worse on darker skin, and the one significant difference
is explained by case mix, not skin tone. Separating the two needs a test set where every
condition appears in every skin-tone group.

## The 7 categories

| Code | Condition | Malignancy |
|------|-----------|------------|
| `akiec` | Actinic keratoses / Bowen's | pre-cancerous |
| `bcc` | Basal cell carcinoma | cancerous |
| `bkl` | Benign keratosis | benign |
| `df` | Dermatofibroma | benign |
| `mel` | Melanoma | cancerous |
| `nv` | Melanocytic nevus (mole) | benign |
| `vasc` | Vascular lesion | benign |

## What's in the repo

- **`notebooks/01_train_ham10000_efficientnet.ipynb`** — the training notebook (data,
  split, model, training loop, evaluation).
- **`notebooks/02_train_fitzpatrick17k_efficientnet.ipynb`** — scaffolded for a second
  model on Fitzpatrick17k with per-skin-type fairness analysis. Not yet run end-to-end.
- **`backend/`** — FastAPI service wrapping the model. Endpoints:
  - `POST /api/predict` — returns top-3 guesses + Grad-CAM overlay (base64 PNG).
  - `POST /api/preflight` — photo-quality gate via Claude vision (rejects blurry /
    non-skin photos before the classifier runs). Fails open with no API key.
  - `POST /api/chat` — follow-up Q&A via Claude text, context-aware. Fails open.
  - Per-IP rate limits + origin allowlist on the above three.
- **`backend/gradcam.py`** — Grad-CAM implementation on EfficientNet-B0's last conv block.
- **`backend/calibration.py`** + **`scripts/calibrate_temperature.py`** — temperature
  scaling. Backend applies T to logits before softmax. The fit script computes T on the
  val set by minimizing NLL via LBFGS. **Not yet run — the deployed model uses T = 1 (no
  calibration applied).**
- **`frontend/`** — vanilla HTML / CSS / JS (no framework). Three-screen flow (capture →
  results → info), webcam via `getUserMedia`, follow-up chat panel, PDF report download,
  scan history (localStorage), dark mode, PWA manifest + service worker.
- **`tests/`** + **`.github/workflows/ci.yml`** — pytest suite for the fail-open behavior
  of the Claude integration, run on Python 3.11 and 3.12 in GitHub Actions.
- **`Dockerfile`** — single-container deploy; the same image serves the FastAPI backend
  and the static frontend.

Deployed behind a Cloudflare Worker reverse proxy on `konsei.app` → Hugging Face Spaces.

## Roadmap

- [x] HAM10000 classifier trained, deployed live
- [x] FastAPI backend + hand-written frontend
- [x] Grad-CAM heatmap on the results screen
- [x] Claude vision preflight gating the classifier
- [x] Claude follow-up Q&A chat
- [x] PWA (installable on iOS/Android home screen)
- [x] Scan history, PDF report export, dark mode
- [x] Pytest + GitHub Actions CI
- [x] **Fitzpatrick17k second model + per-skin-type fairness breakdown** with bootstrap CIs
- [ ] Condition-balanced fairness test (separate skin tone from case mix)
- [ ] Train-on-light-only experiment (notebook 02, section 9b)
- [x] **Calibrated confidence via temperature scaling** (T\* = 1.37, ECE 0.064 → 0.020)
- [ ] Phone domain-gap work (train on smartphone photos, not just dermatoscope)

## Running the notebooks

Open `notebooks/01_train_ham10000_efficientnet.ipynb` in
[Colab](https://colab.research.google.com), set the runtime to T4 GPU, and run top to
bottom. The data-download cell walks through grabbing HAM10000 from Kaggle (see
[`docs/DATA.md`](docs/DATA.md)).

## Running the web app locally

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 7860
```

Open `http://127.0.0.1:7860`. The model file (`skin_classifier_efficientnet_b0.pt`) must
be at the project root. The Claude features are no-ops unless `ANTHROPIC_API_KEY` is set.

## Project layout

```
skin-condition-classifier/
├── backend/
│   ├── main.py              # FastAPI app, routes, rate limiting, origin allowlist
│   ├── model.py             # Model load + predict_top3 (applies temperature scaling)
│   ├── gradcam.py           # Grad-CAM heatmap overlay
│   ├── calibration.py       # Reads calibration.json (T), falls back to 1.0
│   └── claude.py            # Vision preflight + chat, fail-open without API key
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── manifest.json        # PWA manifest
│   ├── sw.js                # service worker
│   └── icon-{192,512}.png   # app icons
├── scripts/
│   └── calibrate_temperature.py
├── notebooks/
│   ├── 01_train_ham10000_efficientnet.ipynb
│   └── 02_train_fitzpatrick17k_efficientnet.ipynb
├── tests/
│   └── test_claude.py
├── .github/workflows/ci.yml
├── docs/
│   ├── DATA.md
│   └── ETHICS.md
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── skin_classifier_efficientnet_b0.pt  # trained weights (NOT in git)
```

## License

[MIT](LICENSE) © 2026 David Nguyen
