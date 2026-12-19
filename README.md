<div align="center">

# 🦺 Saha

**AI-powered hard hat and high-visibility vest detection**

Finds workers in photos and videos and checks, person by person, whether they wear a hard hat and a vest.
Runs entirely on your machine; images never leave it.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLO26s](https://img.shields.io/badge/Model-YOLO26s-111F68)
![FastAPI](https://img.shields.io/badge/FastAPI-local%20server-009688?logo=fastapi&logoColor=white)

<img src="docs/images/app-video.png" alt="Live video analysis in Saha" width="860">

</div>

## ✨ Features

- 🎥 **Live video analysis** — videos play at normal speed while detection runs (24–30 fps at 720p).
- 👷 **Per-person verdict** — hard hat and vest are judged separately as **OK**, **Missing** or **Uncertain**.
- 🤔 **Honest uncertainty** — a hidden head or torso gives "Uncertain", never a guessed "Missing".
- 🔁 **Stable in video** — temporary person numbers and a majority vote over the last second.
- 🦴 **Optional pose check** — keypoints confirm the hard hat is on the head and the vest on the torso.
- 💾 **Export** — save the frame as PNG and the detections as JSON, including the model used.

## 📈 Results

Pilot model (V1) versus the final model (V4) on the same 200 validation images:

| | V1 (pilot) | **V4** |
|---|---:|---:|
| Bare-headed people caught | 32.5% | **67.5%** |
| People without a vest caught | 17.4% | **69.4%** |
| mAP@50 (EVREN) | 63.0% | **87.9%** |
| mAP@50–95 (EVREN) | 40.3% | **66.9%** |
| Time per frame (RTX 4060) | — | **~16 ms** |

14,099 images from three public datasets were screened and cleaned to build the 3,637-image V4 training set.
📄 Full story, method and every measurement: **[Project report](docs/PROJECT_REPORT.md)**

## 🚀 Quick start

```bash
git clone https://github.com/BerhakTanyildizi/construction-ppe-detection.git saha && cd saha
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

Open **http://127.0.0.1:8765** and press `Ctrl+C` in the terminal to stop.

- An NVIDIA GPU is used automatically; on CPU a frame takes about 155 ms.
- Optional pose check — download the model once:
  `curl -L -o models/yolo26s-pose.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt`
- Windows: run `python -m saha.app` in the project folder instead of `./run.sh`.

More options (model, resolution, threshold, port): **[Usage guide](USAGE.md)**

## 🧠 How it works

```
Photo / video  →  YOLO26s (V4, 960 px)  →  person–equipment matching  →  per-person verdict
                  person · hard hat · bare head · vest · no vest
```

<img src="docs/images/app-photo.png" alt="Photo analysis in Saha" width="860">

1. The model detects five classes. "Bare head" and "no vest" are classes of their own, so missing equipment is learned directly.
2. Each equipment box is matched to exactly one person's head or torso region.
3. No evidence, conflicting evidence or a head that is too small gives **Uncertain**.

## 📁 Project structure

```
saha/         App (FastAPI), matching rules, data preparation and evaluation tools
saha/web/     Front end: HTML, CSS and the live video engine
models/       V4 weights and evaluation reports (eval/)
notebooks/    Data exploration and dataset checks
datasets/     Notes and counts of each dataset version (no images)
docs/         Project report and screenshots
examples/     The three example photos shown in the app
tests/        Automated tests: ./run.sh -m unittest discover -s tests -v
```

## 📦 What is in the repository?

| Included | Not included |
|---|---|
| Source code, tests and notebooks | Raw datasets and training packages (~27 GB) |
| **V4 model weights** (19 MB) | V1 and V3 weights, pose model (downloadable) |
| Evaluation reports and error samples | Test photos and demo videos |

To rebuild the data, download [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/), [SHEL5K](https://doi.org/10.17632/9rcv8mm682.4) and [SH17](https://github.com/ahmadmughees/SH17dataset) into `Datas/` — see [datasets/](datasets/README.md).

## ⚠️ Limitations

Saha is a **prototype** and an early-warning aid; a person makes the final decision. It can take some caps for hard hats, miss an open vest or overlook distant workers. It has not yet been tested on hand-labelled real site video.

## 📜 License & credits

- **SH17**, used for training, is licensed CC BY-NC-SA 4.0, so the V4 weights are for **non-commercial use only**.
- **Construction-PPE** and **SHEL5K** are CC BY 4.0. The example photos are listed in [examples/SOURCES.md](examples/SOURCES.md).
- Model and training framework: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Video in the screenshot: [Pixabay](https://pixabay.com/videos/construction-worker-construction-site-135892/).

## 👤 Author

Designed and built by **Mahmut Berhak Tanyıldızı**.
