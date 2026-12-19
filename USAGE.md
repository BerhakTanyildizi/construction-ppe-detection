# Saha · Usage guide

Start the app from the project folder with `./run.sh` and open **http://127.0.0.1:8765**. Press `Ctrl+C` in the terminal to stop it. Everything runs on your own machine; no file is sent anywhere.

## Choosing a model

The default model is **V4** (`models/yolo26s_v4_best.pt`, 960 px). The terminal prints the active model at start-up, and the app shows it in the header and the footer. Hover over the header tag to see the file, its SHA-256 and the device.

| Goal | Command |
|---|---|
| V4, 960 px (default) | `./run.sh` |
| V3, 960 px (comparison) | `./run.sh -m saha.app --model v3` or `SAHA_MODEL=v3 ./run.sh` |
| V1 pilot, 640 px (comparison) | `./run.sh -m saha.app --model v1` or `SAHA_MODEL=v1 ./run.sh` |
| Another resolution | `./run.sh -m saha.app --imgsz 640` or `SAHA_IMGSZ=640 ./run.sh` |
| CPU only | `./run.sh -m saha.app --device cpu` or `SAHA_DEVICE=cpu ./run.sh` |
| Second instance on another port | `./run.sh -m saha.app --model v3 --port 8766` |
| Small-head threshold (default 8, 0 disables) | `./run.sh -m saha.app --min-head 16` or `SAHA_MIN_HEAD=16 ./run.sh` |

Only the V4, V3, V1 and pose weights can be loaded, and only if their SHA-256 matches the value in the code. The repository ships V4 only; the V1 and V3 weights are not published. On an RTX 4060 laptop GPU, V4 at 960 px takes about 16 ms per frame on the server, on the CPU about 155 ms.

**Small-head rule.** If the short side of a helmet or bare-head box is below 8 px (measured on the 960 px image the model sees), the helmet status becomes **Uncertain**. On the 200 validation images, 16 px would drop the caught bare-headed people from 114 to 89 with V4, while 8 px keeps 114. Raise the threshold for more caution: dangerous misses fall from 7 to 4, but more people stay Uncertain.

**Pose check.** Tick **Pose check** in the side panel. The app then finds head, shoulder and hip keypoints with the official Ultralytics YOLO26s-pose model (`models/yolo26s-pose.pt`, SHA-256 pinned) and checks:

- A helmet that is not above the head keypoints becomes **Uncertain** with the note "may be carried".
- A vest that does not cover the torso centre between shoulders and hips becomes **Uncertain**.
- No **Missing** verdict is given when the head or torso keypoints are not visible.

The reason for every Uncertain result is shown in the person list. The check adds about 10 ms per frame on the GPU and 90 ms on the CPU. Download the model once:

```bash
curl -L -o models/yolo26s-pose.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt
```

## Analysing photos and videos

- The app opens with Example 3 (four workers). Example 1 has three workers; V4 marks the open vest there as missing. Example 2 shows missing equipment. The photos are in [examples/](examples/SOURCES.md): Construction-PPE validation images, never used for training.
- **Open file** accepts an image or a browser-supported video. **Play** (or the space bar) plays the video at its own speed while the analysis runs. The picture lags a fraction of a second so that the boxes keep up. Pausing re-analyses the current frame at full resolution. You can seek and change the threshold or the pose check while playing.
- In video, person numbers are temporary. A status is the majority of the last second; a mixed second gives **Uncertain**. In the JSON, `helmet` and `vest` belong to that frame and `last_second` to the last second.
- 4K videos can slow the browser down. Make a 720p copy first: `ffmpeg -i video.mp4 -an -vf scale=1280:-2 -c:v libx264 -crf 20 -pix_fmt yuv420p video_720.mp4`
- **Save frame** downloads the frame on screen as PNG, **Download result** the detections and person matches as JSON. The JSON `model` field names the key, file, SHA-256, resolution and device used.
- **OK** means a helmet or vest box matches the head or torso region. **Missing** requires the model to see a bare head or a torso without a vest. An ambiguous, conflicting or absent match gives **Uncertain**. Equipment boxes can show even when no person is found.
- This is a prototype. It can fail on partly hidden people, in crowds and with carried equipment. Never make a site decision without a human check.

## Extending the training data

The **Label review** screen lists SH17 and SHEL5K images (it needs the local datasets and catalogue). SH17 images with vests and SHEL5K frames with mixed helmet states come first. Exact copies and test images never enter the queue.

1. Check all five classes. Box every person and every visible helmet and vest. Never use a person box as a bare head. Do not conclude that equipment is missing when the head or torso is hidden.
2. Dashed boxes are model proposals, made only for training images. Source labels can be wrong too. Delete a wrong box in the list, pick a class and draw a new one.
3. Decide with **Approve all labels** or **Exclude from training**. Decisions are stored locally in `datasets/ppe_v2/review`; use Previous/Next to revisit them.
4. **Build YOLO ZIP** packages the 1,000 base images plus the newly approved images into `datasets/ppe_v2/`. At least one new training image must be approved, and identical content is never packaged twice. Check every source licence before sharing a package.

## Maintenance

Use Python 3.11: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`. `run.sh` picks the active virtual environment or `./.venv`; set `SAHA_PYTHON=/path/to/python` to choose another interpreter. Load only trusted `.pt` files.

| Task | Command |
|---|---|
| Run the tests | `./run.sh -m unittest discover -s tests -v` |
| Compare models on the 200 validation images | `./run.sh -m saha.compare --imgsz 960 --set ppe --out v3_v4_ppe --weights v3=models/yolo26s_v3_best.pt v4=models/yolo26s_v4_best.pt` |
| Same on the independent SHEL5K set | `... --set shel --out v3_v4_shel ...` |
| Evaluate one weight file | `./run.sh -m saha.validate --weights models/yolo26s_v4_best.pt --imgsz 960 --device 0 --out models/eval/v4_960.json` |
| Rebuild the data catalogue | `./run.sh -m saha.data catalog` |
| Rebuild the V4 package | `./run.sh -m saha.v4 scan`, `./run.sh -m saha.v4 label`, `./run.sh -m saha.v4_release` |

`saha.compare` writes Ultralytics metrics, results at the app threshold, per-person status and error sheets to [models/eval/](models/eval/). The evaluation and data tools need the datasets, which are not part of the repository (see [datasets/](datasets/README.md)). Model training runs on the EVREN platform; `saha.finetune` exists for controlled local experiments and starts only with `--approved`.
