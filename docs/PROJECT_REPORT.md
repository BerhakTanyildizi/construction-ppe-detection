# Saha: helmet and vest detection with AI — project report

This report covers the project from start to finish: goal, data, models, application, tests, results and open issues.
The datasets, older model weights, test photos and demo videos are not in the repository; the numbers below were produced with the local copies. See the [README](../README.md) for what the repository contains.

Last update: 19 December 2026

## 1. Summary

- **What:** A local application that finds workers in photos and videos and shows, per person, whether a hard hat and a high-visibility vest are worn.
- **How:** Three public datasets were merged and cleaned, a YOLO26s detector was trained in three versions, and rules turn the detections into per-person decisions.
- **Result:** From the pilot to the final model, the share of bare-headed people caught rose from 32.5% to 67.5%, and of people without a vest from 17.4% to 69.4% (200 validation images).
- **Speed:** About 16 ms per frame on an RTX 4060 laptop GPU. Images never leave the computer.
- **Limits:** A pre-warning tool only. It still takes some caps for hard hats, can miss distant people and can overlook an open vest. A human makes the final decision.

## 2. Problem and goal

According to Turkish Social Security (SGK) data, 733,646 occupational accidents and 1,897 deaths were reported in Türkiye in 2024 (Altıntoprak and Görücü, 2026). Checking protective equipment such as hard hats and vests by eye, all day, is hard.

The goal was a system that helps notice missing equipment early in camera images and can say "I don't know" when the evidence is unclear.

## 3. Scope and roadmap

The long-term idea covers more PPE types, video tracking and incident logging. This version focuses on hard hats and vests.

| Feature | Status |
|---|---|
| Review and merge the datasets | Done |
| Train and compare the object detector | Done (V1, V3, V4) |
| Hard hat and vest check | Done |
| Local interface with photo and live video analysis | Done |
| Tell a carried hard hat from a worn one | Partly: position rule and optional pose check, no dedicated classifier |
| Goggles and gloves | Not started |
| Person tracking and multi-frame decisions | Basic: temporary numbers in video and a one-second majority vote; ByteTrack / BoT-SORT not compared |
| Live camera, incident log, CSV export | Not started |
| Restricted-zone violations | Out of scope |

## 4. Timeline

| Date (2026) | Step |
|---|---|
| 10 December | Datasets downloaded, exploration notebooks |
| 15 December | First five-class dataset (V1), 3-epoch pilot training on EVREN, first web app |
| 15 December | Common catalogue of 14,099 images, cleaning, V2 and V2.1 packages |
| 16 December | V3 dataset and training, integration, V1–V3 comparison |
| 16 December | Small-head rule and pose check |
| 16 December | V4 dataset, EVREN training, V3–V4 comparison, V4 as default |
| 16 December | Live video analysis, temporary person numbers, dark theme |

Models were trained on the EVREN platform; review and tests ran on a local laptop (RTX 4060, 8 GB). AI coding assistants (Codex and Claude Code) helped with code and data preparation.

Author: Mahmut Berhak Tanyıldızı.

## 5. Data

### 5.1 Sources

| Dataset | Images | Why | Gap |
|---|---:|---|---|
| Construction-PPE | 1,000 | Hard hat, vest and their absence labelled directly | Small; partly generated images |
| SHEL5K | 5,000 | Many helmeted and bare heads from real sites | No vest labels, about 416×416 px |
| SH17 | 8,099 | Varied workplaces, high resolution | No "missing" labels |
| **Total** | **14,099** | | |

**Licences:** Construction-PPE and SHEL5K are CC BY 4.0. SH17 is CC BY-NC-SA 4.0 (non-commercial), so the V3 and V4 models are for education and research only.

### 5.2 Classes

| Id | Class | Meaning |
|---|---|---|
| 0 | `person` | Person |
| 1 | `helmet` | Hard hat |
| 2 | `no_helmet` | Visible bare head |
| 3 | `vest` | High-visibility vest |
| 4 | `no_vest` | Visible torso without a vest |

Because "bare head" and "no vest" are classes of their own, the model learns missing equipment directly. A hard hat that simply cannot be seen is never counted as missing; the head may be hidden or outside the frame.

### 5.3 Data problems and fixes

| Problem | Fix |
|---|---|
| 4,924 of 5,000 SHEL5K images were padded with mirrored edges, so one hard hat appeared twice | Mirrored edges detected and cropped, boxes recomputed |
| 205 SH17 photographers appeared in both the published train and validation lists | Frames of one photographer kept in one split |
| Near-duplicate scenes | Found with image hashes; pairs across train and validation removed |
| No vest labels in SHEL5K, no "missing" labels in SH17 | Derived from model proposals, geometric rules and, for V4, a pose model |
| An unlabelled object teaches the model "background" | Only images that could be labelled for all five classes entered the main package |

### 5.4 Dataset versions

All versions use the same 200 Construction-PPE validation images.

| Version | Training images | Bare heads | Torsos without vest | Main change |
|---|---:|---:|---:|---|
| V1 | 800 | 634 | 437 | Construction-PPE only |
| V2.1 | 1,419 | 999 | 1,468 | SHEL5K added |
| V3 | 2,351 | 1,523 | 2,531 | SH17 and more SHEL5K |
| V4 | 3,637 | 3,219 | 4,289 | 1,286 new SH17 workplace photos |

V2.1 was never trained on its own; it became the base of V3.

![Class balance across dataset versions](../datasets/class_balance.png)

### 5.5 How V4 was built

V3's errors showed that it sometimes took beanies, caps and bald heads for hard hats. V4 targets this:

1. 6,072 SH17 photos not used in V3 were scanned with V3 and the pose model; 2,591 candidates remained.
2. Torso-without-vest boxes were drawn from shoulder and hip keypoints. Against 267 hand-drawn boxes the mean IoU is 0.73.
3. 121 heads where V3 disagreed with the labels were checked one by one. Real hard hats and unclear cases were removed; 66 hard examples entered the package.
4. 1,169 office and portrait photos were left out.
5. In total 1,286 photos were added; every V3 file was kept byte for byte.

The derived labels had no complete independent human review. Details: [datasets/v4](../datasets/v4/README.md).

## 6. Model training

The model is **YOLO26s**, a real-time object detector with about 9.5 million parameters. Every version started from the pretrained `yolo26s.pt` weights.

| | V1 (pilot) | V3 | V4 |
|---|---:|---:|---:|
| Training images | 800* | 2,351 | 3,637 |
| Epochs | 3 | 40 | 40 |
| Image size | 640 | 960 | 960 |
| EVREN mAP@50 | 63.0% | 86.7% | **87.9%** |
| EVREN mAP@50–95 | 40.3% | 61.3% | **66.9%** |
| EVREN precision | 81.5% | 91.8% | 91.6% |
| EVREN recall | 57.0% | 81.0% | 82.0% |

\* EVREN removed some background images from the pilot.

V4 trained for about 14 minutes on EVREN. mAP@50 was 17.5% after the first epoch, 77.1% after the fifth and 87.9% after the last. The best epoch was the last one, so longer training may still help.

**Terms.** *Precision:* how many of the model's detections are right. *Recall:* how many of the real objects are found. *mAP:* a single score over classes and thresholds; mAP@50–95 also judges box placement strictly.

## 7. Results

All numbers below were measured locally, each model at its training size (V1 640 px, V3 and V4 960 px). Small differences to the EVREN values come from evaluation settings.

### 7.1 Main validation set: 200 images

Recall at the app's 35% confidence threshold:

| Class | V1 | V3 | V4 |
|---|---:|---:|---:|
| Person | 78.8% | 91.9% | 91.7% |
| Hard hat | 57.1% | 84.7% | 84.4% |
| Bare head | 31.3% | 64.8% | **66.5%** |
| Vest | 59.1% | 91.5% | 91.2% |
| No vest | 23.1% | 72.3% | 71.5% |

| Overall | V1 | V3 | V4 |
|---|---:|---:|---:|
| mAP@50 | 0.619 | 0.857 | 0.859 |
| mAP@50–95 | 0.393 | 0.594 | **0.633** |

### 7.2 Per-person result

The app's decision for each person compared with the decision derived from the labels (200 images, small-head rule off):

| Measure | V1 | V3 | V4 |
|---|---:|---:|---:|
| Bare-headed people caught (of 169) | 55 (32.5%) | 113 (66.9%) | **114 (67.5%)** |
| People without vest caught (of 121) | 21 (17.4%) | **90 (74.4%)** | 84 (69.4%) |
| Bare-headed person shown as OK | 1 | 11 | 7 |
| Helmeted person shown as missing | 0 | 3 | 6 |

V1 makes few errors only because it finds few people and leaves most as Uncertain.

### 7.3 Independent set: 443 SHEL5K images

None of these images was used for training. They have no vest labels, so only the hard-hat side is measured.

| Measure | V1 | V3 | V4 |
|---|---:|---:|---:|
| mAP@50 | 0.611 | **0.847** | 0.819 |
| Bare-head recall | 56.9% | 78.7% | **78.9%** |
| Bare-head precision | 78.3% | 93.4% | **94.2%** |

### 7.4 Caps and beanies

On 773 SH17 photos never used for training:

| Measure | V3 | V4 |
|---|---:|---:|
| Bare heads taken for hard hats (of 1,165) | 28 | **8** |
| Real hard hats found (of 182) | **103** | 96 |

These labels were derived by rule and the photos resemble the V4 additions, so this test may favour V4.

### 7.5 Is V4 really better?

Compared with V1, clearly. **Compared with V3, overall it is a tie.**

- The recall differences between V3 and V4 are within chance: for bare heads +1.7 points, 95% interval −2.2 to +5.9.
- V4 clearly wins on box placement (mAP@50–95) and on taking hats for hard hats.
- The two trainings did not use identical settings: V3 had shear 10, perspective and dropout, V4 did not. How much of the difference comes from the data cannot be said for sure.
- V4 was chosen based on its results on real test photos. V3 remains available for comparison.

On real site photos (kept locally, not in the repository) V4 correctly shows a man holding his hard hat as bare-headed, finds all six vests in a crowded scene where V1 and V3 each mislabel a helmeted worker, but takes two workers in caps for helmeted.

## 8. The application: Saha

A browser-based application that runs entirely on the local machine. Back end: Python and FastAPI; front end: plain HTML, CSS and JavaScript.

![Photo analysis](images/app-photo.png)

### 8.1 Pipeline

1. The user opens a photo or a video. A video plays at its own speed while the model keeps analysing the newest frame.
2. V4 finds people, hard hats, bare heads, vests and torsos without a vest.
3. Each equipment box is matched to exactly one person by position.
4. Hard hat and vest status are shown per person. In video, each person gets a temporary number and the status is the majority of the last second, so single-frame errors rarely reach the screen.

### 8.2 Three states

| State | When |
|---|---|
| **OK** | A hard hat in the head region or a vest in the torso region |
| **Missing** | The model saw a bare head or a torso without a vest |
| **Uncertain** | No evidence, conflicting evidence, a box shared by two people or a head that is too small |

### 8.3 Features

- Photo analysis and **live video analysis**: play, pause, seek, full screen
- Summary counts: people, no hard hat, no vest; person box colour shows the state
- Adjustable confidence threshold (default 35%)
- **Optional pose check:** head, shoulder and hip keypoints confirm that the hard hat is on the head and the vest on the torso
- The reason for each Uncertain result is shown when known
- PNG and JSON export, with the model used recorded in the JSON
- Model choice between V4, V3 and V1
- A label review screen for preparing new training data

![Live video analysis](images/app-video.png)

### 8.4 Chosen settings

- **Confidence 35%:** thresholds from 25% to 50% were tried on V4 without a clear gain.
- **Small-head rule 8 px:** 16 px dropped the caught bare-headed people from 114 to 89; 8 px keeps 114.
- **960 px:** with V3, going down to 640 px lowered bare-head recall from 64.8% to 55.9%.

### 8.5 Speed

| Hardware | Time per frame |
|---|---:|
| RTX 4060 laptop GPU | about 16 ms |
| CPU only (i7-12650H) | about 155 ms (measured with V3, same architecture) |
| Live 720p video, RTX 4060 | 24–30 fps playback, about 25 analyses per second |
| Pose check, extra | about 10 ms on the GPU, 90 ms on the CPU |

## 9. Tests

- 24 automated tests: matching rules, model selection, data packages, label export. A fresh clone without datasets runs 19 of them and skips the 5 that need local data.
- The app was tested in a real browser with photos, videos, the pose check and JSON export.
- Live video was tried with three stock videos (Mixkit, Pexels, Pixabay). The boxes on screen matched a separate analysis of the same frame with a median IoU of 0.98. These videos have no hand-made ground truth, so **video accuracy was not measured.**
- In a close-up video a worker with a vest stayed Uncertain in most frames; the torso rule for people cut off by the frame edge was fixed, without changing any decision on the 200 validation images.
- In an occlusion test with V3, all 8 people with a covered head became Uncertain; of 8 with a covered torso, 7 became Uncertain and one was wrongly shown as missing.
- Bugs found and fixed: the canvas went blank 34.8% of the time during playback (now 0%), the first video frame was captured black, and a broken upload caused a server error.

## 10. Known limitations

1. **Some caps are still taken for hard hats.**
2. **An open vest is sometimes shown as missing.** V4 makes this error on Example 1 in the app; V3 does not. A likely cause: V4 added many no-vest examples but only 28 new vest examples.
3. **Small, distant people** can be missed.
4. **Partly hidden torsos**, for example in a forklift cab, are hard.
5. **Wearing is checked indirectly.** A hard hat carried in the hand was handled correctly in one real photo; a hard hat held at head height was not tested.
6. **Person numbers are temporary.** People get a new number after leaving the frame or being hidden. A crowded 30-second clip with a moving camera produced 45 numbers, so they must not be used for counting.
7. **Limited validation.** The main set comes from one source, contains generated images and a few missing labels, and the thresholds were chosen on the same set.

## 11. Lessons and next steps

**Lessons**

- The biggest jump came from the pilot to V3, when data, epochs and resolution all increased.
- More data does not always mean better results: V4 added 1,286 images and stayed close to V3 overall.
- One overall score is not enough. Per-person errors and real photos revealed different problems.
- Being able to say "Uncertain" is worth more than raising false alarms.

**Next steps**

1. An independent test with hand-labelled real site video
2. New training examples of workers in caps
3. Stronger person tracking, with measured accuracy
4. More open-vest examples to rebalance the training data
5. Live camera input and an incident log
6. A dedicated classifier for carried versus worn equipment
7. Goggles and gloves

## 12. Files and references

| Topic | File |
|---|---|
| Usage guide | [USAGE.md](../USAGE.md) |
| Dataset versions | [datasets/](../datasets/README.md) |
| V1–V3 evaluation | [report](../models/eval/v1_v3_comparison.md) |
| V3–V4 evaluation | [200 images](../models/eval/v3_v4_ppe.md) · [443 images](../models/eval/v3_v4_shel.md) |
| V1 on the 443 images | [report](../models/eval/v1_shel.md) |
| Error samples | [models/eval/errors](../models/eval/errors/) |
| Data exploration | [notebooks/](../notebooks/) |

**Data and model sources**

- Ultralytics, [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/), CC BY 4.0
- Otgonbold et al. (2022), SHEL5K, Sensors 22(6), 2315, [doi.org/10.3390/s22062315](https://doi.org/10.3390/s22062315), CC BY 4.0
- Ahmad and Rahimi (2025), SH17, Journal of Safety Science and Resilience 6(2), 175–185, [doi.org/10.1016/j.jnlssr.2024.09.002](https://doi.org/10.1016/j.jnlssr.2024.09.002), CC BY-NC-SA 4.0
- Ultralytics YOLO26s and YOLO26s-pose
- Altıntoprak and Görücü (2026), Sosyal Güvence, (30), 2273–2302, [doi.org/10.21441/sosyalguvence.1796936](https://doi.org/10.21441/sosyalguvence.1796936)
