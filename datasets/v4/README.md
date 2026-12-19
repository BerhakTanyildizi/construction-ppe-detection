# Dataset V4 (the data behind the app's model)

Five-class package `baret_ve_yelek_tespiti_v4_5sinif.zip`: the complete V3 package byte for byte (all 5,102 files compared) plus **1,286 new SH17 workplace photos**. 3,637 training and the same 200 validation images.

| Class | V3 train | V4 train | Validation |
|---|---:|---:|---:|
| 0 · person | 4,391 | 6,177 | 481 |
| 1 · helmet | 2,822 | 2,912 | 294 |
| 2 · no_helmet | 1,523 | 3,219 | 179 |
| 3 · vest | 1,811 | 1,839 | 340 |
| 4 · no_vest | 2,531 | 4,289 | 130 |
| Images | 2,351 | 3,637 | 200 |

The increase is deliberately in bare heads and torsos without a vest. The new frames include bald heads, caps, beanies and bandanas, which V3 sometimes took for hard hats.

## Label origin

- **person, helmet, vest:** SH17 source boxes.
- **no_helmet:** SH17 head boxes not covered by a hard hat, paired with the same rules as V3 (`saha.v3.owner`).
- **no_vest:** a torso box drawn from the YOLO26s-pose shoulder and hip keypoints. The rule was fitted to 267 hand-drawn `no_vest` boxes of the Construction-PPE training set: mean IoU 0.73, 90% of boxes ≥ 0.5.
- A photo was used only if every person had a head label and either a vest or a visible torso, and no person was shorter than 10% of the image height.

## Checks

- **V3 cross-check:** V3 ran on every candidate. 81 photos where V3 disagreed with the labels about vests or people were dropped.
- **Head disagreements reviewed by hand:** all 121 photos where V3 saw a hard hat on a derived bare head were checked. 99 showed caps, beanies or hats and were kept as hard examples; 11 with a hard hat missing in the source and 9 unclear ones were removed. Decisions: [saha/labels/v4_review.json](../../saha/labels/v4_review.json).
- **Context:** only photos whose Pexels description mentions a workplace, or with tool, glove or ear-muff labels, were used; 1,169 office and portrait photos were left out.
- **Similarity:** 35 photos with a similar scene in another split were removed using the V3 scene list.
- The derived labels had no complete independent human review; random samples looked correct.

## Training on EVREN (16 December 2026)

YOLO26s from `yolo26s.pt`, 960 px, 40 epochs, patience 8 — the settings recorded in the V3 checkpoint. The best epoch was the last one. EVREN mAP@50 87.9%, mAP@50–95 66.9%. Weights: `models/yolo26s_v4_best.pt`, SHA-256 `c43b131c0e9fbf4f76642419807a3116f84eef2a35b471d2f0db907dfa072fbc`.

Not a data-only comparison: V3 used shear 10, perspective 0.001 and dropout 0.05; V4 used none of them.

Local comparison at 960 px and the app's 35% threshold, with 95% bootstrap intervals over images:

| Set | Measure | V3 | V4 | Difference |
|---|---|---:|---:|---:|
| ppe (200) | no_helmet recall | 0.648 | 0.665 | +0.017 (−0.022, +0.059) |
| ppe (200) | no_vest recall | 0.723 | 0.715 | −0.008 (−0.054, +0.034) |
| shel (443) | no_helmet recall | 0.787 | 0.789 | +0.002 (−0.024, +0.029) |
| ppe | mAP@50 / mAP@50–95 | 0.857 / 0.594 | 0.859 / 0.633 | |
| shel | mAP@50 / mAP@50–95 | 0.847 / 0.533 | 0.819 / 0.539 | |

On 773 held-out SH17 photos, bare heads taken for hard hats fell from 28 to 8 of 1,165, while real hard hats found fell from 103 to 96 of 182. The predefined acceptance test (higher recall for both missing classes) was not met; V4 was chosen based on real test photos. Reports: [ppe](../../models/eval/v3_v4_ppe.md) · [shel](../../models/eval/v3_v4_shel.md).

## Rebuilding

```bash
./run.sh -m saha.v4 scan          # V3 and pose predictions (GPU, ~3 min)
./run.sh -m saha.v4 label         # candidates and disagreement counts
./run.sh -m saha.v4_release       # datasets/v4/
./run.sh -m saha.check_release --v4
./run.sh -m unittest tests.test_v4 -v
```

## Sources and licences

- [SH17](https://github.com/ahmadmughees/SH17dataset): Hafiz Mughees Ahmad and Afshin Rahimi, [2024 paper](https://doi.org/10.1016/j.jnlssr.2024.09.002), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This adaptation is for non-commercial education and research; Pexels source details are kept in the local inventory.
- [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) and [SHEL5K v4](https://doi.org/10.17632/9rcv8mm682.4): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attributions are kept in each package's `data.yaml`.
- Torso boxes were drawn with the official Ultralytics [YOLO26s-pose](https://github.com/ultralytics/assets/releases/tag/v8.4.0) model.

Counts and checksums: [report.json](report.json) · [loader_check.json](loader_check.json)
