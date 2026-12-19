# V3 vs V4 comparison

The same 200 validation images (Construction-PPE, `datasets/ppe_v1/images/val`). Device `0`, batch 1. mAP with Ultralytics defaults (conf 0.001, IoU 0.7). Operating point: confidence 0.35, matching IoU ≥ 0.5. This set comes from a single source and is no substitute for an independent field test.

## Overall (Ultralytics)

| Model | imgsz | mAP@50 | mAP@50–95 | Precision | Recall | Latency (median) |
|---|---:|---:|---:|---:|---:|---:|
| V3 | 960 | 0.857 | 0.594 | 0.921 | 0.811 | 14.0 ms |
| V4 | 960 | 0.859 | 0.633 | 0.911 | 0.819 | 14.1 ms |

## Per class (Ultralytics)

| Class | V3@960 P / R / mAP50 | V4@960 P / R / mAP50 |
|---|---:|---:|
| person | 0.934 / 0.921 / 0.954 | 0.947 / 0.923 / 0.947 |
| helmet | 0.958 / 0.837 / 0.891 | 0.948 / 0.860 / 0.891 |
| no_helmet | 0.802 / 0.637 / 0.704 | 0.792 / 0.676 / 0.741 |
| vest | 0.981 / 0.915 / 0.943 | 0.967 / 0.906 / 0.940 |
| no_vest | 0.933 / 0.744 / 0.790 | 0.901 / 0.731 / 0.776 |

## At the app threshold (conf 0.35)

| Class | V3@960 P / R | V4@960 P / R |
|---|---:|---:|
| person | 0.957 / 0.919 | 0.974 / 0.917 |
| helmet | 0.954 / 0.847 | 0.961 / 0.844 |
| no_helmet | 0.835 / 0.648 | 0.832 / 0.665 |
| vest | 0.990 / 0.915 | 0.987 / 0.912 |
| no_vest | 0.922 / 0.723 | 0.930 / 0.715 |

### no_helmet and no_vest errors

**V3@960**
- no_helmet: 63 missed (predicted there instead: {'none': 52, 'helmet': 9, 'person': 2}), 23 false (label at that place: {'background': 21, 'helmet': 2})
- no_vest: 36 missed (predicted there instead: {'none': 32, 'vest': 3, 'person': 1}), 8 false (label at that place: {'background': 4, 'person': 2, 'vest': 2})

**V4@960**
- no_helmet: 60 missed (predicted there instead: {'none': 52, 'helmet': 6, 'person': 2}), 24 false (label at that place: {'background': 18, 'helmet': 6})
- no_vest: 37 missed (predicted there instead: {'none': 30, 'vest': 4, 'person': 3}), 7 false (label at that place: {'vest': 5, 'background': 1, 'person': 1})

## Per-person status (`people()`)

The same rule is applied to the labels and to the predictions, then compared per labelled person.

| Model | Helmet: missing caught | Missing → seen | Seen → missing | Vest: missing caught | Missing → seen | Seen → missing |
|---|---:|---:|---:|---:|---:|---:|
| V3@960 | 66.9% (169) | 11 | 3 | 74.4% (121) | 3 | 2 |
| V4@960 | 67.5% (169) | 7 | 6 | 69.4% (121) | 4 | 4 |

Error samples: [v3_v4_ppe_v3_960_missed_no_helmet](errors/v3_v4_ppe_v3_960_missed_no_helmet.jpg), [v3_v4_ppe_v3_960_missed_no_vest](errors/v3_v4_ppe_v3_960_missed_no_vest.jpg), [v3_v4_ppe_v3_960_false_no_helmet](errors/v3_v4_ppe_v3_960_false_no_helmet.jpg), [v3_v4_ppe_v3_960_false_no_vest](errors/v3_v4_ppe_v3_960_false_no_vest.jpg), [v3_v4_ppe_v4_960_missed_no_helmet](errors/v3_v4_ppe_v4_960_missed_no_helmet.jpg), [v3_v4_ppe_v4_960_missed_no_vest](errors/v3_v4_ppe_v4_960_missed_no_vest.jpg), [v3_v4_ppe_v4_960_false_no_helmet](errors/v3_v4_ppe_v4_960_false_no_helmet.jpg), [v3_v4_ppe_v4_960_false_no_vest](errors/v3_v4_ppe_v4_960_false_no_vest.jpg)
