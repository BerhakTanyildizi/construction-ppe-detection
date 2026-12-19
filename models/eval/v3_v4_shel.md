# V3 vs V4 comparison

The same 443 validation images (SHEL5K validation, never used for training in any package; labelled for person, helmet and no_helmet only). Device `0`, batch 1. mAP with Ultralytics defaults (conf 0.001, IoU 0.7). Operating point: confidence 0.35, matching IoU ≥ 0.5. This set comes from a single source and is no substitute for an independent field test.

## Overall (Ultralytics)

| Model | imgsz | mAP@50 | mAP@50–95 | Precision | Recall | Latency (median) |
|---|---:|---:|---:|---:|---:|---:|
| V3 | 960 | 0.847 | 0.533 | 0.925 | 0.779 | 9.5 ms |
| V4 | 960 | 0.819 | 0.539 | 0.933 | 0.773 | 9.6 ms |

## Per class (Ultralytics)

| Class | V3@960 P / R / mAP50 | V4@960 P / R / mAP50 |
|---|---:|---:|
| person | 0.895 / 0.771 / 0.835 | 0.908 / 0.780 / 0.820 |
| helmet | 0.954 / 0.767 / 0.839 | 0.950 / 0.768 / 0.814 |
| no_helmet | 0.925 / 0.799 / 0.866 | 0.941 / 0.771 / 0.823 |
| vest | — | — |
| no_vest | — | — |

## At the app threshold (conf 0.35)

| Class | V3@960 P / R | V4@960 P / R |
|---|---:|---:|
| person | 0.938 / 0.757 | 0.939 / 0.772 |
| helmet | 0.966 / 0.762 | 0.959 / 0.752 |
| no_helmet | 0.934 / 0.787 | 0.942 / 0.789 |

### no_helmet and no_vest errors

**V3@960**
- no_helmet: 96 missed (predicted there instead: {'none': 93, 'helmet': 3}), 25 false (label at that place: {'background': 21, 'person': 2, 'helmet': 2})

**V4@960**
- no_helmet: 95 missed (predicted there instead: {'none': 91, 'helmet': 4}), 22 false (label at that place: {'background': 17, 'person': 1, 'helmet': 4})

## Per-person status (`people()`)

The same rule is applied to the labels and to the predictions, then compared per labelled person.

| Model | Helmet: missing caught | Missing → seen | Seen → missing | Vest: missing caught | Missing → seen | Seen → missing |
|---|---:|---:|---:|---:|---:|---:|
| V3@960 | 71.6% (299) | 2 | 4 | 0.0% (0) | 0 | 0 |
| V4@960 | 73.6% (299) | 5 | 6 | 0.0% (0) | 0 | 0 |

Error samples: [v3_v4_shel_v3_960_missed_no_helmet](errors/v3_v4_shel_v3_960_missed_no_helmet.jpg), [v3_v4_shel_v3_960_false_no_helmet](errors/v3_v4_shel_v3_960_false_no_helmet.jpg), [v3_v4_shel_v4_960_missed_no_helmet](errors/v3_v4_shel_v4_960_missed_no_helmet.jpg), [v3_v4_shel_v4_960_false_no_helmet](errors/v3_v4_shel_v4_960_false_no_helmet.jpg)
