# V1 vs V3 comparison

The same 200 validation images (Construction-PPE, `datasets/ppe_v1/images/val`). Device `0`, batch 1. mAP with Ultralytics defaults (conf 0.001, IoU 0.7). Operating point: confidence 0.35, matching IoU ≥ 0.5. This set comes from a single source and is no substitute for an independent field test.

## Overall (Ultralytics)

| Model | imgsz | mAP@50 | mAP@50–95 | Precision | Recall | Latency (median) |
|---|---:|---:|---:|---:|---:|---:|
| V1 | 640 | 0.619 | 0.393 | 0.813 | 0.569 | 10.6 ms |
| V3 | 640 | 0.793 | 0.543 | 0.920 | 0.742 | 10.2 ms |
| V1 | 960 | 0.649 | 0.365 | 0.745 | 0.586 | 14.3 ms |
| V3 | 960 | 0.857 | 0.594 | 0.921 | 0.811 | 15.0 ms |

## Per class (Ultralytics)

| Class | V1@640 P / R / mAP50 | V3@640 P / R / mAP50 | V1@960 P / R / mAP50 | V3@960 P / R / mAP50 |
|---|---:|---:|---:|---:|
| person | 0.823 / 0.836 / 0.852 | 0.946 / 0.873 / 0.926 | 0.655 / 0.859 / 0.856 | 0.934 / 0.921 / 0.954 |
| helmet | 0.848 / 0.585 / 0.586 | 0.936 / 0.762 / 0.833 | 0.788 / 0.650 / 0.669 | 0.958 / 0.837 / 0.891 |
| no_helmet | 0.793 / 0.406 / 0.405 | 0.813 / 0.559 / 0.606 | 0.758 / 0.352 / 0.433 | 0.802 / 0.637 / 0.704 |
| vest | 0.749 / 0.659 / 0.722 | 0.983 / 0.857 / 0.892 | 0.655 / 0.809 / 0.804 | 0.981 / 0.915 / 0.943 |
| no_vest | 0.854 / 0.359 / 0.532 | 0.920 / 0.662 / 0.708 | 0.871 / 0.261 / 0.483 | 0.933 / 0.744 / 0.790 |

## At the app threshold (conf 0.35)

| Class | V1@640 P / R | V3@640 P / R | V1@960 P / R | V3@960 P / R |
|---|---:|---:|---:|---:|
| person | 0.972 / 0.788 | 0.959 / 0.867 | 0.918 / 0.788 | 0.957 / 0.919 |
| helmet | 0.971 / 0.571 | 0.949 / 0.758 | 0.952 / 0.612 | 0.954 / 0.847 |
| no_helmet | 0.918 / 0.313 | 0.840 / 0.559 | 0.939 / 0.257 | 0.835 / 0.648 |
| vest | 0.948 / 0.591 | 0.990 / 0.856 | 0.915 / 0.729 | 0.990 / 0.915 |
| no_vest | 0.938 / 0.231 | 0.924 / 0.654 | 0.812 / 0.100 | 0.922 / 0.723 |

### no_helmet and no_vest errors

**V1@640**
- no_helmet: 123 missed (predicted there instead: {'none': 120, 'helmet': 1, 'person': 2}), 5 false (label at that place: {'background': 5})
- no_vest: 100 missed (predicted there instead: {'none': 92, 'person': 2, 'vest': 6}), 2 false (label at that place: {'background': 2})

**V3@640**
- no_helmet: 79 missed (predicted there instead: {'none': 69, 'helmet': 8, 'person': 2}), 19 false (label at that place: {'background': 15, 'helmet': 4})
- no_vest: 45 missed (predicted there instead: {'none': 41, 'vest': 3, 'person': 1}), 7 false (label at that place: {'vest': 4, 'background': 3})

**V1@960**
- no_helmet: 133 missed (predicted there instead: {'none': 130, 'helmet': 1, 'person': 2}), 3 false (label at that place: {'background': 3})
- no_vest: 117 missed (predicted there instead: {'none': 95, 'person': 6, 'vest': 16}), 3 false (label at that place: {'vest': 1, 'background': 2})

**V3@960**
- no_helmet: 63 missed (predicted there instead: {'none': 52, 'helmet': 9, 'person': 2}), 23 false (label at that place: {'background': 21, 'helmet': 2})
- no_vest: 36 missed (predicted there instead: {'none': 32, 'vest': 3, 'person': 1}), 8 false (label at that place: {'background': 4, 'person': 2, 'vest': 2})

## Per-person status (`people()`)

The same rule is applied to the labels and to the predictions, then compared per labelled person.

| Model | Helmet: missing caught | Missing → seen | Seen → missing | Vest: missing caught | Missing → seen | Seen → missing |
|---|---:|---:|---:|---:|---:|---:|
| V1@640 | 32.5% (169) | 1 | 0 | 17.4% (121) | 6 | 0 |
| V3@640 | 57.4% (169) | 8 | 6 | 64.5% (121) | 3 | 3 |
| V1@960 | 17.2% (169) | 1 | 1 | 9.1% (121) | 12 | 1 |
| V3@960 | 66.9% (169) | 11 | 3 | 74.4% (121) | 3 | 2 |

Error samples: [v1_640_missed_no_helmet](errors/v1_640_missed_no_helmet.jpg), [v1_640_missed_no_vest](errors/v1_640_missed_no_vest.jpg), [v1_640_false_no_helmet](errors/v1_640_false_no_helmet.jpg), [v1_640_false_no_vest](errors/v1_640_false_no_vest.jpg), [v3_640_missed_no_helmet](errors/v3_640_missed_no_helmet.jpg), [v3_640_missed_no_vest](errors/v3_640_missed_no_vest.jpg), [v3_640_false_no_helmet](errors/v3_640_false_no_helmet.jpg), [v3_640_false_no_vest](errors/v3_640_false_no_vest.jpg), [v1_960_missed_no_helmet](errors/v1_960_missed_no_helmet.jpg), [v1_960_missed_no_vest](errors/v1_960_missed_no_vest.jpg), [v1_960_false_no_helmet](errors/v1_960_false_no_helmet.jpg), [v1_960_false_no_vest](errors/v1_960_false_no_vest.jpg), [v3_960_missed_no_helmet](errors/v3_960_missed_no_helmet.jpg), [v3_960_missed_no_vest](errors/v3_960_missed_no_vest.jpg), [v3_960_false_no_helmet](errors/v3_960_false_no_helmet.jpg), [v3_960_false_no_vest](errors/v3_960_false_no_vest.jpg)
