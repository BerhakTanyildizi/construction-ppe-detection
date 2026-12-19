# V1 comparison

The same 443 validation images (SHEL5K validation, never used for training in any package; labelled for person, helmet and no_helmet only). Device `0`, batch 1. mAP with Ultralytics defaults (conf 0.001, IoU 0.7). Operating point: confidence 0.35, matching IoU ≥ 0.5. This set comes from a single source and is no substitute for an independent field test.

## Overall (Ultralytics)

| Model | imgsz | mAP@50 | mAP@50–95 | Precision | Recall | Latency (median) |
|---|---:|---:|---:|---:|---:|---:|
| V1 | 640 | 0.611 | 0.304 | 0.794 | 0.563 | 5.8 ms |

## Per class (Ultralytics)

| Class | V1@640 P / R / mAP50 |
|---|---:|
| person | 0.838 / 0.491 / 0.615 |
| helmet | 0.890 / 0.553 / 0.628 |
| no_helmet | 0.654 / 0.644 / 0.590 |
| vest | — |
| no_vest | — |

## At the app threshold (conf 0.35)

| Class | V1@640 P / R |
|---|---:|
| person | 0.949 / 0.428 |
| helmet | 0.955 / 0.493 |
| no_helmet | 0.783 / 0.569 |

### no_helmet and no_vest errors

**V1@640**
- no_helmet: 194 missed (predicted there instead: {'none': 193, 'helmet': 1}), 71 false (label at that place: {'background': 37, 'helmet': 33, 'person': 1})

## Per-person status (`people()`)

The same rule is applied to the labels and to the predictions, then compared per labelled person.

| Model | Helmet: missing caught | Missing → seen | Seen → missing | Vest: missing caught | Missing → seen | Seen → missing |
|---|---:|---:|---:|---:|---:|---:|
| V1@640 | 34.4% (299) | 2 | 33 | 0.0% (0) | 0 | 0 |

Error samples: [v1_shel_v1_640_missed_no_helmet](errors/v1_shel_v1_640_missed_no_helmet.jpg), [v1_shel_v1_640_false_no_helmet](errors/v1_shel_v1_640_false_no_helmet.jpg)
