# Dataset V3 (Construction-PPE + SHEL5K + SH17)

Five-class package `baret_ve_yelek_tespiti_v3_5sinif.zip`: 2,551 images (2,351 training, 200 validation), 14,502 boxes, 8 intentional background images. Training images: 797 Construction-PPE, 950 SHEL5K and 604 SH17 (from 122 photographers). The 200 validation images are the Construction-PPE set used since V1. All V2.1 images and label files were kept byte for byte.

| Class | V2.1 train | V3 train | V3 validation |
|---|---:|---:|---:|
| 0 · person | 3,241 | 4,391 | 481 |
| 1 · helmet | 2,196 | 2,822 | 294 |
| 2 · no_helmet | 999 | 1,523 | 179 |
| 3 · vest | 1,724 | 1,811 | 340 |
| 4 · no_vest | 1,468 | 2,531 | 130 |
| Images | 1,419 | 2,351 | 200 |

## Label origin

- SH17 photographer groups and near-identical scenes were kept in one split; SH17 validation and test groups never entered training. Extra similarity scans covered crops, horizontal flips and other groups. SH17 photos were converted to JPEG with at most 1,280 px on the long side.
- SH17's head label also covers helmeted heads. Person, head and hard-hat boxes were paired; a visible head without a matching hard hat became a `no_helmet` candidate. 1,700 of 2,400 candidates were screened on thumbnails and 616 selected (12 later removed by the similarity check). From SHEL5K, 1,000 more thumbnails were screened and 328 frames selected.
- Vests in 51 new SH17 frames come straight from the source; 273 frames use pilot-model proposals and 280 frames torso boxes derived from head and person sizes. The 328 new SHEL5K frames also use approximate torso boxes. These labels are for training only and had no independent human review.

## Auxiliary three-class package

`kisi_baret_yelek_v3_3sinif.zip` (in the local `ek/` folder) holds person, helmet and vest boxes only: 7,398 training and 635 validation images from SH17 and Construction-PPE. **Never mix it with the main package:** they share photos, and class 2 means `no_helmet` in one and `vest` in the other.

Counts and checksums: [report.json](report.json) · [loader_check.json](loader_check.json) · verification notebook: [07_v3_check](../../notebooks/07_v3_check.ipynb)
