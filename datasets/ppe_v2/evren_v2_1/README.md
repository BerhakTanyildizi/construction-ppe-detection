# Dataset V2.1 (Construction-PPE + SHEL5K)

Five-class package `saha_ppe_v2.zip`: 1,419 training and 200 validation images, 11,052 boxes. It contains no SH17 data and became the base of V3. It was never trained on its own.

| Id | Class | V1 train | V2.1 train | Frames in V2.1 train | V2.1 validation |
|---|---|---:|---:|---:|---:|
| 0 | person | 1,962 | 3,241 | 1,410 | 481 |
| 1 | helmet | 1,282 | 2,196 | 1,174 | 294 |
| 2 | no_helmet | 634 | 999 | 424 | 179 |
| 3 | vest | 1,476 | 1,724 | 804 | 340 |
| 4 | no_vest | 437 | 1,468 | 773 | 130 |

## Label origin

- **Construction-PPE:** 797 training and 200 validation images kept unchanged. The validation files are byte-identical to the local V1 set.
- **SHEL5K:** 622 training images. Mirrored edges were detected and cropped and the boxes converted. Person labels became `person`, helmet boxes `helmet` and bare-head boxes `no_helmet`; a whole-person box is never used as a bare head.
- **SHEL5K vests:** SHEL5K has no vest labels. In 568 frames, 249 vest and 749 no-vest boxes come from pilot-model proposals with visual screening. In 54 more frames, 284 no-vest boxes were estimated from person and head positions.
- The extra labels were screened on thumbnails and had no independent human review. They are used for training only.

A separate helmet package `saha_baret_3sinif.zip` (4,426 training, 629 validation images, first three classes) contains all images of the main package. Never merge the two.

## Checks

14,099 source records were screened; source, SHA-256, group, split and the reason for inclusion are stored in the local inventory. 18 SH17 records with a wrong file extension and 2 with out-of-bounds boxes were excluded. 72 scene links were checked; 3 Construction-PPE and 22 SHEL5K training images that shared a scene with validation or test were removed. Image/label pairs, box bounds, class order, duplicate rows, exact copies and splits were verified in each ZIP, and both archives load with the Ultralytics `YOLODataset`.

Counts and checksums: [report.json](report.json) · [loader_check.json](loader_check.json)
