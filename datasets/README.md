# Datasets

The training data is **not** part of this repository: the raw sources total about 27 GB and each has its own licence. This folder keeps the notes, counts and checksums of every dataset version, so each package can be rebuilt and verified locally.

| Version | Training / validation images | Sources | Notes |
|---|---:|---|---|
| V1 | 800 / 200 | Construction-PPE | Built by [notebooks/04](../notebooks/04_dataset_preparation.ipynb) |
| V2.1 | 1,419 / 200 | + SHEL5K | [ppe_v2/evren_v2_1](ppe_v2/evren_v2_1/README.md) |
| V3 | 2,351 / 200 | + SH17 | [v3](v3/README.md) |
| V4 | 3,637 / 200 | + 1,286 SH17 workplace photos | [v4](v4/README.md) — used for the app's model |

All versions share the same 200 Construction-PPE validation images and the five classes `person`, `helmet`, `no_helmet`, `vest`, `no_vest`.

![Class balance across dataset versions](class_balance.png)

## Rebuilding

Download the sources into `Datas/`:

| Folder | Source | Licence |
|---|---|---|
| `Datas/Construction-PPE` | [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) | CC BY 4.0 |
| `Datas/SHEL5K` | [SHEL5K v4](https://doi.org/10.17632/9rcv8mm682.4) | CC BY 4.0 |
| `Datas/SH17` | [SH17](https://github.com/ahmadmughees/SH17dataset) | CC BY-NC-SA 4.0 |

Then run the notebooks and the `saha.data`, `saha.release`, `saha.v3*` and `saha.v4*` modules as described in each version's notes. Packages that include SH17 are for non-commercial use only.
