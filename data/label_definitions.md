# Label definitions

## Classification (satellite pixel-month domain)

Three empirical classes from **log10(chlor_a)** quantiles computed on the
**training period only** (train years 2015-2020,
Nigerian coastal domain), applied unchanged to validation and test years
(2023-2025) to prevent leakage:

| Class | Label | Threshold (log10 chlor_a) | Threshold (chlor_a, mg m-3) |
|---|---|---|---|
| 0 | Clear (oligotrophic-like) | < 0.177 | < 0.177 |
| 1 | Moderate (mesotrophic-like) | 0.177 – 0.270 | 0.177 – 0.270 |
| 2 | Turbid (eutrophic/plume-like) | > 0.270 | > 0.270 |

## Regression target

log10(chlor_a) predicted from band ratios, absorption, SST, geometry and
season features.

## In-situ dataset labels (notebooks 02/03, separate task)

Potability (0/1) from the Kaggle "Water Quality (Potability)" dataset
(Kadiwal 2021, Kaggle, adityakadiwal/water-potability; mirror
Sarthak-1408/Water-Potability on GitHub). Class balance: 1,998 safe /
1,278 unsafe out of 3,276 samples (61/39).

NOTE (demo mode): monthly fields are deterministic synthetic fields over
the West African domain encoding the Niger Delta and Senegal plumes, the
Guinea Current coastal band, and Gulf of Guinea SST seasonality. They are
labelled synthetic in every figure and are for pipeline demonstration only.
