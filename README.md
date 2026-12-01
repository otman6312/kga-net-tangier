# KGA-Net: monthly urban water demand in Tangier, Morocco

Code and results for the article:

> Ben Khajou, O., El Amrani, H., El Mhouti, A. Can local knowledge beat foundation models? A knowledge-guided interpretable model for monthly urban water demand in Tangier, Morocco. Submitted to *Environmental Modelling & Software*.

KGA-Net is a knowledge-guided additive network with 24 interpretable parameters (27 with level shifts). It is compared with seasonal naive, SARIMA(1,0,1)(0,1,1)12, XGBoost, LightGBM, a generalized additive model (GAM), and three time-series foundation models (Chronos-2, TimesFM 2.5, Moirai 2.0). Forecasts are rolling-origin, 12 months ahead, with Diebold–Mariano tests.

## Contents

| Path | What it is |
| --- | --- |
| `kga_net.py` | KGA-Net, SARIMA, seasonal naive, KGA-Net + SARIMA average, ablation and stability checks |
| `benchmarks_ml.py` | XGBoost, LightGBM, GAM and SHAP values of XGBoost |
| `foundation_models_tangier.ipynb` | Chronos-2, TimesFM 2.5 and Moirai 2.0, for Google Colab with a GPU |
| `make_figures.py` | Figures 1, 3, 4 and 5 of the article |
| `RUN_ALL.bat` | Windows: runs every KGA-Net configuration, the benchmarks and the figures |
| `shock_features_monthly_2008_2025.csv` | COVID-19, drought-restriction and Marhaba event variables (public) |
| `data/public_inputs_2008_2025.csv` | Population, weather and calendar inputs, 2008–2025 (public sources) |
| `data/example_synthetic_dataset.txt` | **Synthetic** consumption series, only to test that the code runs |
| `results/` | Results reported in the article (see below) |
| `figures/` | Figures of the article and descriptive statistics |

## Data

The monthly consumption volumes were provided by the water distribution operator of Tangier under a written agreement. **They are not included in this repository** and may be requested from the operator, subject to its permission. See `data/README.md` for the expected file format.

All other inputs are public and included: population (Haut-Commissariat au Plan), weather (NASA POWER), the Islamic calendar, and event variables.

For the same reason, the forecast files in `results/` contain the forecasts of every model but not the recorded volumes, nor the seasonal naive forecast (which equals the volume recorded 12 months earlier).

## Installation

Python 3 with:

```
pip install -r requirements.txt
```

The notebook installs the foundation-model packages itself in Colab (chronos-forecasting, timesfm, uni2ts 2.0.0 and gluonts 0.14.4).

## Running

Put the consumption file `Tanger_Master_Dataset_Final.txt` (format in `data/README.md`) in this folder, then:

```
python kga_net.py --all          # every configuration of the article (Windows: double-click RUN_ALL.bat)
python benchmarks_ml.py          # XGBoost, LightGBM, GAM, SHAP
python make_figures.py           # figures
```

The two headline runs and the effects run can also be started on their own:

```
# main analysis: data 2008-2020, test 2016-2020
python kga_net.py --end 2020-12 --test-years 2016 2017 2018 2019 2020 --billing-lag 1 --seasonal-memory --season fourier3 --future-weather climatology --out kga_final_main_climatology

# extended analysis: data 2008-2025, level shifts 2021-2023, test 2024-2025
python kga_net.py --anomaly-years 2021 2022 2023 --test-years 2024 2025 --billing-lag 1 --seasonal-memory --season fourier3 --future-weather climatology --out kga_final_extended_climatology

# effects (model without seasonal memory, leave-one-year-out bands)
python kga_net.py --anomaly-years 2021 2022 2023 --test-years 2024 2025 --billing-lag 1 --season fourier3 --out kga_f3_nomemory_extended
```

To check that the code runs without the confidential data, use the synthetic file (its results have no meaning):

```
python kga_net.py --data data/example_synthetic_dataset.txt --end 2020-12 --test-years 2019 --billing-lag 1 --future-weather climatology --no-stability --out test_run
```

KGA-Net and the benchmarks run in a few minutes on a laptop. The foundation models need a GPU: upload the notebook to Google Colab with `kga_net.py`, the data file, the event file and the KGA-Net results, then run all cells.

## Results in `results/`

| Folder | Content |
| --- | --- |
| `kga_final_main_climatology/` | KGA-Net, SARIMA, KGA-Net + SARIMA, main analysis (test 2016–2020) |
| `kga_final_extended_climatology/` | Same, extended analysis (test 2024–2025) |
| `kga_f3_nomemory_extended/` | Model without seasonal memory: effects and their 90% ranges (Table 3, Figure 5) |
| `benchmarks_ml/` | XGBoost, LightGBM and GAM forecasts, metrics, Diebold–Mariano tests, SHAP shares |
| `foundation_models/` | Chronos-2, TimesFM 2.5 and Moirai 2.0 forecasts, Table 2 and Table 4 values |

Headline MAPE with climatology weather: KGA-Net 8.86% (2016–2020) and 10.28% (2024–2025); SARIMA 9.58% and 12.58%.

## Licence

MIT (see `LICENSE`). If you use this code, please cite the article and the archived version of this repository (`CITATION.cff`).

## Contact

Otman Ben Khajou, Université Abdelmalek Essaâdi, Tétouan, Morocco – otman.benkhajou@etu.uae.ac.ma
