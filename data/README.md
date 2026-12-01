# Data

## Consumption volumes (not included)

The monthly consumption volumes of Tangier (2008–2025) belong to the water distribution operator and were provided under a written agreement. They cannot be shared here and may be requested from the operator, subject to its permission.

The code expects a tab-separated file named `Tanger_Master_Dataset_Final.txt` in the main folder, with one row per month and the columns of `public_inputs_2008_2025.csv` plus:

| Column | Meaning |
| --- | --- |
| `water_consumption` | Volume recorded in the month, m³ (second column, after `date`) |

## `public_inputs_2008_2025.csv`

All the other inputs, 216 months from January 2008 to December 2025.

| Column | Meaning | Source |
| --- | --- | --- |
| `date` | Month, YYYY-MM | – |
| `n_days` | Days in the month | – |
| `pop_prefecture`, `pop_tanger_commune` | Population, prefecture and commune | Haut-Commissariat au Plan |
| `ramadan_share` | Share of the month's days in Ramadan | Islamic calendar |
| `eid_fitr`, `eid_adha`, `eid_adha_sacrifice` | Eid in the month (1/0); sacrifice performed (1/0) | Islamic calendar, official announcements |
| `*_lag1` | Same variables one month earlier | – |
| `weather_*`, `t2m`, `t2m_max`, `t2m_min`, `hot_days` | Monthly weather | NASA POWER |

Event variables (COVID-19 lockdown, drought restrictions, Marhaba) are in `../shock_features_monthly_2008_2025.csv`.

## `example_synthetic_dataset.txt`

**Synthetic data, not the Tangier consumption.** The consumption column was generated from the public population series, a sine-wave season, a Ramadan term and random noise (about 360 litres per inhabitant per day). It lets anyone check that the code runs; results obtained with it have no meaning.
