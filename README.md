# Predicting hotel booking cancellations (ML course project, M1 and M2)

Group project for the Machine Learning course (1st year MEI/MEB, Coimbra Engineering Academy, 2026/27).

## Task

Binary classification of `is_canceled` on the Hotel Booking Demand dataset: given the information available before arrival, predict whether a booking will be cancelled. Milestone 1 (M1) prepares the data. Milestone 2 (M2) trains and evaluates supervised models and tests clustering as a preprocessing step.

## Dataset

Hotel Booking Demand, 119,390 rows and 32 columns (city hotel and resort hotel, arrivals 2015-2017).

Antonio, N., de Almeida, A. and Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41-49. https://doi.org/10.1016/j.dib.2018.11.126

Downloaded from https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand. Licensed CC BY 4.0.

## Team and parts (M1)

| Part | Member | Content |
|------|--------|---------|
| 1 | Petar Car | Dataset description, EDA, train/test split |
| 2 | Karlo Vlašić | Cleaning, feature engineering |
| 3 | Jakub Cerny | Pipelines, encoding, saving for M2 |

## Folder structure

```
data/raw/          original data (hotel_bookings.csv), never modified
data/interim/      train/test after split and cleaning (generated, not committed)
data/processed/    prepared arrays and fitted pipeline for M2 (generated, not committed)
notebooks/         m1_data_preparation.ipynb
src/               reusable Python code for M2
report/figures/    PNG figures saved by the notebook (prefix p1_, p2_, p3_)
slides/            presentation files
docs/              assignment texts
```

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/m1_data_preparation.ipynb
```

In Jupyter, use Restart & Run All. The notebook creates `data/interim/` and `data/processed/` and saves the figures to `report/figures/`.
