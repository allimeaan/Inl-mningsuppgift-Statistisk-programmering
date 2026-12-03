# Predicting hotel cancellations at booking time

> *"The moment a booking comes in, can you tell me how likely it is to be cancelled — so I can resell that room
> in advance instead of watching it stand empty?"* — the revenue manager at "Hotel Atlântico"

## The business problem

**37 % of all bookings at the two hotels are cancelled.** Cancellations that come too late leave rooms empty that the
hotel has already paid to run. On the cancelled bookings in this dataset sits about **EUR 7.7 M of room revenue a year**.

**How ML helps:** a classification model scores every new booking with a probability of cancellation, using only what
is known when the booking is made. The hotel puts the riskiest rooms back on sale (controlled overbooking). That
helps when the guest really cancels, and costs money when the guest shows up and has to be moved to another hotel
("walked"). The project picks the cut-off that earns the most money once those costs are paid.

## Results (test set = arrivals Jan–Aug 2017, never used for training or choices)

| | |
|---|---|
| Model | Logistic regression (best on validation, ahead of random forest and tuned gradient boosting) |
| ROC-AUC / PR-AUC | **0.821 / 0.792** (baseline "nobody cancels": 0.50 / 0.39) |
| Precision of flagged bookings | **81.8 %** of flagged bookings really cancel |
| Recall | 51 % of all cancellations caught in advance |
| Net extra profit, 8 months | **≈ EUR 1.1 M** for the two hotels, after paying for every walked guest (assumptions in notebook 03) |

## How it is built

| Notebook | What it does | Checkpoint it saves |
|---|---|---|
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Story, EDA, **leakage audit** (proves which columns leak), cleaning, time-based split | `data/processed/train.csv`, `valid.csv`, `test.csv` |
| [`02_train.ipynb`](notebooks/02_train.ipynb) | Baseline vs logistic regression vs random forest vs gradient boosting, tuning, model choice, leakage demo | `models/cancellation_model.joblib`, `data/processed/valid_predictions.csv` |
| [`03_evaluate.ipynb`](notebooks/03_evaluate.ipynb) | Test metrics, calibration, **profit-based threshold**, confusion matrix, feature importance, conclusion | figures in `reports/figures/` |

Notebooks are saved with their outputs, so they can be read on GitHub without running anything.

### Key choices (and why)
- **No data leakage.** Columns not known at booking time are removed: `reservation_status(_date)` (the answer itself),
  `assigned_room_type` (set at check-in), `booking_changes`, `days_in_waiting_list`, `country` (often confirmed at
  check-in) and `required_car_parking_spaces` (not one booking with a parking space was ever cancelled, so it is
  recorded on arrival). Notebook 02 shows how they inflate the score (up to ROC-AUC 1.0) if left in.
- **Time-based split** (train Jul 2015–Jun 2016, validation Jul–Dec 2016, test 2017) instead of a random split: the model
  is tested on the future, and the ~32 000 duplicate group bookings cannot leak between sets.
- **All learned preprocessing inside a scikit-learn `Pipeline`**, fitted on training data only.
- **Metrics:** ROC-AUC for model choice (ranking quality, threshold-free), PR-AUC because cancellations are the
  minority class, and **euros** for the decision threshold. Accuracy is shown only to prove why it is misleading here.
- **Model choice rule set before looking:** best validation ROC-AUC, simpler model if within 0.005.
- **Test set opened once**, in notebook 03.

### VG scope (marked "(VG)" in the notebooks)
- Hyperparameter tuning with time-ordered cross-validation (`TimeSeriesSplit`) — 02
- Leakage demonstration: the same model with the leaky columns put back — 02
- Decision threshold chosen by maximising profit on validation, then applied to test — 03
- Permutation importance on test and a calibration check — 03

## How to run

Needs Python 3.11 or newer. From the project folder:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

Then open the notebooks and run them **in order** (01 → 02 → 03), each with *Run All*:

```bash
jupyter notebook notebooks/
```

Or run all three from the terminal (about 1 minute):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_train.ipynb notebooks/03_evaluate.ipynb
```

The dataset is included in `data/raw/hotel_bookings.csv`, so no Kaggle account is needed. Everything uses a fixed
`random_state`, so results are reproducible.

## Data

[Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) on Kaggle — 119 390 bookings
from a city hotel and a resort hotel in Portugal, arrivals July 2015 – August 2017.
Original source: Nuno Antonio, Ana de Almeida, Luis Nunes (2019), *Hotel booking demand datasets*, Data in Brief 22,
41–49. Licence: CC BY 4.0. "Hotel Atlântico" is a made-up name for the story.

## Project layout

```
data/raw/hotel_bookings.csv   the Kaggle dataset
notebooks/                    01_eda, 02_train, 03_evaluate
reports/figures/              charts saved by the notebooks
reports/validation_results.csv
requirements.txt
```
