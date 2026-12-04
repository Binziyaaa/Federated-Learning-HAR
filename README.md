# Federated Learning-Based Human Activity Recognition
### for Smart Ambient Assisted Living Environments

B.E. Major Project — 1D CNN + FedAvg (Flower) on the UCI HAR dataset, comparing
Centralized training against Federated Learning under IID and Non-IID
(label-skew) client data distributions.

---

## 1. Project Structure

```
federated_har/
├── data/UCI_HAR/              # place the raw UCI HAR dataset here (see below)
├── src/
│   ├── data_loader.py         # load raw Inertial Signals + labels + subjects
│   ├── preprocessing.py       # normalization, encoding, train/test splitting
│   ├── model.py                # shared 1D CNN architecture
│   ├── partition.py            # IID / Non-IID (Dirichlet) client partitioning
│   ├── client.py               # Flower NumPyClient wrapper
│   ├── server.py               # FedAvg strategy + simulation runner
│   ├── evaluation.py           # confusion matrices, reports, comparison plots
│   └── utils.py                # seeding, path helpers, run-config logging
├── experiments/
│   ├── centralized.py          # baseline: single CNN on pooled data
│   ├── federated_iid.py        # 5 clients, IID partitioning, FedAvg
│   ├── federated_non_iid.py    # 5 clients, Non-IID (label-skew), FedAvg
│   └── compare_all.py          # generates the final 3-way comparison chart
├── models/                     # saved .keras models
├── results/                    # metrics, plots, per-round/per-client histories
├── app.py                      # Streamlit results dashboard
└── requirements.txt
```

## 2. Setup (macOS, zsh)

```zsh
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Dataset

Download **"Human Activity Recognition Using Smartphones Data Set"** from the
UCI Machine Learning Repository, unzip it, and copy the contents of the
extracted `UCI HAR Dataset/` folder into `data/UCI_HAR/` so you have:

```
data/UCI_HAR/
├── train/  (X_train.txt, y_train.txt, subject_train.txt, Inertial Signals/)
├── test/   (X_test.txt,  y_test.txt,  subject_test.txt,  Inertial Signals/)
├── features.txt
└── activity_labels.txt
```

Verify it loaded correctly:

```zsh
python3 src/data_loader.py
```

## 4. Running the Experiments

Run in order — each is independent but `compare_all.py` needs all three to
have completed at least once:

```zsh
python3 -m experiments.centralized
python3 -m experiments.federated_iid
python3 -m experiments.federated_non_iid
python3 -m experiments.compare_all
```

Each experiment writes its metrics, confusion matrix, training/round curves,
and per-client accuracy breakdowns into `results/<experiment_name>/`.

## 5. Dashboard

```zsh
streamlit run app.py
```

Opens a browser dashboard with the 3-way accuracy comparison, per-class
metrics, confusion matrices, client data-distribution charts, and
per-client accuracy-vs-round curves for both federated experiments.

## 6. Key Design Notes (viva talking points)

- **Raw signals, not engineered features**: we use the 9-channel raw
  `Inertial Signals/` time series (128 timesteps) rather than the
  pre-computed 561-feature vectors, so the 1D CNN learns its own
  representations end-to-end.
- **Full-dataset partitioning**: the combined train+test pool (minus a
  held-out global test set) is split across all 5 clients, so each client
  simulates a real device holding its own private slice of data — and is
  evaluated on its own local test split, not just an aggregate metric.
- **IID vs Non-IID**: IID partitioning stratifies each class evenly across
  clients; Non-IID uses a Dirichlet(α) draw per class (α=0.3 by default) to
  create realistic label skew, mimicking that a real user's phone captures
  a biased mix of activities.
- **FedAvg**: clients never share raw data — only model weights, aggregated
  as an example-count-weighted average across communication rounds.
- **No hardcoded metrics**: every number in `results/` is computed directly
  from model training/evaluation at run time.
