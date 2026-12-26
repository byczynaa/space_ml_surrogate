# Space ML Surrogate — Orbital Dynamics Data Pipeline & Surrogate Modeling (WIP)

Work-in-progress research project exploring machine learning surrogates for Low Earth Orbit (LEO) satellite trajectory and orbital-element forecasting using Space-Track orbital datasets (e.g., Starlink ephemerides).

## Current Status & Architecture

- **Data Ingestion (`data/raw/orbits/import_orbits_data.py`)**: Space-Track orbital data retrieval script (see [Space-Track API docs](https://www.space-track.org/documentation#howto)).
- **Cleaning & PyTorch Sequence Pipeline (`src/cleaning_lady.py`)**:
  - Automatic header detection and numeric coercion for Excel orbital element exports (`EPOCH`, `Inc`, `Ecc`, `SMa`).
  - Physical consistency filtering (`0 <= Inc <= 180°`, `0 <= Ecc <= 1`, `6500 <= SMa <= 7500 km`).
  - Elapsed-time conversion, feature standardization (`StandardScaler`), sliding-window `(context, next_step)` generation, and a PyTorch `EntriesDataset`.
- **Planned Modules (In Progress)**:
  - `src/physics.py`: Orbital mechanics baseline & physical residual checks.
  - `src/sampling.py`: Trajectory sampling & train/val splitting utilities.
  - `src/models.py`: Sequence / surrogate architectures in PyTorch.

## Repository Structure

```text
space_ml_surrogate/
├── src/
│   ├── cleaning_lady.py    # Orbital dataset cleaning, physical filtering & PyTorch Dataset
│   ├── physics.py          # (WIP) Orbital mechanics & physical constraints
│   ├── sampling.py         # (WIP) Sampling & split utilities
│   └── models.py           # (WIP) PyTorch surrogate architectures
├── data/
│   └── raw/
│       ├── orbits/         # Space-Track retrieval script & raw orbital tables
│       └── launches/       # Launch dataset utilities
├── notebooks/              # Exploratory analysis notebooks
├── requirements.txt        # Python dependencies
└── README.md
```

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Fetch Orbital Data (Space-Track)

Configure your local credentials in `data/raw/orbits/SLTrack.ini` (gitignored — never commit credentials), then run:

```bash
python3 data/raw/orbits/import_orbits_data.py
```

### 3. Inspect / Preprocess Orbital Sequences

```python
from src.cleaning_lady import read_file, meal_prep, cook_entries, EntriesDataset

df = read_file("data/raw/orbits/starlink.xlsx")
tensor, scaler = meal_prep(df)
X, y = cook_entries(tensor, window_size=10)
dataset = EntriesDataset(X, y)
```
