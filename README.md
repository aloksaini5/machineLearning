# Census Income Prediction API

A random forest that predicts whether a person earns more than $50K a year from US census data. It is
served with FastAPI, tested with pytest, linted with flake8, checked by GitHub Actions on every push, and
deployed to Render automatically once those checks pass.

- **Repository platform:** GitHub
- **Repository URL:** https://github.com/aloksaini5/machineLearning
- **CI runs (GitHub Actions):** https://github.com/aloksaini5/machineLearning/actions/workflows/ci.yml
- **Live API (Render):** https://census-income-api-8k0m.onrender.com (docs: https://census-income-api-8k0m.onrender.com/docs)

The free Render instance sleeps when idle, so the first request can take up to a minute.

## Project structure

```
.
├── main.py                     # FastAPI app: GET / and POST /predict
├── live_post.py                # POSTs one record to the live API, prints result + status code
├── sanitycheck.py              # Udacity helper that checks the API tests
├── model_card.md               # Model card
├── slice_output.txt            # Test metrics for every value of every categorical feature
├── render.yaml                 # Render service definition (deploys after CI passes)
├── .github/workflows/ci.yml    # GitHub Actions: flake8 + pytest on Python 3.12
├── data/
│   ├── census.csv              # Raw data (UCI Adult / Census Income)
│   └── census_clean.csv        # Same data with the stray spaces removed
├── model/                      # model.pkl, encoder.pkl, lb.pkl (trained artifacts)
├── screenshots/                # Rubric screenshots
├── starter/
│   ├── clean_data.py           # Removes the spaces from census.csv
│   ├── train_model.py          # Trains, evaluates and saves the model, writes slice_output.txt
│   └── ml/
│       ├── data.py             # process_data: one-hot encoding + label binarizing
│       └── model.py            # train / inference / metrics / save / load / slice metrics
└── tests/
    ├── test_model.py           # 7 unit tests for the data and model code
    └── test_api.py             # 4 API tests (GET, POST >50K, POST <=50K, invalid body)
```

## Setup

Python 3.12 is used for development, CI and deployment. Run everything from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Data, training and slices

```bash
python -m starter.clean_data       # data/census.csv -> data/census_clean.csv (spaces removed)
python -m starter.train_model      # trains, prints test metrics, saves model/, writes slice_output.txt
```

The training script splits the data 80/20 (stratified by `salary`), fits a `RandomForestClassifier`, and
saves `model/model.pkl`, `model/encoder.pkl` and `model/lb.pkl`. Test set performance: precision 0.8009,
recall 0.5874, F1 0.6777. See [model_card.md](model_card.md) for details.

`.gitignore` excludes `*.pkl` on purpose, so commit the three artifacts explicitly:

```bash
git add -f model/model.pkl model/encoder.pkl model/lb.pkl
```

## API

```bash
uvicorn main:app --reload
```

- `GET /` returns `{"message": "Welcome to the Census Income Prediction API!"}`.
- `POST /predict` takes one census record and returns `{"prediction": ">50K"}` or `{"prediction": "<=50K"}`.
  The request body uses the dataset's original column names (`education-num`, `marital-status`, ...),
  mapped to Python names with Pydantic field aliases. Example values appear in the docs at `/docs`.

## Tests and lint

```bash
pytest -v                               # 11 tests
flake8 .
python sanitycheck.py                   # enter: tests/test_api.py
```

## CI/CD

- **CI:** `.github/workflows/ci.yml` runs flake8 and pytest on Python 3.12 for every push and pull request
  to `main`/`master`.
- **CD:** Render deploys the `main` branch with **Auto-Deploy: After CI Checks Pass** (`autoDeployTrigger:
  checksPass` in `render.yaml`), so only code that passed flake8 and pytest is deployed. No credentials are
  stored in the repository.
- **Protected branch:** `main` has branch protection that requires the **test** status check to pass.

Query the deployed API (defaults to the live Render URL):

```bash
python live_post.py
```

```
POST https://census-income-api-8k0m.onrender.com/predict
Status code: 200
Inference result: {'prediction': '>50K'}
```

## Screenshots

`screenshots/` holds `continuous_integration.png`, `example.png`, `continuous_deployment.png`,
`live_get.png` and `live_post.png`. `.gitignore` excludes images there, so add each one explicitly with
`git add -f screenshots/<name>.png`.
