# Freight Rate Prediction Challenge

Predict the price (`posted_rate`) of a truckload from its lane, equipment, weight and date.

Approach, validation and results: `docs/REPORT.pdf`.

## Layout

```
data/                        input CSVs from the assessment
docs/                        REPORT.md and REPORT.pdf
scorer_results/              candidate_december.png (made by score.py)
train.py                     clean, validate, train, predict (the whole solution)
score.py                     provided scorer (unchanged)
requirements.txt             exact library versions
validation_predictions.csv   submission: load_id,predicted_rate
```

`data/` must contain `train_test.csv`, `validation.csv`, `validation_predictions_template.csv` and `december_chart_inputs.csv`.

## Reproduce

Requires Python 3.13. Use a fresh virtual environment so the exact versions in `requirements.txt` are used:

```bash
python3.13 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python train.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Expected output (about one minute in total):

```
Holdout Sep-Oct MAE: all rows $99.27, normal rates $43.28
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
Created chart: scorer_results/candidate_december.png
```

What each step does:

- `train.py` trains on January-August, prints the September-October holdout error, then refits on all of January-October. It then writes `validation_predictions.csv` and fills the `predicted_rate` column of `data/december_chart_inputs.csv` in place.
- `score.py` checks both files and draws `scorer_results/candidate_december.png`.

The model uses `random_state=0`, so repeated runs give byte-identical files. Running it again simply overwrites the outputs.

Other library versions or builds (for example pandas 3) can shift predictions by a few dollars. Use the pinned versions to match the submitted file exactly.

## Rebuild the report PDF (optional)

Needs `pandoc` and a LaTeX engine (`xelatex`):

```bash
cd docs && pandoc REPORT.md -o REPORT.pdf --pdf-engine=xelatex
```
