# URL-only phishing detection

CSCI 467 final project — Advay Iyer and Rishi Jain, Fall 2026.

We compare numerical and character-based phishing classifiers on URLs from held-out domain groups. The development-selected hybrid model makes **135 test errors**, compared with **179** for character TF-IDF. Removing HTTP/HTTPS information substantially lowers performance.

[Read the final report](report/main.pdf) · [Experiment details](docs/REPRODUCIBILITY.md)

## Setup

Use Python 3.12 and run these commands from the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\python` instead. Neural training supports CPU or Apple MPS; the recorded runs used MPS.

## Check the saved results

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s baseline_source/tests -v
.venv/bin/python verify_results.py
.venv/bin/python verify_slices.py
.venv/bin/python verify_cpu_inference.py
```

These checks use the saved outputs; they do not retrain models or select new test thresholds.

## Reproduce the study

Choose a new directory outside this repository:

```bash
.venv/bin/python reproduce.py ../phishing_reproduction --device auto --compile-pdf
```

Omit `--compile-pdf` if Tectonic is not installed. The runner retrains the baselines and neural models, selects settings on development data, freezes them, evaluates test, and rebuilds report tables. GPU retraining can produce small numerical differences; the narrative describes the recorded run.

To rebuild just the report tables and PDF:

```bash
.venv/bin/python report/build_assets.py
cd report
tectonic main.tex
```

## Score URLs

Provide a CSV with a `canonical_url` column and optional `record_id`:

```bash
.venv/bin/python score_urls.py input.csv scores.csv --model hybrid --operating-point f1
```

Prediction runs offline on CPU. Inputs must already be canonical URL strings.

## Project files

- `neural.py`, `train_neural.py`: CNN and hybrid architecture and training.
- `baseline_source/`, `classical_extensions.py`: classical models and split comparison.
- `evaluate_final.py`, `verify_*.py`: frozen evaluation and result checks.
- `data/`, `baselines/`, `outputs/`: prepared data, fitted models, search records and scores.
- `report/`: LaTeX source, tables, figure, bibliography and PDF.

## Data and acknowledgement

Data: [PhiUSIIL, Prasad and Chandra (2024)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We use the supplied prepared export with canonical URLs, duplicate/conflict removal, remapped labels and fixed domain-group splits. The original cleaning script was not provided; reproduction starts from this export.

The report includes an AI assistance disclosure covering coding, experiment and writing support.
