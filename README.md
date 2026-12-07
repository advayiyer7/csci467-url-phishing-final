# URL-only phishing detection — final project

CSCI 467, Fall 2026. Advay Iyer and Rishi Jain. Instructor: Robin Jia.

The final study adds character CNN and hybrid CNN/numerical models to the midterm baselines. The development-selected hybrid records test AP 0.998809 and F1 0.996609, with 5 false positives and 130 false negatives on 46,938 URLs. Removing scheme information reduces hybrid AP to 0.951589. See `report/main.pdf` for the six-page report plus references and AI disclosure.

## Repository and access

https://github.com/advayiyer7/csci467-url-phishing-final

This private repository contains the report, code, prepared dataset, saved models and experiment records. The report includes this repository link. Course staff must be granted repository access before submission; a private URL alone does not grant access. Collaborators must accept their GitHub invitations before accessing the repository.

## Install

Python 3.12 was used. Run from the extracted project directory:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s baseline_source/tests -v
```

On Windows, substitute `.venv\Scripts\python` for `.venv/bin/python`. CPU execution is supported; the recorded neural experiments used PyTorch MPS on an Apple GPU. MPS is selected automatically when available. Seeded MPS training may not be bit-identical across runs or platforms. Exact installed packages are recorded in `requirements-lock.txt`.

## Audit the supplied results without retraining

```bash
.venv/bin/python verify_results.py
.venv/bin/python verify_slices.py
.venv/bin/python verify_cpu_inference.py
.venv/bin/python report/build_assets.py
cd report
tectonic main.tex
```

The first command checks frozen source/data/model hashes, score alignment, development thresholds, saved metrics, scheme-flip invariance, and parity with the retained midterm baselines. The second regenerates every report table, the figure, and error summaries from saved results; it does not fit a model or choose test thresholds. Tectonic is a separate LaTeX compiler. Alternatively upload the LaTeX source bundle to Overleaf and compile `main.tex` using pdfLaTeX. Course template files are included unchanged.

## Reproduce all experiments in a fresh directory

This is the recommended full reproduction command. Choose a directory that does not exist, outside the supplied project directory:

```bash
.venv/bin/python -u reproduce.py ../phishing_final_reproduction --device auto --compile-pdf
```

Omit `--compile-pdf` if Tectonic is unavailable. The runner copies source and data into a fresh directory, refits all midterm baselines, transfers the selected artifacts, runs the new classical experiments and neural search, freezes choices, evaluates test once, verifies results, and regenerates report assets. It never overwrites the recorded study. A new execution is a reproduction of the fixed protocol, not a new opportunity to select settings from test outcomes. Literal numbers in the narrative describe the recorded execution; regenerated tables may differ slightly after GPU retraining and the narrative should not be assumed to update automatically.

The runner executes these stages, in this order, inside the new copy:

```bash
python baseline_source/run_team.py
# Copy five fitted joblibs and thresholds/team metrics/tuning CSVs from
# baseline_source/outputs into baselines (automated by reproduce.py).
python classical_extensions.py
python train_neural.py --device auto
python evaluate_final.py --freeze
python evaluate_final.py
python verify_results.py
python verify_slices.py
python verify_cpu_inference.py
python report/build_assets.py
```

`train_neural.py` resumes completed model summaries when used in an interrupted reproduction directory. `evaluate_final.py --freeze` refuses to replace an existing frozen selection, and evaluation refuses to replace saved final metrics. Use the fresh-directory runner for a full repeat. Do not delete the frozen gate in the supplied original results.

## Offline inference

Input CSV must contain `canonical_url` and may contain `record_id`. Predictions do not visit any URL. This interface expects already prepared canonical strings; it does not reproduce the missing original canonicalization program.

```bash
.venv/bin/python score_urls.py input.csv scores.csv --model hybrid --operating-point f1
```

Models: `cnn`, `hybrid`, `cnn_no_scheme`, `hybrid_no_scheme`. Threshold policies: `f1` and `fpr_1pct`. This CLI runs on CPU. Reloaded CPU hybrid predictions agree with MPS scores on 100 development rows to a maximum absolute difference of 4.01e-8. Scores are not calibrated live-traffic probabilities, and the low-FPR policy name refers to the development constraint.

## Protocol

- Unchanged prepared train/dev/test split: 140,813 / 46,938 / 46,938 URLs; phishing is label 1. Domain groups (registrable domains including private suffixes, or IP addresses) never overlap.
- Model weights, character vocabulary, TF-IDF vocabulary/IDF and standardization fit only on train. Development selects settings, epochs and two thresholds. Test was scored only after the model/data/code hashes and thresholds were frozen.
- CNN: 16-dimensional embeddings; three Conv1d branches of widths 3/5/7 and 32 filters each; ReLU, masked max pooling, dropout 0.2, 32-unit hidden layer, sigmoid output. Hybrid adds 12 standardized numerical features before the hidden layer.
- Adam learning rates 0.001/0.003 and prefix lengths 256/512; batch 512; at most 10 epochs, patience 2, best development AP. Four configurations per architecture at seed 467; selected setting repeated at seeds 468/469. Both choose length 512 and LR 0.003. Three probabilities are averaged. Scheme-free neural variants reuse corresponding settings and train three new models with 11 numerical features.
- 18 neural fits in total: eight search runs, four additional full-input seeds and six scheme-free runs. Development-selected primary neural system: hybrid. There is no post-test replacement by the CNN despite its slightly higher test AP.
- Numerical LR/RF and character TF-IDF reproduce the midterm grids. Scheme-free TF-IDF searches C=0.1/1 and selects 1. All classical search records are included.
- AP uses sklearn average precision, not trapezoidal PR-AUC. Thresholds maximize development F1, or recall at empirical FPR <=1%. Tied objectives prefer fewer FP, then higher threshold. All-negative point included. `score >= threshold` predicts phishing.
- Random/group comparison uses the original train+dev pool only; original test excluded. Same fixed settings, seed 467, approximately 75/25 splits. Different held-out rows mean the AP difference is not a causal estimate of leakage.
- Error inspection samples only development errors. Test slices are predeclared aggregate analyses. The paired test bootstrap resamples domain groups 300 times for the development-selected hybrid versus character TF-IDF, conditional on fitted models.

## Files

- `EXPERIMENT_PLAN.md`: protocol recorded before accepted training and test evaluation.
- `data/`: prepared canonical CSV (gzip) and supplied preparation audit.
- `baseline_source/`: reproducible numerical/text baseline code and original data layout; the offline extractor's cache is disabled, with feature definitions unchanged.
- `baselines/`: five retained baseline joblibs, original thresholds, metric and tuning records.
- `outputs/neural_search.json`, `neural_selection.json`, `*_s*.json`: full search/seed/epoch records; selected checkpoints are `.pt` files, including fitted vocabularies and scaling.
- `outputs/frozen_selection.json`: pre-test gate with hashes and frozen thresholds.
- `outputs/final_metrics.csv` and `.json`: 264 rows covering models, slices, operating points and splits; includes accuracy and all confusion counts omitted from compact report tables.
- `outputs/*_scores.csv`: 24 model/split score files with IDs and labels. `bootstrap.json`, `slice_sizes.json`, `timing.json`, `split_comparison.json`: supporting analyses.
- `outputs/dev_error_samples.csv`: 76 sampled development errors. `report_diagnostics.json`: aggregate error counts and paired development errors discussed in the report.
- `outputs/verification.json`, `neural_sanity.json`, `cpu_inference_verification.json`: verification records. GPU timing excludes character encoding and numerical extraction; TF-IDF timing includes text transformation, so timing is not directly comparable end to end.
- `report/`: editable LaTeX, bibliography, unchanged course ICML 2021 style, data-generated tables/figure, compiled PDF and build script.

## Data attribution and limits of reproduction

Prasad, Arvind and Chandra, Shalini (2024), **PhiUSIIL Phishing URL (Website)**, UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website

License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . Source paper: https://doi.org/10.1016/j.cose.2023.103545 .

The supplied adaptation canonicalizes URLs, removes two conflicting-label rows plus 1,104 further canonical duplicates, reverses raw labels to 1=phishing, and assigns domain-group splits. These operations are attributed to the supplied audit, not claimed as preprocessing performed by the UCI authors. Original 235,795 rows; retained 234,689. The original label column and canonicalization program are not included in the handoff. Therefore exact reproduction begins with this prepared export, whose hash is frozen. No webpage-derived features are used.

## AI assistance

ChatGPT/Codex assisted with implementation, debugging, experiment execution, verification, analysis, report drafting/rephrasing, structure and LaTeX formatting. Results are taken from executed runs and saved outputs. The report includes an explicit disclosure. No individual team-member contribution is inferred beyond the authorship provided by the user.

`evaluation_manifest.json` is the historical source snapshot at evaluation time. Afterwards, the inference CLI default was set to the selected hybrid and CPU threads were capped; evaluation/model code and frozen hashes are unchanged. Additional audit, report and packaging scripts were then added. `submission_manifest.json` records the delivered files. `check_parity.py` is the retained development-only padding-debug helper, not a training or test-evaluation stage.
