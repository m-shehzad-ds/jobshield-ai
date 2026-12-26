# JobShield V2 | Suspicious job-ad screening

![Original verified V2 dashboard captured earlier, with identifying footer cropped](assets/original-dashboard-cropped.png)

JobShield V2 is a local, interpretable machine learning prototype for screening English-language job adverts. Text patterns can trigger a flag and prompt verification; they cannot establish that a recruiter or employer is fraudulent. No flag is not a clearance to apply.

This edition preserves the **original seven-view V2 dashboard and screening pipeline**, sanitized for public-facing identity and local private-input handling. It is not the reduced portable synthetic-model demo. The original collaborative academic submission is retained privately and unchanged.

## Features

- Home and frozen historical performance.
- Job Screening: paste text, use five fields or built-in fictional examples; signed contribution explanations, separate wording warnings and PDF export.
- Bulk Analysis: CSV column mapping, preview, filtering, results export.
- Analytics Dashboard: four tabs with genuine saved held-out metrics, training-fold comparison, class balance and error analysis.
- Model Insights: TF-IDF and linear SVM education, metrics, limitations.
- Prediction History: session-only summaries, search/filter, clear and export.
- About Project: anonymous collaboration and responsible use.

![Original V2 screening interface with no ad entered](portfolio-media/02-single-screening.png)
![Original V2 model explanation for a fictional example, not a held-out result](portfolio-media/03-fictional-explanation.png)

## Prerequisites and private inputs

Python **3.12 x64**. Versions are pinned to the verified original release in [requirements.txt](requirements.txt). Package installation uses internet; ordinary use after appropriate local setup does not require public deployment. The launcher binds to **127.0.0.1** only.

**Important:** the full V2 dashboard requires these four private files, deliberately excluded from this repository:

| Required path | Purpose |
|---|---|
| `data/fake_job_postings.csv` | Historical EMSCAD corpus and verified data-quality analytics |
| `model/model.joblib` | Exact frozen TF-IDF + Linear SVM |
| `artifacts/split.csv` | Frozen cleaned-record train/test membership |
| `artifacts/predictions.csv` | Held-out labels and decision scores for exact replay and error analysis |

Only use files you are authorized to possess and process. The app validates exact file digests, model size and version/topology. Do not deserialize unfamiliar models or substitute a different dataset or retrained estimator under the original filename. No raw dataset, original weights, row-level split or prediction output is shipped; consequently a fresh clone alone cannot execute the full dashboard or reproduce the original test. Aggregate results, plots, sanitized source and launchers remain inspectable.

If you already have lawful access to the exact original V2 private submission archive, place it **outside** your working copy and run the supplied restore utility. It verifies the full archive SHA-256, copies only four approved members, and refuses to overwrite a different local file. It does not fetch any dataset or contact an external service. See [authorized inputs & reproduction](docs/AUTHORIZED_INPUTS.md).

### Windows

1. Install Python 3.12 x64 with Python launcher (or use Python 3.12 on PATH). Extract the code into a normal writable folder.
2. With the authorized private archive, restore inputs once before running setup:
   ```powershell
   py -3.12 restore_private_inputs.py "C:\path\to\your\authorized\JobShield_FINAL_SUBMISSION_V2.zip"
   ```
3. Double-click `Setup_JobShield.bat` once. It creates `.venv312`, installs pinned dependencies, checks input identity and tests the frozen model on two fictional cases.
4. Double-click `Start_JobShield.bat`. Use the printed loopback address; ports 8501–8510 are available for conflict recovery. Stop it in the console with Ctrl+C.
5. Diagnose issues with `Check_JobShield.bat`. Do not copy a virtual environment between computers.

The batch scripts and port-recovery behavior are retained from the verified version. V2 was verified using Linux and Chromium; previous Windows smoke testing applied to an earlier release. Native Windows execution of these exact sanitized scripts has not been verified.

### Linux / macOS

```bash
python3.12 restore_private_inputs.py /path/to/authorized/JobShield_FINAL_SUBMISSION_V2.zip
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python check_jobshield.py --predict
.venv/bin/python start_jobshield.py --no-browser
```

Open the printed localhost URL. If you cannot restore the required original inputs, stop at this step: the complete dashboard will not start from a clean clone and no synthetic replacement is silently supplied.

## Methodology and exact historical results

The original dataset is the Employment Scam Aegean Dataset (EMSCAD), comprising 17,880 historical job advertisements collected in 2012–2014 (866 labelled fraudulent). Normalization filled missing text, decoded HTML, removed tags, lowercased and collapsed whitespace across five text fields. Removal of 2,008 duplicate normalized inputs left 15,872 ads. Exact normalized descriptions were grouped before the split. Six parameter settings over three grouped training folds were compared by mean fraud F1; the selected linear SVM (C = 1) was refit on 12,726 training rows and evaluated on the unchanged 3,146-ad holdout. TF-IDF uses unigrams, bigrams, smoothed IDF, sublinear TF, L2 normalization, min_df = 2 and up to 50,000 features.

| Metric | Frozen historical holdout |
|---|---:|
| Accuracy | 99.01% |
| Fraud precision | 92.45% |
| Fraud recall | 80.99% |
| Fraud F1 | 86.34% |
| Average precision | 89.95% |

Confusion matrix (rows actual, columns predicted): `[[3017, 8], [23, 98]]`. Of 121 labelled frauds, 98 detected and 23 missed; 8 legitimate ads falsely flagged. An always-legitimate baseline is already 96.15% accurate with zero fraud detections. Replaying the exact frozen original inputs reproduced all 3,146 saved predictions with zero identical-description group overlap and maximum signed-score drift 2.22e-16.

![Original evaluation plot: grouped validation, confusion matrix and precision-recall curve](artifacts/evaluation.png)
![Original data exploration: class balance, missing fields and description length](artifacts/exploration.png)

The [architecture](docs/ARCHITECTURE.md) distinguishes original research, exact replay and new independent fits.

## Original notebook, verification, and optional training experiment

The [sanitized original V2 notebook](JobShield_Final_Sanitized.ipynb) retains the original research code and explanatory structure. All cell outputs, author names, registration IDs and identifying cover information were removed; displayed error analysis was reduced to aggregates only. Mode A defaults to read-only replay, requiring the same private input files; Mode B is an optional new grouped experiment which writes only to a new scratch location. Use a compatible Python 3.12 Jupyter or Colab kernel and the requirements documented in the notebook. No original executed notebook outputs are distributed.

With authorized inputs restored:

```bash
python verify_baseline.py
python explore.py
# Optional, separate experiment: outside this working directory; NOT needed for frozen replay
python train.py --experiment-dir /path/to/new-private-experiment
```

The training script compares candidates and writes new private aggregate metrics/fold tables and row predictions, never overwriting the original estimator or saved artifacts. It requires the frozen group-safe split. It does not export a replacement compatible frozen model. A newly trained model on a different permitted dataset/split is a distinct experiment; it cannot be claimed to reproduce the original holdout.

## Validation and limitations

Original V2 verification: 7/7 routes, 17/17 automated app tests, 29/29 authored fictional input-path parity, three browser PDF downloads checked, and exact 3,146/3,146 saved label replay. The research model was not retrained. The current sanitized copy retains original app behavior and privacy-only wording/export attribution edits. See [release validation](docs/VALIDATION.md) for current isolated tests and environment limitations.

This is one historical dataset and one label definition. It is not prospective performance on today's recruitment market, other languages, specific employers, or proof of fraud. The model score is not a probability. Do not upload real private contact details, credentials, banking data or identity documents; use fictional or public text after privacy review. Keep exported personal inputs and raw experiment outputs private.

Collaborative project with AI assistance in implementation and documentation. The author's documented activities include earlier-release setup/smoke checks and original hosted notebook/results review. No claim of sole authorship or production deployment. The project owner confirmed team and academic permission for portfolio publication of the sanitized project source and evidence. No broader software license, dataset redistribution license, or permission to redistribute original model weights is asserted.
