# Full original V2 architecture

```text
Authorized historical corpus + exact frozen group membership → normalized 5-field text
  → training-fold-only TF-IDF → six candidate settings × three grouped folds
  → train selected linear SVM → verified frozen TF-IDF / SVM pipeline (private)
  → isolated holdout scores + aggregate metrics

Fictional/public reviewed ad or local CSV → same normalization
  → exact fingerprint-checked frozen model → signed margin + term contributions
  → separate independent warning rules + review guidance
  → original seven-view local Streamlit UI
```

- `app.py`: original seven routes and home cards.
- `screening_pages.py`: original single, CSV bulk, history, export and review UX.
- `jobshield_engine.py`: original normalization, model scoring, term contributions, separate policy-agnostic warnings, validation and PDF exports.
- `analytics_pages.py`: original analytics, educational and about pages; exact saved evidence is validated for metrics, fold averages, missing data and no identical cleaned-description overlap.
- `safe_model.py`: exact hash/version/shape checks and constrained model loader, not arbitrary user uploads.
- `check_jobshield.py` / `start_jobshield.py`: dependencies and input verification; loopback-only port selection and health-check-before-browser launch.
- `verify_baseline.py`, `explore.py`, `train.py`, and `JobShield_Final_Sanitized.ipynb`: original research verification and optional isolated experiment flow, privacy-sanitized where displayed material included identifying details.

Repository copies preserve the original full application structure; four restricted files must be restored privately first. All original academic documents, rows, predictions, splits, weights and unredacted outputs remain withheld.
