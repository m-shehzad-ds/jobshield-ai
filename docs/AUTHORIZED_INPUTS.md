# Authorized data and frozen-model setup

## Source reference

The historical corpus is the Employment Scam Aegean Dataset (EMSCAD), described by Vidros et al., *Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset* (2017), DOI [10.3390/fi9010006](https://doi.org/10.3390/fi9010006). The recorded project used the Kaggle distribution [Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction). Data were collected in 2012–2014. Public availability does not by itself grant redistribution rights. Review source terms and obtain permission for use; this repository does not distribute corpus rows.

## Exact replay path

For a person independently authorized to receive the complete original private V2 archive, use `restore_private_inputs.py` with its path. Do not share that archive in GitHub or LinkedIn, attach it to a public issue, or extract arbitrary ZIPs to the repository. The utility requires the exact known archive SHA-256 and member digests.

Alternatively, place an independently authorized, exact byte-matching file at each location below. No automatic network fetch or credential handling occurs. The four required member hashes are:

| Path | SHA-256 |
|---|---|
| data/fake_job_postings.csv | 59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60 |
| model/model.joblib | 1422cc3e980e56253ab3f9522fbcbba070fae3cf74a08596750fe42294d8ab5f |
| artifacts/predictions.csv | a7902839d26b14798452b97a6c1aec3969844ff9649f3daf29e2406258ab69a2 |
| artifacts/split.csv | e208b5f82ec1439e6027bdcc27ac551c72b13f3d65c831a6ada8c5bb3fb2b218 |

The hash establishes byte identity, not legal authorization or safety of other model files. The vetted model loader checks the exact expected model digest before constrained deserialization and requires matching scikit-learn/joblib versions. Source and original model dimensions remain unchanged. Full app and notebook are only usable locally with the authorized inputs.

## Independent research path

If only an authorized EMSCAD copy is available, the repository provides the original normalization/feature and validation implementation for study, but the exact original split/weights cannot be inferred from public aggregate statistics. For a new study, normalize the original five fields, remove conflicting labels and duplicate normalized five-field entries, make a fresh group-disjoint split, fit TF-IDF within training folds, rank six candidate configurations by fraud-class F1, and evaluate once on the new held-out partition. Label new metrics and split as independent, keep any source data, row-level predictions and model weights private, and review dataset constraints. The preserved `train.py` and notebook Mode B are isolated experiment tools with exact original membership when those private files are already authorized; they do not replace the original model or make an independent model replay the same held-out environment.
