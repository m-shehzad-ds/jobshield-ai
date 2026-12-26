"""Read-only parity test against the supplied, unchanged holdout predictions."""
from __future__ import annotations
import json
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

from jobshield_engine import FIELDS, clean, join
from safe_model import load_verified_model

ROOT = Path(__file__).resolve().parent
def main():
    files = ROOT / "artifacts"
    dataset_path = ROOT / "data" / "fake_job_postings.csv"
    dataset = pd.read_csv(dataset_path).set_index("job_id", verify_integrity=True)
    split = pd.read_csv(files / "split.csv").set_index("job_id", verify_integrity=True)
    saved = pd.read_csv(files / "predictions.csv").set_index("job_id", verify_integrity=True)
    record = json.loads((files / "results.json").read_text())
    assert len(dataset) == 17_880 and dataset.fraudulent.value_counts().to_dict() == {0: 17014, 1: 866}
    assert set(split.index[split.split.eq("test")]) == set(saved.index)
    assert set(split.index).issubset(dataset.index) and len(split)==15_872
    assert hashlib.file_digest(dataset_path.open('rb'), 'sha256').hexdigest() == record["sha256"]
    tr = dataset.loc[split.index[split.split.eq("train")],"description"].fillna("").map(clean)
    te = dataset.loc[saved.index,"description"].fillna("").map(clean)
    assert set(tr).isdisjoint(te)
    rows = dataset.loc[saved.index,list(FIELDS)].fillna("").itertuples(index=False, name=None)
    x = [join(r) for r in rows]
    model = load_verified_model(ROOT/"model"/"model.joblib")
    actual = dataset.loc[saved.index,"fraudulent"].to_numpy()
    predicted = model.predict(x)
    score = model.decision_function(x)
    assert np.array_equal(saved.actual.to_numpy(),actual)
    assert np.array_equal(saved.prediction.to_numpy(),predicted)
    assert np.allclose(saved.score.to_numpy(),score,rtol=1e-10,atol=1e-11)
    replacements={k: float(v) for k, v in {
        "accuracy":accuracy_score(actual,predicted),"precision":precision_score(actual,predicted),
        "recall":recall_score(actual,predicted),"f1":f1_score(actual,predicted),
        "AP":average_precision_score(actual,score)
    }.items()}
    matrix=confusion_matrix(actual,predicted,labels=[0,1]).tolist()
    assert all(abs(v-record[k])<1e-12 for k,v in replacements.items()) and matrix==record["matrix"]
    info={"testing_records":len(actual),"training_records":len(tr),"exact_saved_label_matches":len(actual),
          "max_absolute_margin_drift":float(np.abs(saved.score.to_numpy()-score).max()),
          "matrix":matrix,"metrics":replacements,"clean_description_group_overlap":0,
          "model_retrained":False}
    print(json.dumps(info,indent=2))
if __name__=="__main__":
    main()
