"""Optional isolated reproduction. Never overwrites the bundled estimator."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from jobshield_engine import FIELDS, clean, join
from safe_model import SKLEARN_VERSION

ROOT=Path(__file__).resolve().parent
def vectorizer():
    return TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1,2), max_features=50_000)
def candidates():
    return {'NB 0.01': MultinomialNB(alpha=.01), 'NB 0.1': MultinomialNB(alpha=.1),
            'Logistic 1': LogisticRegression(C=1,class_weight='balanced',max_iter=500),
            'Logistic 4': LogisticRegression(C=4,class_weight='balanced',max_iter=500),
            'SVM 1': LinearSVC(C=1,class_weight='balanced',random_state=42,max_iter=5000),
            'SVM 4': LinearSVC(C=4,class_weight='balanced',random_state=42,max_iter=5000)}
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-dir',type=Path,required=True,help='New folder outside the delivered JobShield project root.')
    args=p.parse_args()
    out=args.experiment_dir.expanduser().resolve()
    if out.is_relative_to(ROOT) or out.exists():
        p.error('Choose a new directory outside the delivered project folder.')
    if sklearn_version!=SKLEARN_VERSION:
        p.error(f'Run this optional experiment under scikit-learn {SKLEARN_VERSION}.')
    src=ROOT/'data/fake_job_postings.csv'; board=ROOT/'artifacts'
    sourceinfo=json.loads((board/'results.json').read_text())
    if hashlib.file_digest(src.open('rb'),'sha256').hexdigest()!=sourceinfo['sha256']:
        p.error('Source CSV checksum differs from the approved baseline.')
    d=pd.read_csv(src).set_index('job_id',verify_integrity=True)
    ids=pd.read_csv(board/'split.csv').set_index('job_id',verify_integrity=True)
    te_order=pd.read_csv(board/'predictions.csv').job_id.to_numpy()
    assert set(te_order)==set(ids.index[ids.split=='test'])
    x=d[list(FIELDS)].fillna('').apply(lambda r:join(r.tolist()),axis=1)
    g=d.description.fillna('').map(clean)
    tr_order=ids.index[ids.split=='train']
    assert len(tr_order)==12726 and len(te_order)==3146 and set(g.loc[tr_order]).isdisjoint(g.loc[te_order])
    X=x.loc[tr_order].to_numpy(); Y=d.loc[tr_order,'fraudulent'].to_numpy(); G=g.loc[tr_order].to_numpy()
    folds=[]
    for fold,(left,right) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=17).split(X,Y,G),1):
        assert set(G[left]).isdisjoint(G[right])
        v=vectorizer(); A=v.fit_transform(X[left]); B=v.transform(X[right])
        for label,m in candidates().items():
            f=f1_score(Y[right],m.fit(A,Y[left]).predict(B),zero_division=0)
            folds.append({'fold':fold,'model':label,'fraud_f1':f})
    f=pd.DataFrame(folds); avg=f.groupby('model').fraud_f1.mean().sort_values(ascending=False)
    winner=avg.index[0]
    pipe=Pipeline([('tfidf',vectorizer()),('classifier',candidates()[winner])]).fit(X,Y)
    Z=x.loc[te_order].to_numpy(); yt=d.loc[te_order,'fraudulent'].to_numpy()
    yp=pipe.predict(Z)
    score=pipe.decision_function(Z) if hasattr(pipe,'decision_function') else pipe.predict_proba(Z)[:,1]
    report={'label':'Optional independent experiment; not the official baseline', 'test_n':len(yt),'winner':winner,
            'confusion_matrix':confusion_matrix(yt,yp,labels=[0,1]).tolist(),
            'fraud_f1':float(f1_score(yt,yp,zero_division=0)),
            'average_precision':float(average_precision_score(yt,score))}
    out.mkdir(parents=False,exist_ok=False)
    f.to_csv(out/'experiment_folds.csv',index=False);avg.to_csv(out/'experiment_validation.csv')
    pd.DataFrame(dict(job_id=te_order,actual=yt,prediction=yp,score=score)).to_csv(out/'experiment_predictions.csv',index=False)
    (out/'experiment_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__':run()
