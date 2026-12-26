# Research and dashboard architecture

1. **Data preparation:** normalize job-ad text, preserve the fraud-label target, group identical cleaned descriptions.
2. **Evaluation:** separate a fixed grouped test partition; fit TF-IDF within training folds; compare six candidate settings over three grouped folds; refit the selected linear SVM on all training rows and evaluate the held-out partition once.
3. **Private application:** Streamlit local prototype, single and mapped CSV-batch screening, signed model-score contributions, independent phrase indicators, session-only review history and exports.
4. **Scope:** this case study is documentation and aggregate evidence, not the original app. It contains no executable screening pipeline, data, weights, or user records.

No claim is made about security or prediction on real employers, current recruitment scams, other languages, or production readiness.
