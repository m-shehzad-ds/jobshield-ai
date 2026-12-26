# JobShield V2 — Suspicious job-ad screening

![JobShield V2 case-study overview; facts from the frozen research evaluation](assets/01-overview.png)

JobShield V2 is a local prototype for screening English-language recruitment advertisements. It flags text patterns worth checking and explains what pushes a model score up or down. It does not verify an employer, establish fraud, or make employment decisions.

## Project architecture

The research workflow normalized and combined relevant text fields, encoded text with TF-IDF, and used a linear support vector machine (SVM). Six configurations across Naive Bayes, logistic regression and linear SVM were evaluated on three grouped training folds. The best setting was refitted on the training partition. Identical normalized descriptions were kept on the same side of the train–test split.

![Research methodology: grouped split, training-fold model selection and one held-out evaluation](assets/02-methodology.png)

The private Streamlit V2 prototype includes single and CSV-batch screening, a signed term-contribution explanation, independent wording warnings, session history, analytics, and export workflows. Warnings are separate phrase matches, not model overrides. A signed decision score is not a probability.

## Frozen research evaluation

EMSCAD raw corpus: 17,880 historical ads (866 labelled fraudulent). After normalization and exclusions, 15,872 records remained; training used 12,726 records and held-out testing used 3,146. The frozen research model reproduced all 3,146 saved held-out predictions on recheck, with zero overlap of identical cleaned-description groups across partitions.

| Actual \ Predicted | No flag | Flagged |
|---|---:|---:|
| Legitimate | 3,017 | 8 |
| Fraudulent | 23 | 98 |

![Confusion matrix using frozen held-out counts](assets/03-confusion-matrix.png)

| Metric | Held-out result |
|---|---:|
| Accuracy | 99.01% |
| Fraud precision | 92.45% |
| Fraud recall | 80.99% |
| Fraud F1 | 86.34% |
| Average precision | 89.95% |

The always-legitimate baseline would achieve 96.15% accuracy while catching zero labelled frauds. The research model caught 98 of 121 labelled fraudulent ads and missed 23; eight legitimate ads were falsely flagged. The high accuracy does not eliminate the need for human verification.

![Fraud-class precision, recall and F1; accuracy contextualized against the always-legitimate baseline](assets/04-metrics.png)

## Technical verification

The private V2 build was checked in Python 3.12.16 on Linux with Chromium 143: seven application routes, 17 automated application tests, and parity across 29 authored fictional fixtures tested using individual and bulk workflows. An earlier separate release was launched and smoke-tested on one Windows laptop; native Windows V2 behavior was not verified by that test.

![Scope of private V2 checks, with counts and environment limitations](assets/05-verification.png)

## Scope and responsible use

- Dataset: Employment Scam Aegean Dataset (EMSCAD), historical recruitment ads collected in 2012–2014. See Vidros et al., *Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset* (2017), [DOI 10.3390/fi9010006](https://doi.org/10.3390/fi9010006).
- The reported performance is a result for this historical split and label definition. It is not evidence of current-market performance, coverage of other languages or real-world fraud verification.
- This public-facing case-study edition contains newly drafted factual documentation and plots regenerated from aggregate verified counts. It deliberately excludes all original collaborative code, notebooks, screenshots, academic submissions, dataset rows, identifiers, train/test membership and trained models. The private V2 build remains unchanged; this edition is not runnable and does not reproduce its model.
- Collaborative work, with AI assistance in implementation and documentation. The author's documented activities include setup/smoke checks on an earlier release and reviewing the original hosted notebook and results. No sole implementation ownership is claimed. No redistribution or software license is granted.

