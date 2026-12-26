# Metric definitions

Frozen historical confusion matrix: true negatives 3017, false positives 8, false negatives 23, true positives 98. With the fraud label as positive:

- Precision = 98 / (98 + 8) = 92.45%.
- Recall = 98 / (98 + 23) = 80.99%.
- F1 = 2 × 98 / (2 × 98 + 8 + 23) = 86.34%.
- Accuracy = (3017 + 98) / 3146 = 99.01%.
- Majority-class baseline = (3017 + 8) / 3146 = 96.15% accuracy; zero fraud detections.
- Average precision from the archived evaluation is 89.95%; unlike the other metrics it requires the original ranked decision scores, which are not distributed here.
