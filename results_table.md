| Comparison | Model | Feature setting (actual) | Accuracy | Spam precision | Spam recall | Spam F1 | TN | FP | FN | TP | CV spam F1 (mean ± sd) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | Always-ham | - | 0.8760 | 0.0000 | 0.0000 | 0.0000 | 678 | 0 | 96 | 0 | - |
| Independently optimised | Naive Bayes | Word (1,2) + char_wb (2,4) TF-IDF | 0.9910 | 0.9785 | 0.9479 | 0.9630 | 676 | 2 | 5 | 91 | 0.9599 ± 0.0140 |
| Independently optimised | Logistic Regression | Word (1,2) + char_wb (2,5) TF-IDF | 0.9884 | 0.9677 | 0.9375 | 0.9524 | 675 | 3 | 6 | 90 | 0.9643 ± 0.0068 |
| Controlled (identical features) | Naive Bayes | Word (1,2) + char_wb (2,4) TF-IDF | 0.9910 | 0.9785 | 0.9479 | 0.9630 | 676 | 2 | 5 | 91 | 0.9599 ± 0.0140 |
| Controlled (identical features) | Logistic Regression | Word (1,2) + char_wb (2,4) TF-IDF | 0.9884 | 0.9677 | 0.9375 | 0.9524 | 675 | 3 | 6 | 90 | 0.9635 ± 0.0039 |
