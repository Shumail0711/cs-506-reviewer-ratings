# cs-506-reviewer-ratings

## Experiment 1 — Balanced LinearSVC

- **Features:** TF-IDF on the review summary and text, using individual words and two-word phrases.
- **Class weights:** `balanced`
- **Validation macro F1:** 0.4422
- **Baseline macro F1:** 0.1311
- **Hardest rating:** 2, with an F1 of 0.21.

## Experiment 2 — Unweighted LinearSVC (C=1.0)

- **Change:** Set `class_weight=None`. Kept the same text features and validation split.
- **Results:** Validation macro F1 was **0.4293** and accuracy was **60%**.
- **What I learned:** Accuracy increased from 57% to 60%, but macro F1 fell from 0.4422 to 0.4293. Rating 2 recall dropped from 25% to 11%. I kept balanced class weights because they gave a higher macro F1, the competition metric.

## Experiment 3 — Balanced LinearSVC (C=0.5)

- **Change:** Restored `class_weight="balanced"` and lowered `C` from 1.0 to 0.5. Kept the same text features and validation split.
- **Results:** Validation macro F1 was **0.4456** and accuracy was **57%**.
- **What I learned:** Lowering `C` improved macro F1 from 0.4422 to 0.4456 compared with the original balanced model. Rating 2 still had the lowest F1 at 0.21. This was my best validation result so far.

## Experiment 5 — Add reviewer ID

- **Features:** TF-IDF on summary and review text, plus one-hot encoded album and reviewer IDs.
- **Model:** Balanced LinearSVC with `C=0.25`.
- **Validation macro F1:** 0.4717 (previous best: 0.4640).
- **Validation accuracy:** 60%.
- **What I learned:** Adding reviewer ID improved macro F1 by 0.0077 on the same validation split. Rating 2 remains the hardest class, with F1 of 0.22.