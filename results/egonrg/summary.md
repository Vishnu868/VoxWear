EgoNRG first-person gestures: 761 videos, 32 people, 12 classes (chance 8.3%); participant-disjoint 4-fold CV.

| Model | Accuracy (95 % CI) | Macro-F1 | Fold mean ± std |
|---|---|---|---|
| Majority (chance) | 0.084 (0.066–0.106) | 0.023 | 0.084 ± 0.001 |
| Pooled stats + logistic reg. | 0.218 (0.190–0.249) | 0.193 | 0.218 ± 0.015 |
| Pooled stats + XGBoost | 0.201 (0.174–0.231) | 0.204 | 0.201 ± 0.012 |
| Pooled + HaGRID-model probs + LR | 0.223 (0.195–0.254) | 0.218 | 0.223 ± 0.007 |
| Sequence BiGRU | 0.201 (0.174–0.231) | 0.196 | 0.201 ± 0.024 |
| Sequence Transformer | 0.212 (0.184–0.242) | 0.203 | 0.211 ± 0.036 |
