# Local verification

All three modes were run on CPU. Every sample and split assignment rebuilt from the curated inputs matched the frozen table in order.

| Mode | RF / XGB / GIN | Threshold | ROC-AUC | AP | F1 | MCC |
|---|---|---:|---:|---:|---:|---:|
| retrain | 0.1 / 0.5 / 0.4 | 0.64 | 0.890005 | 0.827396 | 0.804734 | 0.650002 |
| weights | 0.0 / 0.4 / 0.6 | 0.55 | 0.890241 | 0.840705 | 0.857143 | 0.701646 |
| rebuild | 0.0 / 0.4 / 0.6 | 0.55 | 0.890241 | 0.840705 | 0.857143 | 0.701646 |

Fresh training selected GIN epoch 10. The archived checkpoint was selected at epoch 24. The fresh training scores document one independent run. The weights and rebuild modes use the archived GIN checkpoint to recover the paper results.
