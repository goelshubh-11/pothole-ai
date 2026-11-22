# LSTM deterioration forecaster (simulated segments, test set)

train/val/test segments: 4000/800/800; input 24 months, horizon 6 months; params 6246

| model | MAE +1 m | MAE +3 m | MAE +6 m | MAE mean |
|---|---|---|---|---|
| LSTM | 0.0035 | 0.0058 | 0.0089 | 0.0062 |
| persistence | 0.0107 | 0.0326 | 0.0678 | 0.0387 |
| linear trend (6 m) | 0.0081 | 0.0243 | 0.0452 | 0.0276 |
