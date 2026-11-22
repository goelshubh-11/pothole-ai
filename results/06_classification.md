# Crop classification benchmark and ablations (test split)

| run | arch | optimizer | augment | train_real | train_synthetic | epochs | final_train_acc | best_val_acc | test_acc | test_macro_f1 | params_M | latency_ms_cuda | minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet18_momentum | resnet18 | momentum | True | 3117 | 0 | 8 | 0.9727 | 0.9639 | 0.9641 | 0.9597 | 11.18 | 3.03 | 0.5 |
| googlenet_momentum | googlenet | momentum | True | 3117 | 0 | 8 | 0.975 | 0.9725 | 0.9641 | 0.9573 | 5.6 | 8.95 | 0.7 |
| resnet18_momentum_noaug | resnet18 | momentum | False | 3117 | 0 | 8 | 0.9994 | 0.9697 | 0.9658 | 0.9594 | 11.18 | 2.86 | 0.5 |
| low_data_real_only | resnet18 | momentum | True | 311 | 0 | 8 | 0.9518 | 0.9306 | 0.8889 | 0.8705 | 11.18 | 3.25 | 0.2 |
| low_data_plus_vae | resnet18 | momentum | True | 311 | 900 | 8 | 0.8819 | 0.9306 | 0.906 | 0.8903 | 11.18 | 2.7 | 0.3 |
| low_data_plus_gan | resnet18 | momentum | True | 311 | 900 | 8 | 0.9736 | 0.9306 | 0.9179 | 0.9101 | 11.18 | 2.72 | 0.3 |
