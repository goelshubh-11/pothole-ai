# Technical Report — Urban Pothole and Road Damage Assessment System (Project 23)

**Author:** Shubhansh, B.Tech CSE, UPES  **Repository:** `pothole-ai` (Java 17 / Maven application; Python used only for training)

All numbers below come from the run logs in `results/` (training side, Python) and `reports/` (deployment side, Java + ONNX Runtime on a 2-vCPU CPU). Test metrics use the full held-out test split (243 images); every threshold was tuned on the validation split only.

---

## 1. Problem, stakeholders and requirements

Municipal pothole repair is complaint-driven: the worst roads before the monsoon are found too late. The system turns ordinary dash-cam frames from municipal vehicles into geotagged, severity-graded repair tickets and ranks road segments by urgency.

| Stakeholder | Need | Requirement (acceptance test) | Critical |
|---|---|---|---|
| Maintenance engineer | find real defects | detection mAP@0.5 ≥ 0.50 | yes |
| Engineer / contractor | how bad is it | severity macro-F1 ≥ 0.55 (missed defect = wrong) | yes |
| Estimator | outline of damage | segmentation mIoU ≥ 0.45 | no |
| Field crew | find it on the ground | median geotag error ≤ 6 m | no |
| Fleet IT | CPU-only edge box | p95 latency ≤ 400 ms / frame | no |
| Operations | rain, blur, night, cheap cameras | worst mAP drop under 5 corruptions ≤ 25 % | no |

Verdict rule: **GO** = all pass; **CONDITIONAL GO** = critical pass, ≤ 2 non-critical fail; otherwise **NO-GO** (`Main.goNoGo`). Constraints: CPU-only inference, Java runtime, offline operation, privacy (faces/plates stay on device). Details: `docs/REQUIREMENTS.md`.

## 2. Data acquisition and curation

Sources: Ultralytics Crack-Seg (YOLO polygons) and the Roboflow pothole-segmentation set (COCO polygons, Hugging Face mirror), unified to `0 = pothole`, `1 = crack` (licences in `docs/DATASET_CARD.md`).

Pipeline (`training/prepare_data.py`): label unification → crack images capped at 1 500 for balance → **perceptual-hash de-duplication** (Hamming ≤ 2: **521 duplicates removed** – Roboflow exports contain augmented copies) → **near-duplicate grouping** (Hamming ≤ 8, union-find: 1 263 groups) → **grouped 70/15/15 split** (a group never crosses splits). Leakage check: minimum pHash distance between any two images in different splits = **10** (> 8).

| split | images | pothole instances | crack instances |
|---|---|---|---|
| train | 1 257 | 553 | 1 388 |
| val | 293 | 91 | 329 |
| test | 243 | 114 | 241 |

**Severity labels:** damaged-area fraction of the image (polygon area by the shoelace formula); low / medium / high bands = training-split tertiles per class (pothole 0.0047 / 0.0205, crack 0.0071 / 0.0168). **GPS:** test frames are placed on a simulated Dehradun route (3–5 frames per segment, 15 m apart) with consumer-GPS noise σ = 3 m and 5 % 12 m outliers; 24-month condition histories per segment are simulated from Dehradun monsoon rainfall. Both simulations are documented limitations.

![dataset samples](results/dataset_samples.jpg)

## 3. Mathematical sandbox (Java, `com.roadai.tensor`)

- `Tensor`: row-major storage with strides; NumPy broadcasting (size-1 / missing dimensions get stride 0 — e.g. per-channel mean [3,1,1] subtracted from an image [3,H,W]); reshape with an inferred −1 dimension and no copy; matmul as batched inner products; axis sums.
- `Linalg.svd`: one-sided Jacobi SVD. On a 64×64 road mosaic, rank 4 keeps 97.0 % of the energy (rel. error 0.17), rank 16 99.1 % (0.097), rank 32 99.8 % (0.047); full rank reconstructs exactly.
- `GradCheck`: central differences vs backprop on an MLP 256-16-3 — max relative error **4.7 × 10⁻⁹** (all parameter blocks pass the 10⁻⁵ test). JUnit tests repeat this for sigmoid/tanh/ReLU networks and the dense-layer input gradient.

## 4. Neurons and MLP baseline (Java, `com.roadai.nn`)

McCulloch–Pitts units implement AND/OR/NAND and a two-layer rule "pothole if dark AND (rough OR rim edge)"; XOR is impossible for one unit. A sigmoid neuron on three hand-made descriptors (darkness, edge energy, min intensity) reaches **79.4 %** pothole-vs-intact test accuracy (w = [2.08, 1.32, 4.30], b = −5.21).

MLP 256-64-32-3 (ReLU, He init, softmax cross-entropy, backprop written by hand) on 16×16 grey patches exported from the real splits (2 806 / 646 / 539 patches): **77.2 %** test accuracy. Learned parameters (18 627, listed per block) and hyperparameters (12, logged per run) are reported separately in the fundamentals report.

## 5. Optimisation and generalisation

| optimiser (same net, 30 epochs) | lr | final train loss | best val acc | test acc |
|---|---|---|---|---|
| Batch GD (full batch) | 0.1 | 0.800 | 0.738 | 0.644 |
| SGD (batch 16) | 0.01 | 0.332 | 0.813 | 0.764 |
| Momentum 0.9 | 0.01 | 0.295 | 0.830 | 0.774 |
| **Nesterov 0.9** | 0.01 | **0.276** | **0.833** | **0.796** |

Full-batch GD takes one step per epoch and is far behind; momentum accumulates velocity; Nesterov's look-ahead gives the lowest loss.

| ablation | train acc | val acc | test acc | gap |
|---|---|---|---|---|
| baseline (He, standardised, L2 1e-4) | 0.903 | 0.810 | 0.772 | +0.094 |
| zero initialisation | 0.446 | 0.463 | 0.432 | −0.017 |
| Xavier initialisation | 0.886 | 0.819 | 0.798 | +0.067 |
| no input standardisation | 0.705 | 0.686 | 0.683 | +0.020 |
| 20 / class, no regularisation | 1.000 | 0.576 | 0.616 | **+0.424** |
| 20 / class + L2 + dropout | 0.933 | 0.523 | 0.564 | +0.410 |
| 20 / class + augmentation | 0.967 | 0.732 | 0.653 | **+0.234** |

Findings: zero init never breaks symmetry (all hidden units stay identical); standardisation (fitted on train only) is worth +9 points; in the 60-sample regime the network memorises (gap 0.42) and **augmentation halves the gap**, while L2 + dropout alone did not help at this size. CNN-level ablation (ResNet-18 on 96×96 crops): augmentation off reaches 99.9 % train accuracy vs 97.3 % with it, at equal test accuracy (96.6 % vs 96.4 %) — the classic memorisation signature.

## 6. Classic learning rules (Java, `com.roadai.learning`)

| rule | result |
|---|---|
| Plain Hebbian Δw = ηyx | ‖w‖ grows to 1.0 × 10⁶ — unstable |
| Oja (modified Hebbian) Δw = ηy(x − yw) | ‖w‖ → 1.000, \|cos(w, PC1)\| = **1.0000** — online PCA |
| Competitive (winner-take-all, 3 prototypes) | cluster purity 0.574 vs chance 0.333, no labels |
| Perceptron / Widrow-Hoff LMS | 78.8 % pothole-vs-intact test accuracy each |
| RBM 256-32, CD-1, trained on intact road only | free energy: intact −42.4, crack 12.4, pothole 44.7 → **AUROC 0.840** as a label-free damage detector |

## 7. Main product

Models trained (Colab T4, `training/`):

| model | role | backbone | test mAP@0.5 (Python) | train time |
|---|---|---|---|---|
| RetinaNet | one-stage detector, focal loss | ResNet-50-FPN | 0.615 | 15 min |
| Faster R-CNN | two-stage (R-CNN family) | ResNet-50-FPN | 0.641 | 13 min |
| YOLOv8n-seg | detection + instance masks | CSPDarknet-nano | 0.700 (mask 0.577) | 17 min |

**Transfer learning – what is pretrained and what I trained.**

| model | pretrained component | fine-tuning | loss |
|---|---|---|---|
| YOLOv8n-seg | COCO weights (backbone, neck, heads) | all layers trained, 40 epochs, 512 px, mosaic augmentation | CIoU + distribution-focal box loss, BCE class loss, BCE mask loss |
| RetinaNet-ResNet-50-FPN | COCO weights | classification head replaced (3 outputs); ResNet stem + stage 1 frozen, stages 2–4, FPN and heads trained, 12 epochs, SGD momentum, warm-up + cosine LR | focal loss (α 0.25, γ 2) + L1 box regression |
| Faster R-CNN-ResNet-50-FPN | COCO weights | box predictor replaced; same frozen layers; 8 epochs | RPN objectness BCE + smooth-L1, RoI cross-entropy + smooth-L1 |
| ResNet-18 / GoogLeNet | ImageNet weights | final layer replaced (3 classes); all layers trained, 8 epochs | cross-entropy |
| LSTM, VAE, cGAN | none | trained from scratch | MSE; reconstruction + KL; adversarial BCE |
| Java MLP / RBM / Hebbian | none | written and trained from scratch in Java | softmax cross-entropy; CD-1 |

Pretraining supplies generic low-level features (edges, textures, shapes) learned from millions of images; with only 1 257 training images, training a ResNet-50 detector from scratch would overfit. My own implementation and analysis are the data pipeline, fine-tuning, calibration, the Java inference/evaluation application and the from-scratch Java fundamentals.

**Loss functions (why each).** Softmax cross-entropy L = −log p(y) has gradient p − y with respect to the logits, which is what the Java `Dense` layer backpropagates. Focal loss FL = −α(1 − pₜ)^γ log pₜ multiplies the loss of easy, confidently classified anchors by (1 − pₜ)^γ ≈ 0, so the thousands of easy background anchors do not swamp the few defect anchors (RetinaNet's key idea). IoU-based box losses (CIoU) optimise the overlap metric that evaluation uses, plus centre-distance and aspect-ratio terms. The VAE loss is reconstruction error + KL divergence to N(0, I), made differentiable by the reparameterisation z = μ + σ ⊙ ε. The cGAN plays min over G, max over D of E[log D(x|y)] + E[log(1 − D(G(z|y)|y))].

Application flow (Java, `infer/Pipeline.java`): letterbox 512 (identical code to training; mean pixel difference 0.0007) → ONNX Runtime → decoding (YOLO decoder verified against Ultralytics' own post-processing) → severity from mask area → geotag by projecting the box bottom-centre through a flat-ground pinhole camera (h 1.4 m, pitch 12°) from the GPS pose → urgency ranking. Convolution visualisations: hand-computed 3×3 window, Sobel/Laplacian/blur responses, learned conv1 filters and layer1 maps of the trained ResNet-50, and 3-D (time × h × w) kernels on a dash-cam clip.

![2-D convolution](results/conv2d_handmade.png)
![3-D convolution](results/conv3d_video.png)

**Calibration (validation split, `calibrate` command).** Confidence = argmax detection F1; severity bands re-fitted on predicted areas (predicted masks/boxes are systematically larger or smaller than the annotated polygons):

| model | conf | val F1 | severity acc pothole | severity acc crack |
|---|---|---|---|---|
| RetinaNet | 0.40 | 0.665 | 0.80 → 0.90 | 0.39 → 0.49 |
| Faster R-CNN | 0.85 | 0.718 | 0.91 → 0.97 | 0.41 → 0.52 |
| YOLOv8n-seg | 0.40 | 0.706 | 0.93 → 1.00 | 0.55 → 0.62 |

**What the metrics mean.** *IoU* = area of overlap / area of union of two boxes or masks. A detection is a true positive if its IoU with an unmatched ground-truth box of the same class is ≥ 0.5. *AP* = area under the precision–recall curve obtained by sweeping the confidence threshold (all-point interpolation); *mAP@0.5* averages AP over pothole and crack, *mAP@0.5:0.95* also averages over IoU thresholds 0.50–0.95 (stricter localisation). *Segmentation mIoU* = IoU of the union of predicted masks with the union of true masks, per class, averaged. *Severity macro-F1* = mean of the F1 scores (2PR / (P + R)) of the low, medium and high bands, where a missed defect counts as a wrong prediction. *MAE* (LSTM) = mean absolute error of the forecast condition index. *Geotag error* = great-circle (haversine) distance between estimated and true defect positions.

## 8. Benchmark on the deployment runtime (Java, ONNX Runtime, CPU, 243 test images)

| model | mAP@.5 | mAP@.5:.95 | AP pothole | AP crack | seg mIoU | severity F1 | geotag median | p95 latency | size |
|---|---|---|---|---|---|---|---|---|---|
| RetinaNet-R50 | 0.540 | 0.352 | 0.357 | 0.723 | 0.229 (boxes) | 0.294 | 1.89 m | 2 473 ms | 123 MB |
| Faster R-CNN-R50 | 0.573 | 0.382 | 0.359 | 0.786 | 0.228 (boxes) | 0.324 | 1.81 m | 3 916 ms | 158 MB |
| **YOLOv8n-seg** | **0.610** | **0.429** | **0.400** | **0.820** | **0.591** | **0.500** | 1.91 m | **273 ms** | **13 MB** |
| RetinaNet + YOLO masks | 0.540 | 0.352 | 0.357 | 0.723 | 0.576 | 0.481 | 1.89 m | 2 641 ms | 136 MB |

Classification benchmark (crops intact / pothole / crack): ResNet-18 96.4 % (F1 0.960, 11.2 M params, 3.0 ms GPU) vs GoogLeNet 96.4 % (F1 0.957, 5.6 M params, 9.0 ms). Same accuracy; ResNet-18 is 3× faster, GoogLeNet half the size.

**Model selection.** YOLOv8n-seg is the most accurate on every metric *and* 9× faster and 9× smaller than RetinaNet-ResNet-50. The RetinaNet + YOLO-mask pipeline adds no accuracy and costs 2.6 s per frame. The product default is therefore YOLOv8n-seg (`pipeline.detector=yoloseg`); RetinaNet-ResNet-50 remains in the benchmark as the "RetinaNet with ResNet" candidate the brief asks for. R-CNN and Fast R-CNN were not trained: they share Faster R-CNN's head but run a CNN per region proposal (selective search), which is 10–100× slower with no accuracy advantage. Python and Java mAPs differ (0.70 vs 0.61 for YOLO) because Java uses the calibrated deployment threshold (0.40) and its own letterbox/decoder, whereas Ultralytics' validator integrates over all thresholds down to 0.001.

## 9. Advanced models

**LSTM deterioration forecaster** (24 months × [condition, rainfall, traffic, sin/cos month] → next 6 months; monotone increments via softplus + cumulative sum; 6 246 parameters):

| model | MAE +1 m | MAE +3 m | MAE +6 m |
|---|---|---|---|
| **LSTM** | **0.0035** | **0.0058** | **0.0089** |
| persistence | 0.0107 | 0.0326 | 0.0678 |
| linear trend | 0.0081 | 0.0243 | 0.0452 |

The gate plot shows sigmoid gates in (0, 1) controlling *how much* flows and the tanh candidate in (−1, 1) carrying *what*; the forget/input gates react to monsoon months. Data are simulated (no public monthly condition records exist for Dehradun).

![LSTM](results/lstm_forecast_and_gates.png)

**Generative augmentation.** Conv-VAE (latent 16; first two PCA components of the latent means explain 31.9 % of variance, classes form separable regions) and a class-conditional DCGAN on 3 117 crops; 300 synthetic crops per class each.

| ResNet-18 trained on 10 % of real crops (311) | test acc | macro-F1 |
|---|---|---|
| real only | 0.889 | 0.871 |
| + 900 VAE samples | 0.906 | 0.890 |
| **+ 900 cGAN samples** | **0.918** | **0.910** |

Generative augmentation recovers ~3 points in the low-data regime; with all real data the classifier already reaches 96.4 %.

![VAE latent space](results/vae_latent_and_losses.png)

**Step vs sigmoid vs tanh** (Java MLP hidden layers): test accuracy STEP 0.562 (zero gradient: only the output layer learns), SIGMOID 0.733, TANH 0.753, ReLU 0.798.

## 10. Robustness and error analysis (YOLOv8n-seg)

| corruption | mAP@0.5 change |
|---|---|
| Gaussian noise σ = 0.08 | −15.5 % |
| horizontal motion blur | −7.0 % |
| low light (×0.35) | −5.5 % |
| rain streaks + occlusion | **−20.2 %** (worst) |
| JPEG quality 15 | +9.2 % |

Errors (243 test images): 63 missed potholes (32 small < 1 % of the image, 18 medium, 13 large), 37 missed cracks, 23 false pothole and 23 false crack detections, no class confusion. **Small, distant potholes are the dominant failure**; pothole AP (0.40) is half of crack AP (0.82), consistent with only 208 pothole training images. Inspecting the 12 worst images (`reports/benchmark/failures_yoloseg/`) shows three patterns: (1) **annotation granularity** – one predicted box covers a whole crack that the ground truth splits into several short pieces (or the reverse), so a correctly found crack is scored as one false positive plus several misses; (2) **crowded news / YouTube frames** with many small potholes, text overlays and traffic, where small distant potholes are missed; (3) **unlabelled real cracks** – the predicted mask follows a crack the annotator did not mark (label noise). Pattern (1) means the crack AP understates practical usefulness; pattern (2) is a genuine weakness.

## 11. Go / no-go and deployment recommendation

| test | YOLOv8n-seg (selected) | RetinaNet + YOLO masks | required |
|---|---|---|---|
| mAP@0.5 (critical) | 0.610 PASS | 0.540 PASS | ≥ 0.50 |
| severity macro-F1 (critical) | 0.500 **FAIL** | 0.481 **FAIL** | ≥ 0.55 |
| segmentation mIoU | 0.591 PASS | 0.576 PASS | ≥ 0.45 |
| geotag median error | 1.91 m PASS | 1.89 m PASS | ≤ 6 m |
| p95 latency (CPU) | 273 ms PASS | 2 641 ms FAIL | ≤ 400 ms |
| worst robustness drop | 20.2 % PASS | 24.3 % PASS | ≤ 25 % |

**Verdict: NO-GO for automatic severity grading; detection, segmentation, geotagging and latency are ready for a supervised pilot.** Severity accuracy on correctly detected defects is 65.5 %, but missed small potholes count as wrong and pull the F1 below 0.55.

Recommendation:
1. Pilot YOLOv8n-seg on one ward's garbage-truck fleet for 8 weeks as **decision support**: the system proposes geotagged tickets and masks, an inspector assigns severity and confirms every P1.
2. Label 1 000 local Dehradun frames (including monsoon and night), focusing on small potholes; retrain and re-run `calibrate` + `benchmark`.
3. Replace the area-only severity proxy with an engineering standard (IRC guidance) and add depth (stereo dash-cam) before automating severity.
4. Validate geotags with synchronised dash-cam + GNSS logs against surveyed defects.

## 12. Responsible use and limitations

Severity is area-only (no depth). GPS and deterioration histories are simulated. Training images are not from Indian roads (domain shift). Footage only from bus/garbage routes under-observes side streets: coverage maps must accompany the ranking. Raw frames contain faces and plates: process on device, keep only crops and coordinates. Not for automatic closure of complaints, contractor penalties or legal evidence.

## 13. Use of AI assistance (disclosure)

An AI assistant (Claude, Anthropic) was used to draft code scaffolding, training scripts, tests and documentation. I ran all data preparation, training and evaluation myself on Google Colab; every number in this report comes from those runs (`results/`, `reports/`). I reviewed the design decisions, and I can explain and modify every critical component: data split, model fine-tuning, loss functions, calibration, inference decoding and metrics.

## 14. Reproducibility

Seeds fixed (42); deterministic grouped split; `run_all.sh` / `training/colab_train.ipynb` (training) and `training/colab_eval.ipynb` (calibration + evaluation); every Java run writes `reports/run_info_*.txt` (config, JVM/OS, SHA-256 of every model) and a log. `mvn test` runs 27 JUnit tests (tensors, SVD, gradient checks, optimisers, learning rules, decoders, NMS, letterbox, metrics, geodesy, severity, calibration, ranking).
