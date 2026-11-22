# Urban Pothole and Road Damage Assessment System (Project 23)

A Java application that finds potholes and cracks in street images, outlines them, grades their
severity, places them on the map and ranks road segments by how urgently they need repair.
Deep-learning models are trained in Python (PyTorch / Ultralytics) and exported to ONNX; everything
that runs in deployment, the neural-network fundamentals module and all evaluation is Java 17 + Maven.

```
 street image / dash-cam frame (+ GPS)
        │
        ▼  Java: letterbox 512×512 (same code as training)
 ┌───────────────────────────────────────────┐
 │ YOLOv8n-seg: boxes + instance masks        │   ONNX Runtime (CPU), 273 ms p95
 │ (selected by the benchmark; RetinaNet-R50  │
 │  and Faster R-CNN-R50 evaluated as options)│
 └─────────────────────┬─────────────────────┘
                       ▼
     severity (damaged-area fraction → low/medium/high)
                       ▼
     geotag (flat-ground camera model + GPS pose)
                       ▼
     LSTM 6-month deterioration forecast per segment
                       ▼
     urgency ranking  →  CSV / map / HTML report / Swing viewer
```

## Results (full test split, Java + ONNX Runtime on CPU)

| model | mAP@0.5 | seg mIoU | severity F1 | p95 latency | size |
|---|---|---|---|---|---|
| RetinaNet-ResNet50-FPN | 0.540 | box only | 0.294 | 2 473 ms | 123 MB |
| Faster R-CNN-ResNet50-FPN | 0.573 | box only | 0.324 | 3 916 ms | 158 MB |
| **YOLOv8n-seg (default)** | **0.610** | **0.591** | **0.500** | **273 ms** | **13 MB** |

Verdict: detection, segmentation, geotagging (median 1.9 m) and latency pass; automatic severity grading
does not (F1 0.50 < 0.55), so the recommendation is a supervised pilot with inspectors assigning severity.
Full analysis: `docs/TECHNICAL_REPORT.md`.

## Quick start

```bash
# 1. train (Google Colab T4 recommended: open training/colab_train.ipynb), or locally:
pip install -r training/requirements.txt
./run_all.sh                       # data → training → ONNX → Java build/tests → reports  (PROFILE=full for more)

# 2. Java application only (needs models/ and data/processed/ from step 1)
mvn package                        # builds target/pothole-ai.jar and runs the unit tests
java -jar target/pothole-ai.jar fundamentals          # works without any trained model
java -jar target/pothole-ai.jar infer --input street.jpg
java -jar target/pothole-ai.jar infer --input frames/ --gps frames_gps.csv
java -jar target/pothole-ai.jar benchmark             # mAP, IoU, severity F1, geotag error, latency, go/no-go
java -jar target/pothole-ai.jar rank                  # maintenance urgency ranking
java -jar target/pothole-ai.jar gui                   # lightweight viewer
```

Reports land in `reports/` (HTML + Markdown); training-side tables and figures in `results/`.

## How the brief maps to the code

| # | Brief item | Where |
|---|---|---|
| 1 | Use case, stakeholder needs → measurable requirements, acceptance tests, constraints | `docs/REQUIREMENTS.md`, `accept.*` keys in `config/app.properties`, `Main.goNoGo` |
| 2 | Acquire / curate images, provenance, licensing, de-dup, labels, leakage-safe splits | `training/prepare_data.py`, `docs/DATASET_CARD.md` |
| 3 | Java mathematical sandbox: tensors, broadcasting, inner products, reshape, SVD, gradient check, visuals | `com.roadai.tensor.*`, `experiments/SandboxDemo.java` |
| 4 | McCulloch-Pitts + sigmoid neurons, MLP with backprop, loss, parameter vs hyperparameter tracking | `com.roadai.nn.*` (`Neurons`, `Dense`, `Mlp`, `Loss`, `HyperParams`) |
| 5 | Batch GD / SGD / Momentum / Nesterov; init, normalisation, regularisation, augmentation ablations | `nn/Optimizer.java`, `FundamentalsStudy.optimizers/ablations`; CNN-level ablations in `train_classifier.py` |
| 6 | Hebbian, modified Hebbian (Oja), competitive, error-correction, Boltzmann | `com.roadai.learning.*` (`Rbm` = energy-based anomaly detector) |
| 7 | Main product: classify, segment, detect, rank urgency; RetinaNet/YOLO + ResNet; 2-D/3-D conv visuals | `train_torchvision.py` (RetinaNet-R50), `train_yolo.py` (selected), `eval/Calibrator.java`, `infer/Pipeline.java`, `app/UrgencyRanker.java`, `training/conv_viz.py` |
| 8 | Benchmark classification / semantic seg / instance / detection: R-CNN family, YOLO, ResNet, GoogLeNet, RetinaNet | Java `benchmark` command (all ONNX detectors), `train_classifier.py` (ResNet-18 vs GoogLeNet) |
| 9 | LSTM deterioration, GAN/VAE augmentation, latent space, step/sigmoid/tanh | `train_lstm.py`, `train_generative.py`, `FundamentalsStudy.activations` |
| 10 | Reproducible Java app; mAP, IoU, severity F1, geotag error, edge latency, robustness, error analysis, limits | `eval/Evaluator.java`, `eval/Corruptions.java`, `reports/benchmark/index.html`, `docs/MODEL_CARD.md` |

## Repository layout

```
pom.xml                         Maven build (Java 17, ONNX Runtime, JUnit 5; shaded runnable jar)
config/app.properties           all paths, thresholds, acceptance criteria
src/main/java/com/roadai/
  tensor/   Tensor (broadcasting, reshape, matmul), Linalg (Jacobi SVD, power iteration), GradCheck
  nn/       Activation, Init, Dense, Mlp, Loss, Optimizer (SGD/Momentum/Nesterov/Adam), Trainer, Neurons, HyperParams
  learning/ Hebbian + Oja, Competitive, ErrorCorrection (perceptron, LMS), Rbm (CD-1)
  data/     PatchDataset (real patches from prepare_data.py or synthetic fallback)
  experiments/ SandboxDemo, FundamentalsStudy
  infer/    OnnxModel, DetectorBackend (YOLO / torchvision), YoloSegDecoder, TorchvisionDecoder, Nms,
            Letterbox, Severity, Geo, DeteriorationModel, Pipeline
  eval/     Metrics (AP/mAP, F1), GroundTruth, TestSet, Corruptions, Evaluator
  viz/      Png, Svg charts, Overlay, Report (HTML/Markdown)
  app/      Main (CLI), Config, UrgencyRanker, GuiViewer
src/test/java/                  JUnit tests: tensors/SVD, gradient checks, optimisers, learning rules,
                                decoders, NMS, letterbox, metrics, geodesy, severity, ranking
training/                       Python training scripts + colab_train.ipynb
docs/                           requirements, dataset card, model card, technical report, user guide, demo + slides outline
```

## Reproducibility

* Fixed seeds (`seed=42`) in Java and Python; grouped splits are deterministic given the seed.
* Every Java run writes `reports/run_info_<command>.txt` with the full config, JVM/OS and SHA-256 of every model file, plus a log in `reports/logs/`.
* Java and Python use the same letterbox preprocessing and the same severity thresholds file.
* Test command: `mvn test` (no models or data needed).

## Honest limits

Severity is an area-based proxy (no depth sensor). GPS tags for the public test images are simulated
(documented noise model), so geotag error measures the projection and noise handling, not a real
drive. The deterioration histories used to train the LSTM are simulated from Dehradun rainfall
climatology because no public month-by-month road-condition records exist. See `docs/MODEL_CARD.md`.
