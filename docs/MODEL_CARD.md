# Model card

## Models
| Model | Task | Architecture | Training data | Output used by app |
|---|---|---|---|---|
| `retinanet_r50_fpn.onnx` | detection (main) | RetinaNet, ResNet-50-FPN, focal loss, COCO-pretrained | prepared train split, letterbox 512 | boxes, scores, labels |
| `yolov8n_seg.onnx` | detection + instance segmentation | YOLOv8n-seg (CSPDarknet, proto masks), COCO-pretrained | same | boxes + masks |
| `fasterrcnn_r50_fpn.onnx` | detection (benchmark) | Faster R-CNN, ResNet-50-FPN | same | boxes |
| ResNet-18 / GoogLeNet | crop classification (benchmark) | ImageNet-pretrained | 96×96 crops | report only |
| `lstm_deterioration.onnx` | 6-month condition forecast | LSTM(5→32) + MLP, monotone increments | simulated segment histories | forecast |
| VAE / cGAN | synthetic crops for augmentation | conv VAE (z=16), DCGAN + label embedding | train crops | augmentation only |
| Java MLP / RBM | fundamentals, anomaly score | from scratch | 16×16 patches | report only |

## Intended use
Decision support for municipal road maintenance: prioritise inspection and repair. A human inspector
confirms every P1 ticket before crews are dispatched.

## Not intended for
Automatic closure of citizen complaints, contractor penalties or legal evidence; vehicle control
(e.g. autonomous pothole avoidance); any use on images of people.

## Metrics
Reported by the Java application on the held-out test split with ONNX Runtime on CPU
(`reports/benchmark/index.html`): mAP@0.5, mAP@0.5:0.95, per-class AP, semantic IoU per class,
severity macro-F1, geotag error (median/p90), latency p50/p95, peak heap, model size, robustness under
Gaussian noise, motion blur, low light, rain + occlusion and JPEG q15, confusion matrix, FN/FP by size.

## Limitations and risks
* **Severity proxy**: area only, no depth; thresholds are tertiles of this dataset, not an engineering standard (IRC:82 / municipal norms should replace them).
* **Domain shift**: training images are not from Dehradun; expect lower accuracy on local roads until local images are labelled.
* **Geotag**: simulated for the test images; real validation needs synchronised dash-cam + GNSS logs and surveyed defect positions.
* **LSTM**: trained on simulated deterioration; it encodes assumptions (monsoon × traffic), not measured behaviour.
* **Fairness of service**: if footage comes only from bus routes, side streets in poorer wards are under-observed; coverage maps should be reviewed with the ranking.
* **Privacy**: raw frames contain faces/plates; keep processing on-device and store only crops + coordinates.

## Go / no-go
Computed automatically against `accept.*` thresholds (see `docs/REQUIREMENTS.md`). The recommendation and
the fastest configuration that meets the accuracy target are printed at the end of the benchmark report.
