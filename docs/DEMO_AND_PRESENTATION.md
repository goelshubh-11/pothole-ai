# Evaluation day plan — Monday 23 November 2026

Format (from the DL Sem V evaluation FAQ): **solo**, **8 min demonstration + 4 min technical viva**, 5–8 slides recommended,
the panel may open code and ask for a **new input**. Deck: 8 main slides + 7 backup slides (`Backup ·` in the kicker).

## 8-minute run sheet

| time | show | say (one line) |
|---|---|---|
| 0:00–0:40 | slide 1–2 | Problem: repairs follow complaints; six stakeholder needs became six measurable acceptance tests. |
| 0:40–1:30 | slide 3 | Data: 2 sources, 521 duplicates removed, near-duplicate groups kept in one split, no leakage (min pHash distance 10). |
| 1:30–2:30 | slide 4 | Architecture: COCO-pretrained detectors fine-tuned in Python, exported to ONNX, run by my Java app. Name the losses. |
| 2:30–5:00 | **live demo** | (see below) GUI on a test image, then `infer` on an unseen photo, then the benchmark report page. |
| 5:00–6:00 | slide 5 | Benchmark: three detectors on the same Java runtime; YOLOv8n-seg wins every metric and is 9× faster; explain mAP / IoU / F1. |
| 6:00–7:00 | slide 6 | Errors: small distant potholes (32 of 63 misses), crack-label granularity, rain −20 %. |
| 7:00–8:00 | slide 7–8 | Verdict: 5 of 6 tests pass, severity F1 0.50 < 0.55 → supervised pilot; limits; AI-assistance disclosure. |

## Live demo commands (open a terminal in the project folder before you start)

```bash
java -jar target/pothole-ai.jar gui                                  # Open image… → data/processed/yolo/images/test/pothole_img_1805_jpg… (several potholes with masks)
java -jar target/pothole-ai.jar infer --input ~/Desktop/new_pothole.jpg   # a photo the model has never seen
open reports/inference/new_pothole_pred.png                          # annotated result; detections.csv has class, score, severity
open reports/benchmark/index.html                                    # full evaluation, confusion matrices, failures, go/no-go
```

New input asked by the panel (FAQ Q18): save the image anywhere and run `infer --input <path>`. For a folder of
frames with GPS add `--gps gps.csv` (columns `image,lat,lon,heading`). Change the threshold live with `--conf=0.25`
to show the precision/recall trade-off.

## If the demo fails (FAQ Q22)
Have open in a browser before you start: `reports/benchmark/index.html`, `reports/ranking/index.html`,
`reports/fundamentals/index.html`, and a screen recording of the GUI demo. Say what failed, then show these.

## Before arriving (checklist)
- [ ] `mvn package` succeeds on your laptop (27 tests pass) and `target/pothole-ai.jar` exists
- [ ] `models/` has the 4 ONNX files + `calibration.properties`; `data/processed/yolo/images/test/` exists
- [ ] GUI opens and detects on 2–3 test images; one unseen photo from your phone tried
- [ ] Deck downloaded as PDF/PPTX as a backup; laptop charged; HDMI/USB-C adapter
- [ ] Read `docs/VIVA_PREP.md` twice
