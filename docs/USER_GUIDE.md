# User guide

## Requirements
* Java 17+ and Maven 3.8+ (application). Windows, Linux or macOS (x64 / arm64).
* For training: Python 3.10+, ideally a GPU (Google Colab T4 works: `training/colab_train.ipynb`).

## 1. Train the models (once)
Colab: upload the project zip, open `training/colab_train.ipynb`, run all cells, download
`pothole_outputs.zip` and unzip it into the project folder. It contains `models/`, `results/`,
`reports/` and the test split under `data/processed/`.

Local: `pip install -r training/requirements.txt` then `./run_all.sh`.

## 2. Build
```bash
mvn package            # compiles, runs JUnit tests, creates target/pothole-ai.jar
mvn test               # tests only
```

## 3. Commands
| Command | What it does | Needs |
|---|---|---|
| `java -jar target/pothole-ai.jar fundamentals` | sandbox + neural-network fundamentals report | nothing |
| `... infer --input img.jpg` | annotated image + `detections.csv` in `reports/inference/` | models |
| `... infer --input frames/ --gps gps.csv` | same for a folder of frames, geotagged (CSV: `image,lat,lon,heading`) | models |
| `... evaluate` | pipeline metrics + go/no-go on the test split | models + test split |
| `... benchmark` | every model + pipeline, comparison charts, robustness, failures, go/no-go | models + test split |
| `... rank` | urgency ranking CSV + priority map | models + test split + meta |
| `... gui` | open an image, see masks/boxes/severity table | models |
| `... all` | fundamentals + benchmark + rank + `reports/index.html` | everything |

Video: extract frames first, e.g. `ffmpeg -i drive.mp4 -vf fps=2 frames/%05d.jpg`, and export the GPS
track to the CSV format above (one row per frame).

## 4. Configuration
Edit `config/app.properties` or override on the command line:
```bash
java -jar target/pothole-ai.jar benchmark --pipeline.detector=yoloseg --pipeline.segmenter=none --eval.max_images=100
java -jar target/pothole-ai.jar infer --input x.jpg --conf=0.35
```
Important keys: `pipeline.detector`, `pipeline.segmenter`, `conf`, `iou`, `img.size`, `threads`,
`camera.*`, `accept.*`, `eval.robustness`, `eval.max_images`.

## 5. Reading the outputs
* Box colour = severity (yellow low, orange medium, red high); tinted area = predicted mask; green boxes in failure images = ground truth.
* `urgency_ranking.csv`: one row per road segment, sorted; `priority` P1/P2/P3.
* `reports/run_info_*.txt`: exact configuration, Java/OS version and model checksums of the run.

## 6. Troubleshooting
* `model not found` → run training/export or fix `model.*.path`.
* `test images not found` → run `training/prepare_data.py` (or unzip the Colab outputs).
* Slow on CPU → `--pipeline.segmenter=none` or `--pipeline.detector=yoloseg`; set `threads`.
