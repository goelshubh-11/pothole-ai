# Dataset card

## Sources and licensing
| Source | Content | Format | Licence / terms | How obtained |
|---|---|---|---|---|
| Ultralytics Crack-Seg (Roboflow Universe origin) | 4 029 road/wall crack images, polygon masks, class `crack` | YOLO-seg | distributed by Ultralytics in their dataset docs; check the source's Roboflow licence before commercial use | `https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip` |
| Roboflow "pothole segmentation" (Hugging Face mirror `manot/pothole-segmentation`) | ~820 road images, pothole polygons | COCO | Roboflow Universe project page lists CC BY 4.0 – attribution required | `https://huggingface.co/datasets/manot/pothole-segmentation` |
| Simulated GPS + segment histories | test-route poses, noisy GPS tags, 24-month condition series | CSV | generated (CC0) by `prepare_data.py`, seed 42 | — |

Any other pothole dataset in YOLO-seg or COCO format can be used with `--pothole-dir`. For a production
deployment, add images from the city's own dash-cams (different cameras, Indian road texture, monsoon).

## Curation pipeline (`training/prepare_data.py`)
1. Label unification: `0 = pothole`, `1 = crack`; COCO polygons → normalised YOLO polygons; bbox-only annotations become 4-point polygons.
2. Images without any label are dropped (the crack set contains a few).
3. Class balance / budget: crack images capped (default 1 500, random, seeded).
4. **De-duplication:** 64-bit perceptual hash (pHash); Hamming ≤ 2 → duplicate, dropped.
5. **Near-duplicate grouping:** Hamming ≤ 8 → same group (union-find). Roboflow exports contain augmented copies of the same photo; grouping keeps them in one split.
6. **Leakage-safe split:** groups (not images) assigned 70/15/15 per source. The script asserts no group spans train and test and reports the minimum pHash distance between any two images in different splits (must exceed 8).
7. **Severity labels:** per-instance damaged-area fraction (shoelace area of the polygon / image area); bands = tertiles on the *training* split, per class → `severity_thresholds.properties` used identically by Java.
8. Exports: YOLO dataset + `data.yaml`, 16×16 grey patches for the Java fundamentals, 96×96 crops for the CNN classifiers, `test_meta.csv` (simulated poses: 3–5 frames per road segment, 15 m apart, around Dehradun Clock Tower; GPS noise σ = 3 m with 5 % 12 m outliers) and `segment_history.csv`.

Statistics of the actual run are written to `results/01_dataset.md` and `results/dataset_stats.json`; sample mosaic `results/figures/dataset_samples.jpg`.

## Known biases and gaps
* Crack images include walls and close-ups; pothole images are mostly from foreign roads with dry weather.
* Potholes are fewer than cracks even after capping → per-class AP is reported, never only the mean.
* No night or heavy-rain images: robustness is measured with synthetic corruptions only.
* Severity is area-based; two potholes of equal area but different depth get the same band.
