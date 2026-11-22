#!/usr/bin/env bash
# End-to-end reproduction: data -> training (Python) -> ONNX export -> Java build, tests, benchmark, ranking.
# PROFILE=quick (default, ~2 h on a Colab T4) or PROFILE=full (~5 h)
set -euo pipefail
cd "$(dirname "$0")"
PROFILE=${PROFILE:-quick}
if [ "$PROFILE" = full ]; then YE=80; RE=20; FE=12; CE=15; VE=60; GE=100; MC=0; else YE=40; RE=12; FE=8; CE=8; VE=40; GE=60; MC=1500; fi

python training/prepare_data.py --max-crack $MC
python training/train_yolo.py --epochs $YE
python training/train_torchvision.py --arch retinanet --epochs $RE
python training/train_torchvision.py --arch fasterrcnn --epochs $FE
python training/train_lstm.py
python training/train_generative.py --epochs-vae $VE --epochs-gan $GE
# CNN benchmark + ablations
python training/train_classifier.py --arch resnet18  --epochs $CE
python training/train_classifier.py --arch googlenet --epochs $CE
python training/train_classifier.py --arch resnet18  --epochs $CE --no-aug
python training/train_classifier.py --arch resnet18  --epochs $CE --train-frac 0.1 --tag low_data_real_only
python training/train_classifier.py --arch resnet18  --epochs $CE --train-frac 0.1 --synthetic vae --tag low_data_plus_vae
python training/train_classifier.py --arch resnet18  --epochs $CE --train-frac 0.1 --synthetic gan --tag low_data_plus_gan
if [ "$PROFILE" = full ]; then
  for o in sgd nesterov adam; do python training/train_classifier.py --arch resnet18 --epochs $CE --optimizer $o; done
  python training/train_yolo.py --epochs $YE --no-mosaic --name seg_nomosaic
fi
python training/conv_viz.py
python training/export_onnx.py

# Java application: build + unit tests, then evaluation on the deployment runtime
mvn -q -B package
java -jar target/pothole-ai.jar all ${JAVA_ARGS:-}
echo "Open reports/index.html, reports/benchmark/index.html and results/*.md"
