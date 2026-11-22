# Viva preparation — likely questions and answers

The panel tests individual understanding, mathematical reasoning and honest interpretation (FAQ Q24).
Answer in 2–3 sentences, then point to the evidence (file or slide).

## Where things are in the code (FAQ Q18: "navigate key code")

| question | file |
|---|---|
| How is the data split without leakage? | `training/prepare_data.py` → `group_items`, `grouped_split` |
| How is a detector fine-tuned? | `training/train_torchvision.py` → `build` (head replacement), training loop |
| YOLO training | `training/train_yolo.py` |
| How does Java run a model? | `src/main/java/com/roadai/infer/OnnxModel.java`, `DetectorBackend.java` |
| YOLO output decoding, NMS, masks | `infer/YoloSegDecoder.java`, `infer/Nms.java` |
| Severity | `infer/Severity.java`; thresholds `models/calibration.properties` |
| Geotag | `infer/Geo.java` (`Camera.groundPoint`, `locate`) |
| mAP / F1 | `eval/Metrics.java` (`averagePrecision`, `macroF1`) |
| Calibration on validation | `eval/Calibrator.java` |
| Backprop written by hand | `nn/Dense.java` (`backward`), `nn/Mlp.java` |
| Optimisers | `nn/Optimizer.java` (SGD, Momentum, Nesterov, Adam) |
| SVD, broadcasting | `tensor/Linalg.java`, `tensor/Tensor.java` (`zip`, `broadcastShape`) |
| Oja / RBM | `learning/Hebbian.java`, `learning/Rbm.java` |
| LSTM / VAE / GAN | `training/train_lstm.py`, `training/train_generative.py` |

## Data and methodology

**Why group near-duplicates before splitting?** Roboflow datasets contain augmented copies of the same photo. A random split puts copies in both train and test, so the test measures memory, not generalisation. I group images whose perceptual hashes differ by ≤ 8 bits and split whole groups; the closest cross-split pair differs by 10 bits.

**Why is the test set unbalanced (199 crack, 44 pothole images)?** That is the natural ratio of the two sources after capping cracks at 1 500. That's why I report per-class AP, never only the mean, and why the Java evaluator interleaves classes when it uses a subset.

**How were severity labels made?** There is no public severity label, so I defined a measurable proxy: damaged area as a fraction of the image, banded by training-set tertiles. It ignores depth, which is a stated limitation.

**Why calibrate on validation, not test?** Choosing a threshold on test data leaks test information into the model, and the reported score becomes optimistic. The test split was used once, at the end.

## Architecture and training

**What is pretrained, what did you train?** Detectors start from COCO weights and the classifiers from ImageNet weights. I replaced the class heads with 3 outputs (background, pothole, crack) and fine-tuned: all layers for YOLO, the top three ResNet stages + FPN + heads for RetinaNet and Faster R-CNN. The LSTM, VAE, GAN and all Java models are trained from scratch.

**Why does pretraining help?** Early layers learn generic edges and textures that transfer; with 1 257 images a 32 M-parameter detector trained from scratch would overfit.

**RetinaNet vs Faster R-CNN vs YOLO?** Faster R-CNN is two-stage: the RPN proposes regions, then RoIAlign + a head classifies each. RetinaNet is one-stage, with dense anchors on FPN levels and focal loss to handle class imbalance. YOLOv8 is one-stage and anchor-free, predicting box distances per grid cell; the seg variant adds 32 prototype masks combined by per-instance coefficients.

**Why not R-CNN / Fast R-CNN?** They are Faster R-CNN's predecessors and use external selective-search proposals. R-CNN runs a CNN on every proposal; Fast R-CNN shares one feature map but still needs selective search. Both are slower with no accuracy gain, so Faster R-CNN represents the family.

**How do YOLO masks work?** The network outputs 32 prototype masks for the image plus 32 coefficients per detection. Instance mask = sigmoid(coefficients · prototypes), cropped to the box (see `YoloSegDecoder.instanceMask`).

**What is NMS?** Non-maximum suppression: sort detections by score, keep the best, remove same-class boxes overlapping it with IoU > 0.5, repeat.

## Mathematics (FAQ Q9)

**Cross-entropy gradient?** For softmax outputs p and one-hot y, L = −Σ y log p and ∂L/∂z = p − y.

**Backpropagation?** The chain rule layer by layer: δˡ = (Wˡ⁺¹)ᵀ δˡ⁺¹ ⊙ f′(zˡ), ∂L/∂Wˡ = δˡ (aˡ⁻¹)ᵀ. I verified my Java implementation against central differences (max relative error 4.7 × 10⁻⁹).

**Focal loss?** FL = −α (1 − pₜ)^γ log pₜ. With γ = 2 an easy example with pₜ = 0.9 has its loss multiplied by 0.01, so training focuses on the hard examples.

**Momentum vs Nesterov?** Momentum: v ← μv − η∇L(w), w ← w + v (velocity smooths noisy gradients). Nesterov evaluates the gradient at the look-ahead point w + μv, which corrects earlier. In my experiment Nesterov reached the lowest loss (0.276) and best test accuracy (0.796).

**Why does zero initialisation fail?** All hidden units compute the same output and receive the same gradient, so symmetry is never broken and the network acts as one unit (43 % accuracy).

**Sigmoid vs tanh vs ReLU vs step?** Step has zero derivative almost everywhere, so no gradient flows (56 %). Sigmoid saturates (max derivative 0.25) and is not zero-centred. Tanh is zero-centred (max derivative 1). ReLU does not saturate for positive inputs and trained best (79.8 %).

**LSTM gates?** Forget, input and output gates are sigmoids in (0, 1) deciding how much to keep, write and expose. The candidate g = tanh(…) in (−1, 1) is what gets written. The cell state c = f ⊙ c + i ⊙ g carries information with additive updates, which avoids vanishing gradients.

**VAE?** The encoder outputs μ and log σ²; z = μ + σ ⊙ ε keeps sampling differentiable (reparameterisation). Loss = reconstruction + KL to N(0, I), which keeps the latent space smooth enough to sample new crops.

**GAN?** The generator makes fakes, the discriminator separates real from fake, and they play a minimax game. Conditioning on the class label lets me generate labelled pothole, crack and intact crops.

**Oja's rule?** Hebbian Δw = ηyx grows without bound. Oja adds a decay −ηy²w, which keeps ‖w‖ = 1, and w converges to the first principal component (cos = 1.000 in my run).

## Metrics and results (FAQ Q14)

**What is mAP@0.5?** For each class, sort detections by confidence and compute precision and recall as the threshold drops; AP is the area under that curve. A detection is correct if IoU ≥ 0.5 with an unmatched true box. mAP averages the two classes.

**Why is Python mAP (0.70) higher than Java (0.61) for YOLO?** Ultralytics' validator integrates the PR curve down to confidence 0.001 and uses its own matching; Java evaluates at the deployment threshold 0.40 that I calibrated on validation. The Java number is what a user would get.

**Why is pothole AP (0.40) so much lower than crack AP (0.82)?** There are 208 pothole training images vs 1 049 crack images, and 32 of the 63 missed potholes cover less than 1 % of the frame (small, far away).

**Is there overfitting?** In the low-data MLP study (20 samples per class) training accuracy is 100 % vs 58 % validation; augmentation cut the gap from 0.42 to 0.23. ResNet-18 without augmentation reached 99.9 % train vs 96.6 % test. For the detectors I selected the epoch with the best validation mAP (early stopping).

**Did synthetic data help?** With 10 % of the real crops, GAN samples raised accuracy from 88.9 % to 91.8 % and VAE samples to 90.6 %. With all real data the gain is negligible.

**Why NO-GO?** It is the rule I fixed before seeing results: severity F1 is a critical test, and 0.50 < 0.55. Severity is right on 65.5 % of detected defects, but missed small potholes count as wrong. Detection, masks, geotags and latency pass, so the system is usable as decision support with an inspector setting severity.

**What would you do next?** Label local Dehradun frames (small potholes, monsoon, night), add depth (stereo) for true severity, and validate geotags with real GNSS logs.

## Integrity (FAQ Q19)

**Did you use AI?** Yes, and it is disclosed in the report. An AI assistant drafted code scaffolding and documentation. I ran every experiment on Colab and reviewed the results. One example of reviewing rather than trusting output: the first Java evaluation used an alphabetical subset with only one pothole image, so it was redone on the full balanced test split before reporting. (Make sure this is true before you say it: go through every file in the code map once.)
