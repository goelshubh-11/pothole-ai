# Neural-network fundamentals (pure Java)


## 1. Tensor sandbox

Reshape re-interprets the same row-major buffer with new strides. arange(24) as shape [2,3,4] has strides [12, 4, 1]; reshape(4,-1) infers -1 = 6 with no copy:

```
Tensor[4, 6]
  [   0.000   1.000   2.000   3.000   4.000   5.000 ]
  [   6.000   7.000   8.000   9.000  10.000  11.000 ]
  [  12.000  13.000  14.000  15.000  16.000  17.000 ]
  [  18.000  19.000  20.000  21.000  22.000  23.000 ]

```

Broadcasting: image [3,2,2] minus per-channel mean [3,1,1] -> [3,2,2]. The size-1 dims get stride 0, so each channel mean is reused over H and W (exactly how ImageNet normalisation is applied before the ResNet backbone).

```
image =
Tensor[3, 2, 2]
  [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
mean =
Tensor[3, 1, 1]
  [1.5, 5.5, 9.5]
image - mean =
Tensor[3, 2, 2]
  [-1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5]

```

```
[2,1] + [1,3] -> outer sum [2,3]
Tensor[2, 3]
  [  11.000  21.000  31.000 ]
  [  12.000  22.000  32.000 ]

```

Inner product <a,b> = sum a_i b_i. Cosine similarity of mean-centred patches: pothole-vs-pothole = 0.315, pothole-vs-crack = -0.072. A dense layer computes exactly these inner products between its weight rows and the input.

Dense layer as matmul: X[3,256] x W^T[256,4] = Z[3,4]; Z[i,j] is the inner product of sample i with neuron j.

```
Tensor[3, 4]
  [  -0.351  -0.232   1.082  -0.258 ]
  [  -0.041  -0.123   1.149   0.148 ]
  [  -0.181  -0.331   0.581  -0.269 ]

```

SVD A = U S V^T (one-sided Jacobi, implemented in Linalg.svd). Keeping the top-k singular values gives the best rank-k approximation (Eckart-Young). Road texture is high-rank noise, while potholes and cracks are captured by the leading components.

| rank k | energy kept | relative error |
|---|---|---|
| 1 | 0.9244 | 0.2749 |
| 4 | 0.9701 | 0.1728 |
| 8 | 0.9813 | 0.1367 |
| 16 | 0.9905 | 0.0974 |
| 32 | 0.9978 | 0.0470 |
| 64 | 1.0000 | 0.0000 |

![Rank-k reconstructions of a road mosaic](svd_reconstruction.png)

![Singular value spectrum (log scale)](svd_spectrum.svg)

Full-rank reconstruction error ||A - USV^T|| / ||A|| = 9.89e-15 (sanity check).


## 2. Numerical gradient checking

Analytic backprop gradients vs central differences (L(w+h)-L(w-h))/2h with h=1e-5, MLP 256-16-3 (tanh):

| parameter | coords checked | max relative error | result (<1e-5) |
|---|---|---|---|
| W256x16 | 205 | 4.70e-09 | PASS |
| b16 | 16 | 9.68e-11 | PASS |
| W16x3 | 48 | 1.57e-09 | PASS |
| b3 | 3 | 2.14e-12 | PASS |

Patch data source: train=synthetic(seed=42) (600), val=150, test=150. Classes: intact / pothole / crack.


## 3. McCulloch-Pitts and sigmoid neurons

MP units: fixed +/-1 weights and threshold, no learning. AND(theta=2), OR(theta=1), NAND(w=-1,-1, theta=-1):

| x1,x2 | AND | OR | NAND |
|---|---|---|---|
| 0,0 | 0 | 0 | 1 |
| 0,1 | 0 | 1 | 1 |
| 1,0 | 0 | 1 | 1 |
| 1,1 | 1 | 1 | 0 |

A two-layer MP circuit encoding the inspector rule 'pothole if dark AND (rough OR rim edge)':

| dark | rough | rim | alarm |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 0 | 0 | 1 | 0 |
| 0 | 1 | 0 | 0 |
| 0 | 1 | 1 | 0 |
| 1 | 0 | 0 | 0 |
| 1 | 0 | 1 | 1 |
| 1 | 1 | 0 | 1 |
| 1 | 1 | 1 | 1 |

XOR cannot be produced by one MP/threshold unit (not linearly separable) - this motivates hidden layers.

Sigmoid neuron y = sigma(w.x+b) on [darkness, edge energy, min-intensity] descriptors, batch GD with dL/dz = y - t: test accuracy 0.950, learned w = [-2.29, 1.63, 9.67], b = -6.93.

![Sigmoid neuron loss curve](sigmoid_neuron_loss.svg)


## 4. Multilayer feed-forward baseline (backpropagation)

Parameters are learned by backprop; hyperparameters are fixed before training. Both are tracked:

| parameter block | count |
|---|---|
| layer0.W (64x256) | 16384 |
| layer0.b (64) | 64 |
| layer1.W (32x64) | 2048 |
| layer1.b (32) | 32 |
| layer2.W (3x32) | 96 |
| layer2.b (3) | 3 |
| TOTAL learnable parameters | 18627 |

| key | value |
|---|---|
| layer sizes | [256, 64, 32, 3] |
| hidden activation | RELU |
| initialisation | HE |
| optimizer | momentum |
| learning rate | 0.02 |
| batch size | 32 |
| epochs | 30 |
| L2 lambda | 1.0E-4 |
| dropout | 0.0 |
| standardize inputs | true |
| augmentation | false |
| seed | 42 |

Test accuracy 0.833 (best val 0.833) in 1096 ms.

![Train/val accuracy](mlp_curves.svg)

![Test confusion matrix](mlp_confusion.svg)

![First 16 hidden-unit weight vectors reshaped to 16x16 (learned detectors)](mlp_first_layer_weights.png)


## 5a. Optimiser comparison: batch GD vs SGD vs Momentum vs Nesterov

| optimiser | lr | final train loss | best val acc | test acc | time |
|---|---|---|---|---|---|
| Batch GD (full batch) | 0.1 | 0.3045 | 0.700 | 0.773 | 1034 ms |
| SGD (batch 16) | 0.01 | 0.0553 | 0.793 | 0.773 | 1067 ms |
| Momentum 0.9 | 0.01 | 0.0010 | 0.847 | 0.840 | 1102 ms |
| Nesterov 0.9 | 0.01 | 0.0010 | 0.847 | 0.833 | 1123 ms |

![Loss curves (log scale). Momentum/Nesterov accumulate velocity and converge faster than plain SGD at the same lr.](optimizers.svg)


## 5b. Ablations: initialisation, normalisation, regularisation, augmentation

| configuration | train n | train acc | val acc | test acc | gap (train-val) |
|---|---|---|---|---|---|
| baseline (He init, standardised, L2=1e-4) | 600 | 1.000 | 0.827 | 0.833 | +0.173 |
| init = ZERO | 600 | 0.333 | 0.333 | 0.333 | +0.000 |
| init = SMALL_RANDOM (0.01) | 600 | 0.997 | 0.787 | 0.793 | +0.210 |
| init = XAVIER | 600 | 1.000 | 0.820 | 0.847 | +0.180 |
| no input standardisation | 600 | 0.850 | 0.713 | 0.800 | +0.137 |
| small data (20/class), no regularisation | 60 | 1.000 | 0.673 | 0.660 | +0.327 |
| small data + L2 1e-3 + dropout 0.3 | 60 | 1.000 | 0.633 | 0.680 | +0.367 |
| small data + augmentation | 60 | 1.000 | 0.767 | 0.807 | +0.233 |
| small data + L2 + dropout + augmentation | 60 | 0.983 | 0.740 | 0.727 | +0.243 |

![Generalisation gap; R6-R9 show how L2/dropout/augmentation shrink overfitting on 20 samples/class.](ablation_gap.svg)

Zero init leaves all hidden units identical (symmetry is never broken), so the network behaves like a single unit.


## 9a. Step vs sigmoid vs tanh (vs ReLU)

![step / sigmoid / tanh](activations.svg)

![Derivatives: step is 0 almost everywhere (no gradient signal); sigmoid peaks at 0.25, tanh at 1.0](activation_derivs.svg)

| hidden activation | best val acc | test acc |
|---|---|---|
| STEP | 0.587 | 0.520 |
| SIGMOID | 0.760 | 0.780 |
| TANH | 0.733 | 0.800 |
| RELU | 0.853 | 0.847 |

![With STEP hidden units only the output layer learns (hidden gradients are 0).](activation_training.svg)


## 6. Hebbian, modified Hebbian (Oja), competitive, error-correction and Boltzmann learning

Plain Hebb dw = eta*y*x: ||w|| grows to 1.91e+05 (unstable). Oja dw = eta*y*(x - y*w): ||w|| -> 1.000 and |cos(w, PC1)| = 0.9997, i.e. it performs online PCA (PC1 from power iteration on the covariance).

![Hebbian growth vs Oja normalisation](hebb_norm.svg)

![Oja converges to PC1](oja_alignment.svg)

Competitive (winner-take-all, 3 prototypes, unsupervised): cluster purity vs true labels = 0.672 (chance = 0.333).

![Competitive-learning prototypes over the patch descriptor space](competitive.svg)

Error-correction rules on pothole-vs-intact descriptors: perceptron test acc 1.000, LMS/delta test acc 0.980.

![Perceptron and delta-rule error per epoch](error_correction.svg)

RBM 256-32 trained by CD-1 on intact road only. Mean free energy F(v): intact -16.0, pothole 40.7, crack -6.6. Using F(v) as a damage score gives AUROC = 0.814 - an energy-based detector that needs no damage labels.

![RBM training](rbm_training.svg)

