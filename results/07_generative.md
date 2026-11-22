# Generative models (VAE / cGAN)

training crops: 3117 (intact=1252, pothole=542, crack=1323)
VAE final recon MSE/img 80.1, KL 19.75; cGAN final D loss 0.689, G loss 3.541
PCA of VAE latent means: first two components explain 31.9% of latent variance
synthetic crops written: 300 per class per model -> data/processed/synthetic/{vae,gan}/

Use in the classifier ablation: train_classifier.py --train-frac 0.1 --synthetic vae|gan
