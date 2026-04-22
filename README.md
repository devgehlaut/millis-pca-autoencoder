# PCA vs Autoencoder: OOD Generalisation in Low-Dimensional Compression

Reproduces the core finding of Zang, Medvidović, Millis et al. (2024) on a 
synthetic dataset: linear PCA generalises better out-of-distribution than a 
nonlinear autoencoder when compressing high-dimensional data with low-dimensional 
structure.

**Key result:** Despite being less expressive, PCA achieves lower reconstruction 
error on held-out test data — matching the paper's finding that PCA outperforms 
autoencoders for compressing the two-particle vertex function out-of-distribution.

**Connection to the paper:** Zang et al. compress vertex functions from functional 
renormalization group calculations of the 2D Hubbard model using PCA and a 
convolutional autoencoder. They find PCA dominant OOD with only 10-20 principal 
components needed. This repo demonstrates the same phenomenon on a tractable 
synthetic manifold.

## Run
```bash
pip install torch scikit-learn matplotlib numpy
python pca_vs_ae.py
```

## Result
PCA reconstruction error (OOD) < Autoencoder reconstruction error (OOD).
Plot saved to pca_vs_ae.png.

## Reference
Zang et al., "Machine learning-based compression of quantum many body physics: 
PCA and autoencoder representation of the vertex function", arXiv:2403.15372