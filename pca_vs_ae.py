import torch
import torch.nn as nn
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

# Synthetic data: 2D structure hidden in 50D space
# Mirrors their setup: low-dim physics hidden in high-dim vertex function
t = torch.linspace(0, 2 * np.pi, 1000)
z = torch.stack([torch.sin(t), torch.cos(t)], dim=1)
A = torch.randn(2, 50)
X = (z @ A + 0.01 * torch.randn(1000, 50)).float()

# Train/test split — test is OOD (different part of manifold)
X_train, X_test = X[:800], X[800:]

# --- PCA ---
pca = PCA(n_components=2)
pca.fit(X_train.numpy())
X_test_reconstructed = pca.inverse_transform(pca.transform(X_test.numpy()))
pca_error = np.mean((X_test.numpy() - X_test_reconstructed) ** 2)

# --- Autoencoder ---
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(50, 16), nn.ReLU(),
            nn.Linear(16, 2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 16), nn.ReLU(),
            nn.Linear(16, 50)
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

model = Autoencoder()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(1000):
    optimizer.zero_grad()
    loss = nn.MSELoss()(model(X_train), X_train)
    loss.backward()
    optimizer.step()
    if epoch % 200 == 0:
        print(f"Epoch {epoch}, loss: {loss.item():.6f}")

with torch.no_grad():
    ae_error = nn.MSELoss()(model(X_test), X_test).item()

print(f"\nPCA OOD reconstruction error:        {pca_error:.6f}")
print(f"Autoencoder OOD reconstruction error: {ae_error:.6f}")
print(f"PCA wins OOD: {pca_error < ae_error}")

# Plot latent spaces
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

pca_latent = pca.transform(X_test.numpy())
axes[0].scatter(pca_latent[:, 0], pca_latent[:, 1], s=5)
axes[0].set_title(f"PCA latent space (OOD error: {pca_error:.4f})")

with torch.no_grad():
    ae_latent = model.encoder(X_test).numpy()
axes[1].scatter(ae_latent[:, 0], ae_latent[:, 1], s=5, color='orange')
axes[1].set_title(f"AE latent space (OOD error: {ae_error:.4f})")

plt.tight_layout()
plt.savefig("pca_vs_ae.png", dpi=150)
plt.show()