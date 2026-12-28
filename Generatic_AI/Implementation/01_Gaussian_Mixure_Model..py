import numpy as np
from sklearn.datasets import make_moons
from sklearn.mixture import GaussianMixture

# 1. Real data: 1000 points shaped like two interleaving half-moons
X, _ = make_moons(n_samples=1000, noise=0.08, random_state=42)

# 2. Learn p(X) as mixture of 8 Gaussian blobs
gmm = GaussianMixture(n_components=8, covariance_type="full", random_state=42)
gmm.fit(X)

# 3. Sample brand-new points from the learned distribution
X_new, componet_ids = gmm.sample(500)

# 4. Chech how likely the real data is under the model
print("average log-likelihood of real data:", gmm.score(X))
print("generated array shape:", X_new.shape)
