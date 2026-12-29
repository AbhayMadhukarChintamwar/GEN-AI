# KL divergence, closed form versus Monte Carlo

import torch
from torch.distributions import Normal, kl_divergence

p = Normal(torch.tensor(0.0), torch.tensor(1.0))
q = Normal(torch.tensor(1.0), torch.tensor(2.0))

# Closed-form KL(p||q) for two Gaussians
print("closed form :", kl_divergence(p, q).item())

# Monte-Carlo estimate: average of log p(z) - log q(z) over samples z ~ p
z = p.sample((20000,))
print("Monte Carlo :", (p.log_prob(z) - q.log_prob(z)).mean().item())

# KL is not symmentric

print("KL(q || p :", kl_divergence(q, p).item())
