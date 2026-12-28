import torch

torch.manual_seed(0)
# "Real" data: true mean = 7.0, true standard deviation = 2.5
data = torch.randn(2000) * 2.5 + 7.0
# Learnable parameters of the model
mu = torch.zeros(1, requires_grad=True)
log_sigma = torch.zeros(
    1, requires_grad=True
)  # sigma = exp(log_sigma) is always positive
optimizer = torch.optim.Adam([mu, log_sigma], lr=0.05)
for step in range(600):
    optimizer.zero_grad()
    dist = torch.distributions.Normal(mu, log_sigma.exp())
    nll = -dist.log_prob(data).mean()  # negative log-likelihood
    nll.backward()
    optimizer.step()
    if step % 100 == 0:
        print(
            step,
            round(nll.item(), 4),
            round(mu.item(), 3),
            round(log_sigma.exp().item(), 3),
        )
print("estimated mean:", mu.item())
print("estimated std :", log_sigma.exp().item())
# Generate new data from the learned model
new_times = torch.distributions.Normal(mu, log_sigma.exp()).sample((5,))
print(new_times.flatten())
