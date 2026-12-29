# Training an autoencoder on MNIST digits

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"


train_set = datasets.MNIST(
    "data", train=True, download=True, transform=transforms.ToTensor()
)
loader = DataLoader(train_set, batch_size=128, shuffle=True)


class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z).view(-1, 1, 28, 28)


model = AutoEncoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()


for epoch in range(5):
    running = 0.0
    for images, _ in loader:
        images = images.to(device)
        recon = model(images)
        loss = loss_fn(recon, images)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running += loss.item() * images.size(0)
    print(f"epoch {epoch + 1} loss {running / len(train_set):.5f}")


# Using the trained model as an anomaly detector


@torch.no_grad()
def anomaly_score(images):
    images = images.to(device)
    recon = model(images)
    return ((recon - images) ** 2).flatten(1).mean(dim=1)  # one score pe image


test_set = datasets.MNIST(
    "data", train=False, download=True, transform=transforms.ToTensor()
)

batch, _ = next(iter(DataLoader(test_set, batch_size=8)))

normal_scores = anomaly_score(batch)
weird_scores = anomaly_score(torch.rand_like(batch))  # random noise images
print("digits :", normal_scores.mean().item())
print("noise :", weird_scores.mean().item())  # should be much larger
