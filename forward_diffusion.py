
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

torch.manual_seed(42)

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load one CIFAR-10 image
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

image, label = dataset[0]

x0 = image.unsqueeze(0).to(device)

# Diffusion configuration
T = 1000

beta = torch.linspace(
    0.0001, 0.02, T, device=device
)

alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)


def forward_diffusion(x0, t):
    """
    Add Gaussian noise to an image
    at timestep t.
    """

    noise = torch.randn_like(x0)

    a_bar = alpha_bar[t]

    noisy_image = (
        torch.sqrt(a_bar) * x0
        +
        torch.sqrt(1.0 - a_bar) * noise
    )

    return noisy_image, noise


# Select different timesteps
timesteps = [0, 100, 300, 600, 999]

fig, axes = plt.subplots(
    1, len(timesteps),
    figsize=(15, 3)
)

for i, t in enumerate(timesteps):

    noisy, noise = forward_diffusion(x0, t)

    # Convert normalized image to [0, 1]
    display_image = (
        noisy[0].detach().cpu().permute(1, 2, 0)
        .clamp(-1, 1) + 1
    ) / 2

    axes[i].imshow(display_image.numpy())
    axes[i].set_title(f"t = {t}")
    axes[i].axis("off")

plt.tight_layout()
plt.show()
