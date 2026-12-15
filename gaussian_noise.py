import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:",
          round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
          "GB")


import torch
import matplotlib.pyplot as plt

# Reproducibility
torch.manual_seed(42)

# Generate standard Gaussian noise
noise = torch.randn(1, 1, 32, 32)

print("Tensor shape:", noise.shape)
print("Mean:", noise.mean().item())
print("Standard deviation:", noise.std().item())

# Visualize noise
plt.figure(figsize=(5, 5))
plt.imshow(noise[0, 0].numpy(), cmap="gray")
plt.title("Standard Gaussian Noise")
plt.axis("off")
plt.show()
