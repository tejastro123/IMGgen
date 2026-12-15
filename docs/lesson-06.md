# IMAGEGEN-AI — Lesson 06

## Complete Diffusion U-Net: Encoder–Decoder, Residual Blocks, Attention, and Skip Connections

| Document field | Value |
|---|---|
| Project | IMAGEGEN-AI / IMAGEGEN-D1 |
| Phase | 01 — Mathematical and architectural foundations |
| Lesson | 06 |
| Level | Advanced undergraduate / graduate research preparation |
| Primary framework | PyTorch |
| Target task | Unconditional DDPM noise prediction |
| Dataset benchmark | CIFAR-10, 32 × 32 RGB |
| Hardware target | NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM |
| Primary deliverable | A tested, time-conditioned diffusion U-Net |
| Prerequisites | Lessons 01–05; PyTorch tensors, convolution, autograd, DDPM forward process and epsilon loss |

---

## 1. Research purpose

Lessons 01–03 developed the generative-model and DDPM mathematics. Lesson 04 introduced a compact timestep-conditioned denoiser. Lesson 05 developed the multi-scale CNN building blocks. This lesson integrates those ideas into a complete encoder–decoder U-Net suitable for the first CIFAR-10 DDPM training experiment.

The network does **not** directly generate an image in one forward pass. Its task is to estimate the Gaussian noise added to a training image at a sampled diffusion index. A separate reverse-diffusion sampler will later use those estimates repeatedly to synthesize an image.

The central model contract is:

\[
\epsilon_\theta : (x_t,t) \longrightarrow \widehat{\epsilon}
\]

with

\[
x_t,\widehat{\epsilon}\in\mathbb{R}^{B\times3\times32\times32}.
\]

The predicted noise must have exactly the same shape as the noisy input and the sampled target noise.

### 1.1 Learning objectives

By the end of this lesson, you should be able to:

1. Explain the contracting and expanding paths of a U-Net.
2. Explain why encoder features are passed to matching decoder resolutions.
3. Derive and implement timestep embeddings.
4. Implement residual blocks with additive time conditioning.
5. Explain spatial self-attention and its quadratic dependence on token count.
6. Trace tensor dimensions through every U-Net stage.
7. Connect the U-Net output to the DDPM epsilon-prediction objective.
8. Profile parameters and intermediate feature-map shapes.
9. Run reproducible shape, gradient, and training-smoke tests.
10. Make an evidence-based choice of model width and attention resolution under a 6 GB VRAM constraint.

### 1.2 What this lesson does not claim

Passing architectural tests proves that the implementation is dimensionally and computationally functional. It does not prove that the model has learned a useful image distribution. Image quality requires actual training, reverse sampling, and suitable evaluation. This lesson does not yet implement reverse sampling, EMA, class/text conditioning, FID evaluation, or a tuned production training system.

---

## 2. Architecture at a glance

![IMAGEGEN-D1 U-Net architecture](outputs/architecture_diagram.png)

The implementation contains five conceptual subsystems:

1. **Time-conditioning pathway:** sinusoidal embedding followed by an MLP.
2. **Contracting path:** residual blocks, optional attention, and stride-2 downsampling.
3. **Bottleneck:** residual block, spatial attention, residual block.
4. **Expanding path:** upsampling, skip-feature concatenation, residual blocks, and optional attention.
5. **Prediction head:** normalization, activation, and a final convolution producing three noise channels.

For the default CIFAR-10 configuration:

| Level | Spatial dimensions | Channels | Residual blocks | Attention |
|---|---:|---:|---:|---|
| Encoder 0 | 32 × 32 | 32 | 2 | No |
| Encoder 1 | 16 × 16 | 64 | 2 | Yes |
| Encoder 2 | 8 × 8 | 128 | 2 | Yes |
| Bottleneck | 8 × 8 | 128 | 2 | Yes |
| Decoder 2 | 8 × 8 | 128 | 2 | Yes |
| Decoder 1 | 16 × 16 | 64 | 2 | Yes |
| Decoder 0 | 32 × 32 | 32 | 2 | No |
| Output | 32 × 32 | 3 | — | No |

The model uses three resolution levels. There is no additional downsampling after the 8 × 8 encoder level; the bottleneck operates at 8 × 8. Attention is deliberately omitted at the full 32 × 32 level.

---

## 3. Mathematical and architectural foundations

### 3.1 Noisy-image input and timestep

A training image is normalized to \([-1,1]\) and represented in channels-first format:

\[
x_0\in\mathbb{R}^{B\times3\times32\times32}.
\]

For a batch of size \(B\), select one diffusion index per image:

\[
t=(t_1,\ldots,t_B),\qquad t_i\in\{0,\ldots,T-1\}.
\]

**Index convention:** code uses zero-based tensor indices. Code index `t=0` selects the first noising transition in the paper's one-based notation. The clean image remains denoted \(x_0\); it is not represented by a code timestep index.

The forward process produces:

\[
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,I).
\]

The model must know the noise level because the same corrupted-looking image can require different denoising behaviour at different diffusion indices.

### 3.2 Sinusoidal timestep embedding

A scalar timestep is not directly informative to a convolutional network. We map it to a vector of periodic features. For embedding dimension \(d\), a common construction is:

\[
\omega_i=10000^{-i/(d/2-1)},
\]

\[
e_{2i}(t)=\sin(t\omega_i),\qquad
 e_{2i+1}(t)=\cos(t\omega_i).
\]

The implementation in `src/imagegen/models/embeddings.py` computes a frequency bank and concatenates sine and cosine features. If the requested embedding dimension is odd, it appends one zero-valued component so the output has the exact configured dimension.

For the default configuration:

- Base channels: 32
- Time embedding dimension: 128
- Time MLP: 128 → 512 → 128

The MLP output is the shared time-conditioning vector used by all residual blocks.

### 3.3 Time-conditioned residual block

A residual block maps an input feature tensor to a new feature tensor while retaining a direct shortcut path. Let \(h\) denote the intermediate feature tensor and \(e_t\) the time embedding. The implemented operation is:

\[
h_1=\operatorname{Conv}_{3\times3}
  \left(\operatorname{SiLU}(\operatorname{GN}(x))\right),
\]

\[
h_2=h_1+W_t e_t,
\]

where the projection \(W_t\) produces one bias per output channel and is broadcast over the spatial dimensions. The second convolutional path is:

\[
h_3=\operatorname{Conv}_{3\times3}
 \left(\operatorname{Dropout}(\operatorname{SiLU}(\operatorname{GN}(h_2)))\right),
\]

and the block output is:

\[
y=h_3+S(x).
\]

Here, \(S\) is the identity when input and output channels agree, or a 1 × 1 convolution when they differ.

**Why residual connections?** The shortcut provides a direct path for information and gradients. It also allows the convolutional branch to learn a correction to the shortcut representation rather than requiring the entire representation to be reconstructed from scratch.

**Why GroupNorm?** Group Normalization does not rely on batch-wide running statistics. This is useful when GPU memory limits the batch size. The implementation chooses the largest group count up to eight that evenly divides the channel count.

**Why SiLU?** SiLU is a smooth activation commonly used in diffusion U-Nets. It is defined as:

\[
\operatorname{SiLU}(x)=x\,\sigma(x),
\]

where \(\sigma\) is the logistic sigmoid function.

### 3.4 Spatial self-attention

Convolutions aggregate information locally. Self-attention allows a spatial position to interact directly with other positions in the same feature map.

For a feature tensor \(X\in\mathbb{R}^{B\times C\times H\times W}\), flatten the spatial dimensions into \(N=HW\) tokens. A 1 × 1 convolution produces query, key, and value projections:

\[
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.
\]

For each attention head:

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}\right)V,
\]

where \(d_h\) is the per-head feature dimension. The implementation uses PyTorch's scaled dot-product attention primitive and reshapes the result back to an image-like tensor. A projection convolution and residual addition complete the block.

#### Attention memory trade-off

The attention affinity matrix scales quadratically with token count, \(O(N^2)\), where \(N=HW\).

| Resolution | Tokens \(N\) | Pairwise entries per head |
|---|---:|---:|
| 32 × 32 | 1,024 | 1,048,576 |
| 16 × 16 | 256 | 65,536 |
| 8 × 8 | 64 | 4,096 |

Moving from 16 × 16 to 32 × 32 increases the number of pairwise entries by 16×. This is why the initial architecture applies attention at 16 × 16 and 8 × 8, not at full resolution. Fused scaled-dot-product attention may reduce intermediate memory depending on the device, dtype, and backend, but it does not remove the underlying quadratic scaling.

### 3.5 Contracting path

The contracting path extracts increasingly contextual features while reducing spatial resolution.

For each level \(l\):

1. Apply the configured number of time-conditioned residual blocks.
2. Apply attention if level \(l\) is configured for attention.
3. Save the resulting feature tensor for a decoder skip connection.
4. If this is not the deepest level, downsample using a 3 × 3 stride-2 convolution.

With channel multipliers \((1,2,4)\) and base width \(b=32\), the channel sequence is:

\[
C_l\in\{32,64,128\}.
\]

For divisible-by-two image sizes, each downsampling operation halves both spatial dimensions.

### 3.6 Bottleneck

At the deepest resolution, the network applies:

\[
\text{ResBlock}\rightarrow\text{SelfAttention}\rightarrow\text{ResBlock}.
\]

The bottleneck operates on 128 channels at 8 × 8 in the default configuration. It provides a low-resolution stage where the network can combine spatial context at a relatively modest attention cost.

### 3.7 Expanding path and skip connections

The decoder progressively restores spatial resolution. At each level, it concatenates a decoder tensor with an encoder feature map from the matching spatial resolution:

\[
h_l=\operatorname{Concat}(u_l,s_l),
\]

where \(u_l\) is the current decoder representation and \(s_l\) is the matching encoder skip feature.

Concatenation increases the channel count. The next residual block learns to fuse both sets of features. The decoder uses two residual blocks per level, with attention at the configured levels. Between levels, nearest-neighbour interpolation resizes the tensor to the exact spatial size of the next skip feature, followed by a 3 × 3 convolution.

**Why skip connections matter:** the contracting path compresses spatial information. The skip paths give the expanding path access to higher-resolution features computed before downsampling. This supports reconstruction of fine spatial structure while the bottleneck supplies broader context.

The implementation stores each residual-block output in a skip stack and consumes the stack in reverse order. Assertions detect a skip-stack underflow, unused skips, or a spatial mismatch rather than silently concatenating incompatible tensors.

### 3.8 Prediction head

The final head applies:

\[
\operatorname{Conv}_{3\times3}
(\operatorname{SiLU}(\operatorname{GN}(h))).
\]

It maps the final 32-channel representation to three output channels. There is no sigmoid or tanh on the noise prediction: Gaussian noise targets are not restricted to the normalized image range.

---

## 4. Shape trace

For batch size \(B\) and the default model, the main path is:

| Operation | Tensor shape |
|---|---|
| Input noisy image | \(B\times3\times32\times32\) |
| Stem | \(B\times32\times32\times32\) |
| Encoder level 0 | \(B\times32\times32\times32\) |
| Downsample 0 | \(B\times64\times16\times16\) |
| Encoder level 1 | \(B\times64\times16\times16\) |
| Downsample 1 | \(B\times128\times8\times8\) |
| Encoder level 2 | \(B\times128\times8\times8\) |
| Bottleneck | \(B\times128\times8\times8\) |
| Decoder level 2 | \(B\times128\times8\times8\) |
| Upsample to level 1 | \(B\times64\times16\times16\) |
| Decoder level 1 | \(B\times64\times16\times16\) |
| Upsample to level 0 | \(B\times32\times32\times32\) |
| Decoder level 0 | \(B\times32\times32\times32\) |
| Output noise estimate | \(B\times3\times32\times32\) |

The model validates that the input spatial dimensions are divisible by \(2^{L-1}\), where \(L\) is the number of channel levels. With three levels, the dimensions must be divisible by four. Upsampling targets the saved skip tensor's exact size, which avoids common odd-size mismatch errors after downsampling.

---

## 5. Connection to DDPM training

The network architecture is only one component of a diffusion model. The DDPM schedule samples a timestep and constructs the noisy image:

\[
x_t=\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\epsilon.
\]

The U-Net estimates the noise:

\[
\widehat\epsilon=\epsilon_\theta(x_t,t).
\]

The simplified epsilon-prediction loss is:

\[
\mathcal{L}_{\epsilon}=\mathbb{E}_{x_0,t,\epsilon}
\left[\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2\right].
\]

In the training code, one timestep is sampled per image in a batch, Gaussian noise is drawn with the same shape as the clean image, and the model output is compared against that exact noise tensor using mean squared error.

A low training loss is not by itself a proof of good samples. Generation quality will be evaluated after the reverse sampler is implemented and the training protocol is established.

---

## 6. Model specification and parameter profile

The default configuration in `configs/ddpm_cifar10.yaml` uses:

| Parameter | Default |
|---|---:|
| Input channels | 3 |
| Base channels | 32 |
| Channel multipliers | (1, 2, 4) |
| Residual blocks per level | 2 |
| Attention levels | 16 × 16 and 8 × 8 |
| Attention heads | 4 |
| Time embedding dimension | 128 |
| Dropout | 0.0 |
| Diffusion timesteps | 1,000 |
| Beta schedule | Linear, 0.0001 → 0.02 |
| Prediction target | Epsilon |
| Optimizer | AdamW |
| Learning rate | 0.0002 |
| Gradient clipping | 1.0 |

Measured parameter counts for this implementation are stored in `outputs/parameter_profile.csv`:

| Base channels | Channel widths | Trainable parameters | FP32 parameter storage only |
|---:|---|---:|---:|
| 8 | 8, 16, 32 | 221,091 | 0.843 MiB |
| 16 | 16, 32, 64 | 875,587 | 3.340 MiB |
| 24 | 24, 48, 96 | 1,963,491 | 7.490 MiB |
| 32 | 32, 64, 128 | 3,484,803 | 13.293 MiB |

Parameter storage is not the same as training VRAM. Training also requires gradients, optimizer states, intermediate activations, attention workspaces, data batches, and framework overhead. Use the CUDA peak-memory measurement on your own laptop before increasing batch size or model width.

### Recommended RTX 4050 starting procedure

1. Run the CPU smoke test or a small CUDA smoke test with `base_channels=16` and batch size 2.
2. Run the default width of 32 with batch size 2 and inspect peak allocated VRAM.
3. Try batch size 4, then 8 only if memory permits.
4. Use automatic mixed precision on CUDA after confirming numerical stability.
5. If memory is tight, lower batch size before changing the architecture. Use gradient accumulation to preserve the effective batch size.
6. Do not enable attention at 32 × 32 until a controlled memory experiment justifies it.

The YAML configuration starts with batch size 8 and accumulation 2 as a target configuration, not as a guarantee that every RTX 4050 laptop can run it. Thermal limits, shared GPU memory, display usage, drivers, and other processes affect available memory.

---

## 7. Repository map

```text
IMAGEGEN-AI-Lesson-06/
├── lesson-06.md
├── README.md
├── requirements.txt
├── configs/
│   └── ddpm_cifar10.yaml
├── src/imagegen/
│   ├── models/
│   │   ├── embeddings.py
│   │   ├── blocks.py
│   │   └── unet.py
│   ├── diffusion/
│   │   └── schedule.py
│   └── training/
│       └── objective.py
├── scripts/
│   ├── smoke_test.py
│   └── train_cifar10.py
├── experiments/
│   └── profile_model.py
├── tests/
│   ├── conftest.py
│   └── test_unet.py
├── docs/
│   └── experiment_log_template.md
└── outputs/
    ├── architecture_diagram.png
    ├── activation_shape_trace.csv
    ├── parameter_profile.csv
    └── verification_report.txt
```

---

## 8. Environment setup and execution

### 8.1 Install the environment

Use Python 3.11 for the project environment. Install the CUDA-enabled PyTorch build appropriate for your driver using the official PyTorch selector first:

<https://pytorch.org/get-started/locally/>

Then, in PowerShell from the extracted lesson directory:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

### 8.2 Verify the implementation

```powershell
python scripts/smoke_test.py --device auto --batch-size 2 --base-channels 16
python experiments/profile_model.py
python experiments/compare_model_widths.py
pytest -q
```

The smoke test performs a forward pass, samples the DDPM epsilon objective, backpropagates, clips gradients, and makes one optimizer update. On CUDA it also reports peak allocated CUDA memory.

### 8.3 Start a short CIFAR-10 training run

Do not begin with the full training duration. Start with a short run:

```powershell
python scripts/train_cifar10.py --max-steps 20 --batch-size 4
```

The first run downloads CIFAR-10 through torchvision. It saves `checkpoint.pt` and `loss.csv` under `outputs/training_run/`.

For a longer run after the short test, use the YAML defaults or edit a copy of the configuration. Keep a record of the exact YAML file, package versions, seed, device, and batch settings.

---

## 9. Experiments and ablations

The purpose of an ablation is to isolate the effect of one design choice. Change one primary factor at a time and keep dataset, random seed, optimizer, training steps, and evaluation protocol fixed where possible.

### Experiment 6A — Channel width

Compare base widths 8, 16, and 32. Record parameter count, peak allocated VRAM, step time, and the same loss checkpoints. Do not infer image quality from parameter count.

### Experiment 6B — Attention placement

Compare:

- No attention.
- Attention at 8 × 8 only.
- Attention at 16 × 16 and 8 × 8.

Measure memory and runtime. Use the same training budget.

### Experiment 6C — Residual depth

Compare one versus two residual blocks per level. Record parameter count and step time. Keep base width and attention placement fixed.

### Experiment 6D — Upsampling method

This lesson uses nearest-neighbour interpolation followed by a convolution. A follow-up ablation may compare bilinear interpolation or transposed convolution. Be explicit about `align_corners` where applicable and preserve exact skip sizes.

### Experiment log fields

Use `docs/experiment_log_template.md`. Record the hypothesis before running the experiment, and distinguish measurements from interpretation. Preserve failing runs and unexpected outputs; they can reveal implementation or stability problems.

---

## 10. Verification and acceptance criteria

The automated suite checks:

1. Output shape equals input shape.
2. Non-square but valid spatial dimensions work.
3. Parameter counting works.
4. Odd-dimensional timestep embeddings return the expected size.
5. Attention preserves shape.
6. Invalid attention-head divisibility is rejected.
7. Different timesteps can produce different predictions.
8. Invalid timestep batch shape is rejected.
9. Skip-path gradients are finite.
10. The diffusion schedule's forward equation matches a deterministic closed-form check.
11. The epsilon objective supports a backward pass and optimizer update.

Acceptance criteria for your local machine:

- All tests pass.
- CUDA is detected by PyTorch when a CUDA build and compatible driver are installed.
- The model forward output is exactly the same shape as the noisy input.
- Loss and gradients are finite.
- Peak VRAM is recorded for each tested batch size.
- Model configuration and experiment seed are saved with the result.

---

## 11. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| CUDA reports unavailable | CPU-only torch wheel or driver/runtime mismatch | Reinstall the correct CUDA-enabled PyTorch build from the official selector; re-check `torch.cuda.is_available()` |
| Out-of-memory error | Batch or activation footprint too large | Reduce batch size to 2 or 1; keep attention at 16 × 16 and below; enable AMP; use gradient accumulation |
| Skip spatial mismatch | Input sizes incompatible with number of downsampling levels or altered stage logic | Ensure H and W are divisible by four for the three-level model; preserve target-size interpolation |
| Attention divisibility error | Channels are not divisible by the configured head count | Choose a valid head count or channel multiplier |
| Non-finite loss | Unstable settings or precision issue | Start with FP32, lower learning rate, inspect input normalization and noise schedule |
| Training loss decreases but samples are poor | Training loss does not directly measure perceptual generation quality | Implement reverse sampling, use EMA as a controlled improvement, and evaluate generated samples with suitable metrics and visual inspection |
| Training script cannot find package | `src` is not on Python path | Set `$env:PYTHONPATH = "src"` from the lesson directory |

---

## 12. Research questions

Answer these in your research notebook:

1. Why does a U-Net preserve encoder features instead of relying only on the bottleneck?
2. What information might be lost during repeated stride-2 downsampling?
3. How does the channel concatenation affect the first convolution of a decoder residual block?
4. Why does global spatial attention become expensive as image resolution increases?
5. What is the difference between applying attention at 8 × 8 and at 32 × 32?
6. Why is the timestep embedding injected into every residual block rather than only concatenated to the input image?
7. How does GroupNorm behave when batch size is small compared with BatchNorm?
8. Which model width gives the best balance of runtime, memory, and validation behaviour on your GPU?
9. Does adding attention improve denoising performance under a fixed parameter or compute budget?
10. Why can a decreasing epsilon MSE fail to guarantee perceptually good generated images?

### Mini-derivation

For an attention map with \(N=HW\) spatial tokens and \(h\) heads, derive the number of attention-score entries per batch item:

\[
\text{entries}=hN^2.
\]

Calculate it for 8 × 8, 16 × 16, and 32 × 32 feature maps with four heads. Explain why the 32 × 32 case is substantially more expensive.

---

## 13. Assignments

### Implementation assignments

- [ ] Extract the package and create the Python 3.11 environment.
- [ ] Run the model smoke test with base width 16.
- [ ] Run the model smoke test with base width 32 if GPU memory permits.
- [ ] Run all automated tests.
- [ ] Inspect `activation_shape_trace.csv` and verify the expected feature-map sizes.
- [ ] Record trainable parameter counts for widths 8, 16, 24, and 32.
- [ ] Run a 20-step CIFAR-10 training smoke experiment.

### Written assignments

- [ ] Draw the encoder–decoder path and mark every skip connection.
- [ ] Derive the time-conditioned residual block equations.
- [ ] Derive the spatial-attention memory scaling.
- [ ] Explain the role of the bottleneck.
- [ ] Write a one-page architecture decision record explaining the chosen attention levels and base width.

### Assessment rubric

| Criterion | Weight |
|---|---:|
| Mathematical and architectural explanation | 25% |
| Correct tensor-shape reasoning | 20% |
| Implementation and test correctness | 25% |
| Controlled experiment design | 20% |
| Reproducibility and research documentation | 10% |

---

## 14. Research literature

1. **Ronneberger, O., Fischer, P., and Brox, T. (2015).** *U-Net: Convolutional Networks for Biomedical Image Segmentation.* Introduces the contracting/expanding architecture and feature concatenation across matching resolutions. <https://arxiv.org/abs/1505.04597>
2. **Ho, J., Jain, A., and Abbeel, P. (2020).** *Denoising Diffusion Probabilistic Models.* The foundational DDPM formulation and image-synthesis experiments. <https://arxiv.org/abs/2006.11239>
3. **He, K., Zhang, X., Ren, S., and Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* Residual learning and shortcut connections. <https://arxiv.org/abs/1512.03385>
4. **Wu, Y. and He, K. (2018).** *Group Normalization.* Normalization designed to be less dependent on batch size. <https://arxiv.org/abs/1803.08494>
5. **Vaswani, A. et al. (2017).** *Attention Is All You Need.* Scaled dot-product attention. <https://arxiv.org/abs/1706.03762>
6. **Nichol, A. Q. and Dhariwal, P. (2021).** *Improved Denoising Diffusion Probabilistic Models.* Improved diffusion parameterizations and training/sampling considerations. <https://arxiv.org/abs/2102.09672>

The goal is to understand and implement the architecture, not to copy a large research codebase without understanding its assumptions. Compare our implementation against primary papers and established code only as a verification reference.

---

## 15. Lesson completion and next milestone

### Lesson 06 deliverable

A custom time-conditioned DDPM U-Net with:

- Sinusoidal timestep embedding and MLP.
- Residual blocks with GroupNorm and SiLU.
- Spatial self-attention at selected lower resolutions.
- A three-level contracting path.
- A residual-attention-residual bottleneck.
- A three-level expanding path.
- Explicit skip-stack validation.
- A three-channel epsilon prediction head.
- A minimal DDPM training objective and CIFAR-10 training baseline.

### Next lesson — Lesson 07: DDPM Training Pipeline and First Real Training Run

The next milestone will make the architecture learn from real data through a reproducible training system. Planned subjects:

1. CIFAR-10 data pipeline and deterministic preprocessing.
2. Full training loop and optimizer lifecycle.
3. Learning-rate and gradient management.
4. Mixed precision and gradient accumulation.
5. Checkpointing and experiment resumption.
6. EMA as a controlled model improvement.
7. Loss logging and training diagnostics.
8. First reverse-diffusion sampler and generated sample grids.

**Research milestone:** train IMAGEGEN-D1 on CIFAR-10 and produce the first samples from our own randomly initialized U-Net. Any image-quality claim will be based on recorded training and sampling experiments, not on a smoke test.
